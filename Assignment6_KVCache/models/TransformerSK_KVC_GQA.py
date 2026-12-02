import numpy as np
import torch
from einops import rearrange
from torch import nn
from PositionalEncoding import PositionalEncoding


#--------------MHSelfAttention with KV Cache and GQA------------------------------
class MHSelfAttention_KVC_GQA(nn.Module):
    def __init__(self, dim, heads=8, num_kv_heads=None, dim_head=None, causal=True):
        super().__init__()
        self.heads = heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else heads
        assert self.heads % self.num_kv_heads == 0, "heads must be divisible by num_kv_heads"

        self.dim_head = (int(dim / heads)) if dim_head is None else dim_head
        q_dim = self.dim_head * self.heads
        kv_dim = self.dim_head * self.num_kv_heads

        self.to_qkv = nn.Linear(dim, q_dim + 2 * kv_dim, bias=False)
        self.W_out = nn.Linear(q_dim, dim, bias=False)
        self.scale_factor = self.dim_head ** -0.5
        self.causal = causal

        self.q_dim = q_dim
        self.kv_dim = kv_dim

    def set_causal(self, causal):
        self.causal = causal

    def forward(self, x, mask=None, past_key_value=None):
        assert x.dim() == 3
        b, n, _ = x.shape
        qkv = self.to_qkv(x)

        # extract q, k, v from combined qkv
        q = qkv[:, :, :self.q_dim]
        k = qkv[:, :, self.q_dim : self.q_dim + self.kv_dim]
        v = qkv[:, :, self.q_dim + self.kv_dim:]

        # reshape into respective head counts
        # Q has full self.heads, K and V have self.num_kv_heads
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads, d=self.dim_head)
        k = rearrange(k, 'b n (kv_h d) -> b kv_h n d', kv_h=self.num_kv_heads, d=self.dim_head)
        v = rearrange(v, 'b n (kv_h d) -> b kv_h n d', kv_h=self.num_kv_heads, d=self.dim_head)

        # KV caching logic - the cache holds only num_kv_heads heads (this is GQA's memory saving)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present_key_value = (k, v)

        # GQA Head Replication (broadcast KV heads to match Q heads)
        if self.num_kv_heads != self.heads:
            n_rep = self.heads // self.num_kv_heads
            # repeat_interleave along the head dimension (dim=1): query heads g*n_rep .. g*n_rep+n_rep-1
            # share kv head g, the same grouping convert_mha_checkpoint_to_gqa mean-pools over
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        # now both q and k have shape [b, heads=8, n, dim_head]
        scaled_dot_prod = torch.einsum('b h i d , b h j d -> b h i j', q, k) * self.scale_factor

        i = q.shape[2]
        j = k.shape[2]
        if self.causal and i > 1:
            mask = torch.ones(i, j, device=x.device).triu_(j - i + 1).bool()

        if mask is not None:
            scaled_dot_prod = scaled_dot_prod.masked_fill(mask, -np.inf)

        attention = torch.softmax(scaled_dot_prod, dim=-1)
        out = torch.einsum('b h i j , b h j d -> b h i d', attention, v)
        out = rearrange(out, "b h n d -> b n (h d)")

        return self.W_out(out), present_key_value


#-----------------TransformerBlock with KV cache and GQA--------------
class TransformerBlock_KVC_GQA(nn.Module):
    def __init__(self, dim, heads=8, num_kv_heads=None, dim_head=None, causal=False, dropout=0.1):
        super().__init__()
        self.mhsa = MHSelfAttention_KVC_GQA(dim=dim, heads=heads, num_kv_heads=num_kv_heads, dim_head=dim_head, causal=causal)
        self.drop = nn.Dropout(dropout)
        self.norm_1 = nn.LayerNorm(dim)
        self.norm_2 = nn.LayerNorm(dim)
        dim_linear_block = dim * 4
        self.linear = nn.Sequential(
            nn.Linear(dim, dim_linear_block),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_linear_block, dim),
            nn.Dropout(dropout)
        )

    def set_causal(self, causal):
        self.mhsa.set_causal(causal)

    def forward(self, x, mask=None, past_key_value=None):
        attn_out, present_key_value = self.mhsa(self.norm_1(x), mask, past_key_value=past_key_value)
        x = x + self.drop(attn_out)
        x = x + self.linear(self.norm_2(x))
        return x, present_key_value


#-----------Transformer with KV Cache and GQA-----------------------
class TransformerSK_KVC_GQA(nn.Module):  # num_kv_heads added for GQA
    def __init__(self, dim, num_unique_tokens=256, num_layers=6, heads=12, num_kv_heads=None, dim_head=None, max_seq_len=1024, causal=True):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.causal = causal
        self.token_emb = nn.Embedding(num_unique_tokens, dim)
        self.pos_enc = PositionalEncoding(dim, max_seq_length=max_seq_len)
        self.layers = nn.ModuleList([
            TransformerBlock_KVC_GQA(dim=dim, heads=heads, num_kv_heads=num_kv_heads, dim_head=dim_head, causal=causal)
            for _ in range(num_layers)
        ])
        self.to_logits = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_unique_tokens)
        )

    def set_causal(self, causal):
        for layer in self.layers:
            layer.set_causal(causal)

    def forward(self, x, mask=None, past_key_values=None, start_pos=0, use_cache=False):
        b, t = x.shape
        x = self.token_emb(x)
        x = self.pos_enc(x, start_pos=start_pos)  # same positional encoding as TransformerSK_KVC

        present_key_values = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = layer(x, mask, past_key_value=layer_past)
            present_key_values.append(present_kv)

        logits = self.to_logits(x)

        if use_cache or past_key_values is not None:
            return logits, present_key_values
        return logits
