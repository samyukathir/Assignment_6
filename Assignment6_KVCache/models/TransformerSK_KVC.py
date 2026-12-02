import numpy as np
import torch
from einops import rearrange
from torch import nn
from PositionalEncoding import PositionalEncoding


#--------------MHSelfAttention with KV Cache------------------------------
class MHSelfAttention_KVC(nn.Module):
    def __init__(self, dim, heads=8, dim_head=None, causal=True):
        super().__init__()
        self.dim_head = (int(dim/heads)) if dim_head is None else dim_head
        _dim = self.dim_head * heads
        self.heads = heads
        self.causal = causal
        self.to_qkv = nn.Linear(dim, _dim * 3, bias=False)
        self.W_out = nn.Linear(_dim, dim, bias=False)
        self.scale_factor = self.dim_head ** -0.5

    def set_causal(self, causal):
        self.causal = causal

    def forward(self, x, mask=None, past_key_value=None):
        assert x.dim() == 3
        qkv = self.to_qkv(x)                                   # [b, n, 3*h*d]
        q, k, v = tuple(rearrange(qkv, 'b n (k h d) -> k b h n d', k=3, h=self.heads))  # each [b, h, n, d]

        # KV Caching logic only applies if past_key_value is provided
        if past_key_value is not None:
            past_k, past_v = past_key_value                    # [b, h, t_past, d]
            k = torch.cat([past_k, k], dim=-2)                 # [b, h, t_past + n, d]
            v = torch.cat([past_v, v], dim=-2)
        present_key_value = (k, v)                             # updated cache for this layer

        scaled_dot_prod = torch.einsum('b h i d , b h j d -> b h i j', q, k) * self.scale_factor

        i = q.shape[2]   # number of new (query) tokens
        j = k.shape[2]   # number of key tokens = cached + new
        # a single query token (decoding step) may look at every cached key -> no mask needed.
        # for i > 1 the offset (j - i + 1) keeps the mask correct when there are cached keys.
        if self.causal and i > 1:
            mask = torch.ones(i, j, device=x.device).triu_(j - i + 1).bool()

        if mask is not None:
            scaled_dot_prod = scaled_dot_prod.masked_fill(mask, -np.inf)

        attention = torch.softmax(scaled_dot_prod, dim=-1)
        out = torch.einsum('b h i j , b h j d -> b h i d', attention, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.W_out(out), present_key_value


#-----------------TransformerBlock with KV cache--------------
class TransformerBlock_KVC(nn.Module):
    def __init__(self, dim, heads=8, dim_head=None, causal=False, dropout=0.1):
        super().__init__()
        self.mhsa = MHSelfAttention_KVC(dim=dim, heads=heads, dim_head=dim_head, causal=causal)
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


#-----------Transformer with KV Cache-----------------------
class TransformerSK_KVC(nn.Module):
    def __init__(self, dim, num_unique_tokens=256, num_layers=6, heads=12, dim_head=None, max_seq_len=1024, causal=True):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.causal = causal
        self.token_emb = nn.Embedding(num_unique_tokens, dim)
        self.pos_enc = PositionalEncoding(dim, max_seq_length=max_seq_len)
        self.layers = nn.ModuleList([TransformerBlock_KVC(dim=dim, heads=heads, dim_head=dim_head, causal=causal)
                                     for _ in range(num_layers)])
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

        # The handout tests hasattr(self.pos_enc, 'forward_with_start_pos'), which is never true, so it
        # always fell back to adding the raw pe slice (no sqrt(dim) scaling, no dropout) and never used
        # PositionalEncoding.forward(start_pos). Call it directly: the t new tokens get absolute
        # positions start_pos .. start_pos + t - 1, both in training (start_pos=0) and when decoding.
        x = self.pos_enc(x, start_pos=start_pos)

        present_key_values = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = layer(x, mask, past_key_value=layer_past)
            present_key_values.append(present_kv)

        logits = self.to_logits(x)

        # Return tuple only when caching is explicitly requested or past KV is provided
        if use_cache or past_key_values is not None:
            return logits, present_key_values
        return logits
