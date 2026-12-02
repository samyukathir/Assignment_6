import torch
from torch import nn
import torch.nn.functional as F

# ---------top k from logits, logits = layer before softmax-----
def top_k(logits, thres = 0.9):
    k = int((1 - thres) * logits.shape[-1])
    val, ind = torch.topk(logits, k)
    probs = torch.full_like(logits, float('-inf'))  # fill probs with -inf
    probs.scatter_(1, ind, val)  # 1=dim, it will fill probs with val at ind location
    return probs                 # i.e., top k locations will have values, rest -inf

class AutoRegressiveWrapper_KVC(nn.Module):
    def __init__(self, net, pad_value = 0):
        super().__init__()
        self.pad_value = pad_value
        self.model = net
        self.max_seq_len = net.max_seq_len

    def _sample(self, next_logits, temperature, filter_thres):
        filtered_logits = top_k(next_logits, thres=filter_thres)
        probs = F.softmax(filtered_logits / temperature, dim=-1)
        return torch.multinomial(probs, 1)

    @torch.no_grad()  # kv cache capable
    def generate(self, start_tokens, seq_len, eos_token = None, temperature = 1., filter_thres = 0.9):
        self.model.eval()
        num_dims = len(start_tokens.shape)
        if num_dims == 1:
            start_tokens = start_tokens[None, :]

        b, t = start_tokens.shape
        max_len = self.model.max_seq_len

        # context Window capping (sliding window prompt truncation) ---
        # if the input prompt is longer than max_seq_len, retain the most recent tokens.
        if t > max_len:
            start_tokens = start_tokens[:, -max_len:]
            b, t = start_tokens.shape

        # cap the generation length so prompt+generated tokens never exceed max_seq_len
        if t + seq_len > max_len:
            seq_len = max_len - t
            if seq_len <= 0:
                raise ValueError(
                    f"Prompt length ({t}) has reached or exceeded max_seq_len ({max_len}). "
                    "Cannot generate further tokens without a rolling cache."
                )

        generated = start_tokens

        # ----------prefill: whole prompt once, builds the cache of every layer ------------
        logits, past_key_values = self.model(start_tokens, start_pos=0, use_cache=True)
        next_token = self._sample(logits[:, -1, :], temperature, filter_thres)
        generated = torch.cat((generated, next_token), dim=-1)
        current_pos = t  # absolute start position for the first decoded token

        # --- incremental decoding with KV Cache: one new token per step ---
        for _ in range(seq_len - 1):
            if eos_token is not None and (next_token == eos_token).all():
                break
            # safety guard: ensure current_pos never touches or exceeds max_len
            if current_pos >= max_len:
                break
            # pass the single new token along with its current absolute position
            logits, past_key_values = self.model(next_token, past_key_values=past_key_values, start_pos=current_pos)
            next_token = self._sample(logits[:, -1, :], temperature, filter_thres)
            generated = torch.cat((generated, next_token), dim=-1)
            current_pos += 1

        # extract only the newly generated tokens (excluding the prompt)
        out = generated[:, t:]
        if num_dims == 1:
            out = out.squeeze(0)
        return out

    @torch.no_grad()
    def generate_no_cache(self, start_tokens, seq_len, eos_token = None, temperature = 1., filter_thres = 0.9):
        """Previous-assignment style generation (whole sequence re-run every step), kept for timing comparison."""
        self.model.eval()
        num_dims = len(start_tokens.shape)
        if num_dims == 1:
            start_tokens = start_tokens[None, :]
        b, t = start_tokens.shape
        max_len = self.model.max_seq_len
        if t > max_len:
            start_tokens = start_tokens[:, -max_len:]
            b, t = start_tokens.shape
        seq_len = min(seq_len, max_len - t)
        out = start_tokens
        for _ in range(seq_len):
            logits = self.model(out)[:, -1, :]
            next_token = self._sample(logits, temperature, filter_thres)
            out = torch.cat((out, next_token), dim=-1)
            if eos_token is not None and (next_token == eos_token).all():
                break
        out = out[:, t:]
        if num_dims == 1:
            out = out.squeeze(0)
        return out

    def forward(self, x):
        xi = x[:, :-1]
        xo = x[:, 1:]
        out = self.model(xi)  # Returns just logits during training (use_cache=False)
        logits_reorg = out.reshape(-1, out.size(-1))
        targets_reorg = xo.reshape(-1)
        loss = F.cross_entropy(logits_reorg, targets_reorg)
        return loss
