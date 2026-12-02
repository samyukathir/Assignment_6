import torch
from torch import nn
from torch.autograd import Variable
import math

class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim, max_seq_length=512, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.embedding_dim = embedding_dim
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_seq_length, embedding_dim)
        for pos in range(max_seq_length):
            for i in range(0, embedding_dim, 2):
                pe[pos, i] = math.sin(pos / (10000 ** (2 * i / embedding_dim)))
                pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * i + 1) / embedding_dim)))
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x, start_pos=0):  # start pos added for KV cache
        x = x * math.sqrt(self.embedding_dim)
        seq_length = x.size(1)

        # slice the precomputed PE buffer using start_pos and current sequence length
        pe = Variable(
            self.pe[:, start_pos : start_pos + seq_length],
            requires_grad=False
        ).to(x.device)

        # Add the positional encoding vector to the embedding vector
        x = x + pe
        x = self.dropout(x)
        return x
