"""OneRec-V2-style target decoder with static, layer-shared history attention."""

import torch
from torch import nn
from torch.nn import functional as F

from vkgr.tiger_arch import IndependentHeadAttention


class LazyDecoderBlock(nn.Module):
    """Cross-attend to precomputed history, then mix only the target tokens."""

    def __init__(self, config):
        super().__init__()
        dim = config.d_model
        inner = config.heads * config.head_dim
        self.cross_norm = nn.RMSNorm(dim, eps=1e-6)
        self.cross_query = nn.Linear(dim, inner)
        self.cross_out = nn.Linear(inner, dim)
        self.self_norm = nn.RMSNorm(dim, eps=1e-6)
        self.self_attn = IndependentHeadAttention(dim, config.heads, config.head_dim, config.dropout)
        self.ff_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ff_in = nn.Linear(dim, config.ff)
        self.ff_out = nn.Linear(config.ff, dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, keys, valid_keys):
        batch, width, steps, dim = x.shape
        _, heads, _, head_dim = keys.shape
        query = self.cross_query(self.cross_norm(x))
        query = query.reshape(batch, width * steps, heads, head_dim).transpose(1, 2)
        dropout_p = self.dropout.p if self.training else 0.0
        # Pack the hypotheses into the query axis and share one history tensor per user.
        attended = F.scaled_dot_product_attention(query, keys, keys, valid_keys, dropout_p)
        attended = attended.transpose(1, 2).reshape(batch, width, steps, heads * head_dim)
        x = x + self.dropout(self.cross_out(attended))

        target = self.self_norm(x).reshape(batch * width, steps, dim)
        attended = self.self_attn(target, target, is_causal=True)
        x = x + self.dropout(attended.reshape_as(x))
        hidden = self.dropout(F.relu(self.ff_in(self.ff_norm(x))))
        return x + self.dropout(self.ff_out(hidden))


class LazyDecoder(nn.Module):
    """Project each history token once and use tied K/V in all decoder blocks."""

    def __init__(self, config, target_positions):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.head_dim
        inner = self.heads * self.head_dim
        self.context = nn.Sequential(
            nn.Linear(config.d_model, inner),
            nn.RMSNorm(inner, eps=1e-6),
        )
        self.layers = nn.ModuleList(LazyDecoderBlock(config) for _ in range(config.decoder_layers))
        self.output_norms = nn.ModuleList(
            nn.RMSNorm(config.d_model, eps=1e-6) for _ in range(target_positions)
        )

    def keys(self, memory):
        return memory.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def forward(self, x, keys, valid_keys):
        for layer in self.layers:
            x = layer(x, keys, valid_keys)
        return torch.stack([
            self.output_norms[position](x[..., position, :]) for position in range(x.shape[-2])
        ], dim=-2)
