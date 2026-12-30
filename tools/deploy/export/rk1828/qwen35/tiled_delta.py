"""Tile the independent SwiGLU channels without partitioning the down reduction."""

import torch
from torch import nn


class TiledDeltaOutput(nn.Module):
    """Preserve the residual and the compiler-facing hidden/mixed/result ports."""

    def __init__(self, layer, tiles: int):
        super().__init__()
        self.layer = layer
        gate, up = layer.mlp.gate_proj, layer.mlp.up_proj
        channels = gate.out_features
        if tiles <= 0 or channels % (tiles * 32):
            raise ValueError("Tiles must consist of complete groups of 32 output channels")
        if gate.bias is not None or up.bias is not None or gate.weight.shape != up.weight.shape:
            raise ValueError("Expected two equally sized, bias-free projections")
        if layer.mlp.down_proj.in_features != channels:
            raise ValueError("Inconsistent FFN channel count")
        self.tiles = tiles
        for i, (g, u) in enumerate(zip(gate.weight.chunk(tiles), up.weight.chunk(tiles))):
            self.register_buffer(f"gate_{i}", g.detach())
            self.register_buffer(f"up_{i}", u.detach())

    def forward(self, hidden, mixed):
        x = hidden + self.layer.linear_attn.out_proj(mixed)
        y = self.layer.post_attention_layernorm(x)
        parts = []
        for i in range(self.tiles):
            gate = nn.functional.linear(y, getattr(self, f"gate_{i}"))
            up = nn.functional.linear(y, getattr(self, f"up_{i}"))
            parts.append(self.layer.mlp.act_fn(gate) * up)
        return x + self.layer.mlp.down_proj(torch.cat(parts, dim=-1))
