"""Fixed-shape Gemma4 top-eight routing with packed GELU expert projections."""

import torch
from torch import nn
from torch.nn import functional as F


class PackedExperts(nn.Module):
    """Evaluate all gate/up rows but keep only selected contributions to the down sum."""

    def __init__(self, experts):
        super().__init__()
        gate, up = experts.gate_up_proj.detach().chunk(2, dim=1)
        self.register_buffer("gate", gate.flatten(0, 1).contiguous())
        self.register_buffer("up", up.flatten(0, 1).contiguous())
        down = experts.down_proj.detach().transpose(0, 1).flatten(1)
        self.register_buffer("down", down)
        self.register_buffer("indices", torch.arange(gate.shape[0]))
        self.activation = experts.act_fn
        self.width = gate.shape[1]

    def expert_scales(self, selected, weights):
        # Gemma's router already normalizes and applies the learned expert scales.
        # The compiler rejects broadcast Equal. Integer IDs 0..63 are exact in FP16.
        distance = selected.to(weights.dtype).unsqueeze(-1) - self.indices.to(weights.dtype)
        mask = F.relu(1.0 - distance.abs())
        return (mask * weights.unsqueeze(-1)).sum(1)

    def forward(self, hidden, selected, weights):
        scales = self.expert_scales(selected, weights)
        values = self.activation(F.linear(hidden, self.gate)) * F.linear(hidden, self.up)
        scaled = values.reshape(-1, self.indices.numel(), self.width) * scales.unsqueeze(-1)
        return F.linear(scaled.flatten(1), self.down)


class GroupedExperts(PackedExperts):
    """Bound the projection width for wide Gemma4 MoE probes on RK1828."""

    group_size = 8

    def __init__(self, experts):
        super().__init__(experts)
        if self.indices.numel() != 64:
            raise ValueError("Expected the Gemma4 64-expert layout")

    def forward(self, hidden, selected, weights):
        # All experts and routing weights are retained. Only the accumulation order changes.
        # One 45056-column projection produced a 50.6 MiB command buffer at M16.
        return self.weighted(hidden, self.expert_scales(selected, weights))

    def weighted(self, hidden, scales):
        branches = []
        for first in range(0, 64, self.group_size):
            end = first + self.group_size
            span = slice(first * self.width, end * self.width)
            gate = self.activation(F.linear(hidden, self.gate[span]))
            values = gate * F.linear(hidden, self.up[span])
            rows = values.reshape(-1, self.group_size, self.width)
            weighted = rows * scales[:, first:end].unsqueeze(-1)
            branches.append(F.linear(weighted.flatten(1), self.down[:, span]))
        return sum(branches[1:], branches[0])
