"""Compatibility entry for gemma4.rows."""

from .gemma4.rows import PackedAttention, causal_mask, export_layer, export_pair, pack_inputs

__all__ = ["PackedAttention", "causal_mask", "pack_inputs", "export_layer", "export_pair"]
