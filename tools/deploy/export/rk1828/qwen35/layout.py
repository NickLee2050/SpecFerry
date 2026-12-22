"""Qwen3.5-0.8B dimensions for the existing SpecFerry decoder."""

ATTENTION_LAYERS = tuple(range(3, 24, 4))
KV_HEADS = 2
ATTENTION_WIDTH = 256
DELTA_DIMS = dict(key_heads=16, value_heads=16, key_dim=128, value_dim=128)
DEFAULT_CAPACITY = 128
EXPORT_CAPACITIES = (DEFAULT_CAPACITY, 512, 1024, 2048)
