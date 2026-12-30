"""Geometry and checkpoint identity for the Qwen4-9B-A3B decoder."""

CHECKPOINT_REVISION = "bc7fad8d9ce46b2229d8031506c2d3c3950fb810"
LAYERS = 40
ATTENTION_LAYERS = tuple(range(3, LAYERS, 4))
HIDDEN = 2048
DELTA_DIMS = dict(key_heads=16, value_heads=32, key_dim=128, value_dim=128)
CONVOLUTION_TAPS = 4
ROTARY_WIDTH = 64
DEFAULT_CAPACITY = 128
PACKAGE_CAPACITIES = (DEFAULT_CAPACITY, 512, 1024, 2048)
EXPORT_CAPACITIES = PACKAGE_CAPACITIES
DECODER_PRECISIONS = ("W8A16", "W4A16", "W6A16")


def checkpoint_revision(config) -> str:
    """Identify the expected revision. The caller still verifies the actual weights."""
    routing = config.num_experts, config.num_experts_per_tok
    if routing == (48, 8):
        return CHECKPOINT_REVISION
    raise ValueError(f"Unsupported Qwen4 routing configuration {routing}")
