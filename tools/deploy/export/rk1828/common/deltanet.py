"""FP32 chunkwise Gated DeltaNet for static RK1828 ONNX export."""

from dataclasses import asdict, dataclass

from .graph_io import edit_model

WIDTHS = (8, 16, 32, 64)


@dataclass(frozen=True)
class DeltaGeometry:
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int

    def __post_init__(self):
        if min(self.key_heads, self.value_heads, self.key_dim, self.value_dim) < 1:
            raise ValueError("DeltaNet head counts and widths must be positive")
        if self.value_heads % self.key_heads:
            raise ValueError("Expected an integral number of value heads per key head")

    @property
    def state_shape(self) -> tuple[int, int]:
        return self.value_heads * self.key_dim, self.value_dim


def build_delta(width, shape, weights=None):
    return edit_model(None, "delta", width=width, shape=asdict(shape), weights=weights)
