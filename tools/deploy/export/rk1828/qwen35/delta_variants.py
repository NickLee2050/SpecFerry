"""Alternative graph boundaries for row-independent Qwen3.5 DeltaNet operations."""

from math import prod

from torch import nn

from ..dense import DeltaOutput, DeltaProjection


class ReshapedDeltaOutput(nn.Module):
    """Change only independent leading dimensions. Preserve the external layout."""

    def __init__(self, layer, rows: int, leading_shape: tuple[int, ...]):
        super().__init__()
        if not leading_shape or min(leading_shape) <= 0 or prod(leading_shape) != rows:
            raise ValueError("Expected a positive factorization of the static row count")
        self.output = DeltaOutput(layer)
        self.leading_shape = leading_shape

    def forward(self, hidden, mixed):
        x = hidden.reshape(*self.leading_shape, hidden.shape[-1])
        y = mixed.reshape(*self.leading_shape, mixed.shape[-1])
        return self.output(x, y).reshape_as(hidden)


class AdjacentDeltaBoundary(nn.Module):
    """Emit both the residual and the next projection without crossing the recurrence."""

    def __init__(self, layer, next_layer, grouping="separate"):
        super().__init__()
        self.output = DeltaOutput(layer)
        self.projection = DeltaProjection(next_layer, grouping)

    def forward(self, hidden, mixed):
        result = self.output(hidden, mixed)
        return result, self.projection(result)
