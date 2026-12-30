"""Export the Qwen4 grouped DeltaNet block between the M-row projection and residual.

This is an offline numerical control. It consumes FP32 projection rows and the
same channel-major convolution history and FP32 state as the host M1 update.
"""

import numpy as np
import onnx

from ..common.deltanet import build_delta
from ..qwen_delta_chunk import QWEN4
from .layout import CONVOLUTION_TAPS

KEY_WIDTH = QWEN4.key_heads * QWEN4.key_dim
VALUE_WIDTH = QWEN4.value_heads * QWEN4.value_dim
CHANNELS = 2 * KEY_WIDTH + VALUE_WIDTH
PROJECTION = CHANNELS + VALUE_WIDTH + 2 * QWEN4.value_heads
WEIGHTS = CHANNELS * CONVOLUTION_TAPS + 2 * QWEN4.value_heads + QWEN4.value_dim


def build_projected_chunk(width: int, weights: np.ndarray) -> onnx.ModelProto:
    """Use the packed host-delta.f32 weight order validated by the native M1 bridge."""
    if weights.shape != (WEIGHTS,) or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError(f"Expected {WEIGHTS} finite Qwen4 FP32 DeltaNet weights")
    return build_delta(width, QWEN4, weights)
