"""Export the isolated balanced DeltaNet solve for Qwen3.5 or grouped-head Qwen4."""

import onnx

from tools.deploy.export.rk1828.common.deltanet import DeltaGeometry, build_delta
from tools.deploy.export.rk1828.qwen4.layout import DELTA_DIMS as QWEN4_DIMENSIONS
from tools.deploy.export.rk1828.qwen35.layout import DELTA_DIMS as QWEN35_DIMENSIONS

QWEN35 = DeltaGeometry(**QWEN35_DIMENSIONS)
QWEN4 = DeltaGeometry(**QWEN4_DIMENSIONS)
HEADS, DIM = QWEN35.value_heads, QWEN35.value_dim
MODELS = {"qwen3.5-0.8b": QWEN35, "qwen4-9b-a3b": QWEN4}


def build_chunk(width: int, shape: DeltaGeometry = QWEN35) -> onnx.ModelProto:
    """Preserve the original Qwen3.5 front and tail ports and the flattened FP32 state."""
    return build_delta(width, shape)
