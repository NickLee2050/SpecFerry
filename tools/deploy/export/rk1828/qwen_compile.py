"""Compile one Qwen FP16 graph in its own RKNN3 deployment directory."""

import hashlib
import json
from contextlib import chdir
from pathlib import Path

import onnx
from onnx import helper


def compile_graph(model: onnx.ModelProto, output: Path, cores: int) -> None:
    from rknn.api import RKNN

    def attributes(ports):
        return {
            p.name: {"dtype": str(helper.tensor_dtype_to_np_dtype(p.type.tensor_type.elem_type))}
            for p in ports
        }

    input_attrs = attributes(model.graph.input)
    output_attrs = attributes(model.graph.output)
    output.mkdir()
    with chdir(output):
        onnx.save(model, "model.onnx")
        compiler = RKNN(verbose=False)
        try:
            status = compiler.config(
                target_platform="rk1828",
                core_num=cores,
                input_attrs=input_attrs,
                output_attrs=output_attrs,
            )
            if (
                status
                or compiler.load_onnx(model=str(Path("model.onnx").resolve()))
                or compiler.build(do_quantization=False)
            ):
                raise RuntimeError("Failed to compile the Qwen FP16 graph")
            if compiler.export_rknn("model.rknn"):
                raise RuntimeError("Failed to export the RK1828 graph")
        finally:
            compiler.release()
        digests = {}
        for name in ("model.rknn", "model.weight"):
            with Path(name).open("rb") as payload:
                digests[name] = hashlib.file_digest(payload, "sha256").hexdigest()
        Path("sha256.json").write_text(json.dumps(digests, indent=2) + "\n")
