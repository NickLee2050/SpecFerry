"""Compile an RKNN3 graph. Import the vendor SDK only for actual conversion."""

from contextlib import chdir
from pathlib import Path


def fp16_ports(names: tuple[str, ...]) -> dict[str, dict[str, str]]:
    return {name: {"dtype": "float16"} for name in names}


def compile_onnx(
    source: Path,
    directory: Path,
    *,
    inputs: dict[str, dict[str, str]],
    outputs: dict[str, dict[str, str]],
    cores: int,
    precision: str | None = None,
    enable_moe_tc: bool | None = None,
    dynamic_input: list[list[list[int]]] | None = None,
    verbose: bool = False,
) -> None:
    """Run in one dedicated working directory per converter process.

    The toolkit creates scratch files in its current directory. Parallel conversion
    requires separate processes. Leave the precision unset for plain FP graphs.
    """
    source = source.resolve(strict=True)
    config = {
        "target_platform": "rk1828",
        "core_num": cores,
        "input_attrs": inputs,
        "output_attrs": outputs,
    }
    if precision is not None:
        if precision not in ("w4a16", "w6a16", "w8a16"):
            raise ValueError(f"Unsupported group32 precision {precision}")
        config.update(
            quantized_dtype=precision,
            quantized_method="group32",
            quantized_algorithm="normal",
        )
    if enable_moe_tc is not None:
        config["enable_moe_tc"] = enable_moe_tc
    if dynamic_input is not None:
        config["dynamic_input"] = dynamic_input

    from rknn.api import RKNN

    with chdir(directory):
        compiler = RKNN(verbose=verbose)
        try:
            for name, call in (
                ("config", lambda: compiler.config(**config)),
                ("load", lambda: compiler.load_onnx(model=str(source))),
                ("build", lambda: compiler.build(do_quantization=precision is not None)),
                ("export", lambda: compiler.export_rknn("model.rknn")),
            ):
                status = call()
                if status != 0:
                    raise RuntimeError(f"RKNN3 {name} failed for {source} with status {status}")
        finally:
            compiler.release()
