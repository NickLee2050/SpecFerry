"""Compile an RKNN3 graph. Import the vendor SDK only for actual conversion."""

from contextlib import chdir
from pathlib import Path

from . import planner
from .planner import plan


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
    config = plan(
        "export",
        action="config",
        cores=cores,
        precision=precision,
        enable_moe_tc=enable_moe_tc,
        dynamic_input=dynamic_input,
    )

    if planner.callback is not None:
        # JSON objects do not guarantee port order across the Rust boundary.
        return planner.callback(
            "convert",
            source=str(source),
            directory=str(directory.resolve()),
            config=config,
            inputs=list(inputs.items()),
            outputs=list(outputs.items()),
            verbose=verbose,
            quantize=precision is not None,
        )
    config.update(input_attrs=inputs, output_attrs=outputs)
    _convert(source, directory, config, verbose, precision is not None)


def execute(args):
    args.config.update(input_attrs=dict(args.inputs), output_attrs=dict(args.outputs))
    _convert(args.source, args.directory, args.config, args.verbose, args.quantize)


def _convert(source, directory, config, verbose, quantize):
    from rknn.api import RKNN

    with chdir(directory):
        compiler = RKNN(verbose=verbose)
        try:
            for name, call in (
                ("config", lambda: compiler.config(**config)),
                ("load", lambda: compiler.load_onnx(model=str(source))),
                ("build", lambda: compiler.build(do_quantization=quantize)),
                ("export", lambda: compiler.export_rknn("model.rknn")),
            ):
                status = call()
                if status != 0:
                    raise RuntimeError(f"RKNN3 {name} failed for {source} with status {status}")
        finally:
            compiler.release()
