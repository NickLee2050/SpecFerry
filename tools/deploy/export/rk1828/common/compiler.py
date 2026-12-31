"""Run one vendor RKNN3 conversion in a dedicated process."""

from contextlib import chdir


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
