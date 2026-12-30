"""Exchange protobufs with the native exporter. Keep the independent ONNX checker."""

from pathlib import Path
from tempfile import TemporaryDirectory

import onnx

from .planner import plan


def ports(items):
    for item in items:
        tensor = item.type.tensor_type
        yield item.name, tensor.elem_type, [d.dim_value for d in tensor.shape.dim]


def edit_model(source, action, *, weights=None, **options):
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "result.onnx"
        if source is not None:
            options["source"] = str(Path(source).resolve())
        if weights is not None:
            path = Path(tmp) / "delta.f32"
            weights.tofile(path)
            options["weights"] = str(path)
        plan("onnx", action=action, output=str(output), **options)
        model = onnx.load(output, load_external_data=False)
        # Split routers retain external tensors next to the original ONNX file.
        if action != "split-routers":
            onnx.checker.check_model(model, full_check=True)
        return model


def publish_model(source, output, action, **options):
    """Check the native file in place and publish without copying its weight data."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if source is not None:
        options["source"] = str(Path(source).resolve())
    with TemporaryDirectory(dir=output.parent.resolve()) as tmp:
        graph = Path(tmp) / "model.onnx"
        io = plan("onnx", action=action, output=str(graph), **options)
        onnx.checker.check_model(str(graph), full_check=True)
        output.hardlink_to(graph)
    return io


def separate_residuals(path):
    onnx.save(edit_model(path, "separate-residuals"), path)


def rewrite(graph, kind, **fields):
    # Do not duplicate the large, untouched initializer tensors.
    with TemporaryDirectory() as tmp:
        source, output = (Path(tmp) / name for name in ("input.pb", "output.pb"))
        view = onnx.GraphProto(input=graph.input, output=graph.output, node=graph.node)
        source.write_bytes(view.SerializeToString())
        plan(
            "onnx",
            action="attention",
            source=str(source),
            output=str(output),
            edit=dict(kind=kind, **fields),
        )
        view.ParseFromString(output.read_bytes())
        graph.initializer.extend(view.initializer)
        for name in ("input", "output", "node"):
            graph.ClearField(name)
            getattr(graph, name).extend(getattr(view, name))
        if kind == "current-rows":
            graph.ClearField("value_info")
