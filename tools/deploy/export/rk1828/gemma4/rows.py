"""Export Gemma4 attention with fixed rows or shared M128/M1 weights."""

from pathlib import Path

import torch
from torch import nn

from ..common.compiler import compile_onnx, fp16_ports
from ..dense import AttentionStep, Checkpoint, attention_inputs, export_step

CAPACITY = 128
ROWS = (1, 16, 48, 64)
HIDDEN = 2560
PLE = 256
HEADS = 2


class PackedAttention(nn.Module):
    """Keep query rows and persistent history separate for incremental cache writes."""

    def __init__(self, step, width, *, hidden=HIDDEN, heads=HEADS, ple=PLE, capacity=CAPACITY):
        super().__init__()
        self.step = step
        self.heads = heads
        self.ple = ple
        self.fields = (hidden, width, width) + ((ple,) if ple else ()) + (capacity,)

    def forward(self, bundle, history):
        hidden, cos, sin, *features, mask = bundle.split(self.fields, dim=-1)
        ple = features[0] if self.ple else None
        key, value = history.split(self.heads, dim=1)
        output = self.step(hidden, cos, sin, key, value, mask.unsqueeze(1), ple)
        if self.step.shared:
            return output
        result, new_key, new_value = output
        # Each row stores all key heads before the matching value heads.
        updates = [x.transpose(1, 2).flatten(2) for x in (new_key, new_value)]
        return torch.cat((result, *updates), dim=-1)


def causal_mask(rows, occupied, shared, capacity=CAPACITY, valid=None, window=None):
    """Producers append after a fixed prefix. Readers see the producer's compact history."""
    valid = rows if valid is None else valid
    if not 1 <= valid <= rows <= capacity or not 0 <= occupied <= capacity - rows:
        raise ValueError("Invalid Gemma attention history length")
    start = occupied if shared else capacity - rows
    slots = torch.arange(capacity)
    query = torch.arange(rows).clamp_max(valid - 1).unsqueeze(1)
    visible = (slots < occupied) | ((slots >= start) & (slots <= start + query))
    if window is not None:
        if not rows <= window:
            raise ValueError("A local window must cover a full query block")
        # New keys live at the end of a producer's input, but queries use
        # absolute positions. Only the old prefix can contain expired keys.
        visible &= (slots >= occupied + query + 1 - window) | (slots >= start)
    return torch.where(visible, 0.0, -10000.0).reshape(1, 1, rows, capacity)


def pack_inputs(hidden, cos, sin, key, value, mask, ple=None):
    fields = (hidden, cos, sin) if ple is None else (hidden, cos, sin, ple)
    return {
        "bundle": torch.cat((*fields, mask.squeeze(1)), dim=-1),
        "history": torch.cat((key, value), dim=1),
    }


def prepare_attention(source, layer, index, rows, graph):
    step = AttentionStep(layer)
    mask = causal_mask(rows, 0, step.shared, graph["capacity"], window=graph["window"])
    inputs = attention_inputs(source, index, graph, rows, mask)
    if not graph["packed"]:
        return step, inputs
    module = PackedAttention(
        step,
        graph.get("rotary_width", inputs["cos"].size(-1)),
        hidden=source.config.hidden_size,
        heads=graph["cache"][1],
        ple=getattr(source.config, "hidden_size_per_layer_input", 0),
        capacity=graph["capacity"],
    )
    return module, pack_inputs(**inputs)


@torch.no_grad()
def export_layer(
    source,
    index,
    target,
    rows,
    packed,
    precision,
    *,
    capacity=None,
    packed_producers=False,
):
    cfg = source.config
    graph = source.graph(
        "rows",
        index,
        rows,
        capacity,
        precision,
        packed=packed,
        packed_producers=packed_producers,
    )
    module, inputs = prepare_attention(source, source.layer(index), index, rows, graph)
    outputs = graph["outputs"]
    directory = target / "attention"
    target.mkdir()
    export_step(directory, module, inputs, outputs, 1, precision)
    info = dict(
        model=cfg.model_type,
        layer=index,
        rows=rows,
        packed=graph["packed"],
        capacity=graph["capacity"],
        precision=precision,
        cores=1,
        fixture=False,
        kind=cfg.layer_types[index],
        cache_owner=graph["owner"],
        cache_shape=graph["cache"],
        inputs={name: list(value.shape) for name, value in inputs.items()},
        outputs=outputs,
    )
    return info


@torch.no_grad()
def export_pair(source, index, target, precision, capacity=512):
    """Make both the query length and the complementary KV length symbolic."""
    graph = source.graph("pair", index, 128, capacity, precision)
    _, heads, _, width = graph["cache"]
    module = PackedAttention(
        AttentionStep(source.layer(index)),
        width,
        hidden=source.config.hidden_size,
        heads=heads,
        ple=0,
        capacity=capacity,
    )
    shapes = graph["shapes"]
    names = ("bundle", "history")
    target.mkdir()
    model = target / "model.onnx"
    torch.onnx.export(
        module.eval(),
        tuple(torch.zeros(shape) for shape in shapes[1]),
        str(model),
        input_names=list(names),
        output_names=["result"],
        dynamic_axes={"bundle": {1: "rows"}, "history": {2: "past"}, "result": {1: "rows"}},
        opset_version=17,
        dynamo=False,
    )
    compile_onnx(
        model,
        target,
        inputs=fp16_ports(names),
        outputs=fp16_ports(("result",)),
        cores=1,
        precision=precision,
        dynamic_input=shapes,
    )
    metadata = dict(
        model=source.config.model_type, layer=index, precision=precision, capacity=capacity
    )
    return metadata


def execute(args):
    source = Checkpoint(Path(args.checkpoint))
    target = Path(args.output)
    if args.shape_pair:
        return export_pair(source, args.layer, target, args.precision, args.capacity)
    return export_layer(
        source,
        args.layer,
        target,
        args.rows,
        args.packed,
        args.precision,
        capacity=args.capacity,
        packed_producers=args.packed_producers,
    )
