"""Export fixed-row Gemma4 attention or a shared M128/M1 graph for Gemma4-12B."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ..common.compiler import compile_onnx, fp16_ports
from ..dense import AttentionStep, Checkpoint, cache_owner, export_step
from .bank import e4b_packed

CAPACITY = 128
ROWS = (1, 16, 48, 64)
HIDDEN = 2560
PLE = 256
HEADS = 2
UNIFIED_ROWS = (64, 128)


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


@torch.no_grad()
def export_layer(
    source, index, target, rows, packed, precision, *, capacity=None, packed_producers=False
):
    cfg = source.config
    if not source.gemma or cfg.enable_moe_block or source.fixture is not None:
        raise ValueError("Expected a full dense Gemma4 checkpoint")
    if capacity is None:
        capacity = 512 if source.unified else CAPACITY
    if not 0 <= index < cfg.num_hidden_layers:
        raise ValueError("Invalid dense Gemma4 layer")
    if source.unified:
        if capacity not in (512, 1024, 2048) or rows not in UNIFIED_ROWS or packed_producers:
            raise ValueError("Expected Gemma4-12B M64 or M128 at C512 or larger")
    else:
        packed = e4b_packed(index, capacity, rows, packed, packed_producers)
    step = AttentionStep(source.layer(index))
    owner = cache_owner(cfg, index)
    attn = step.layer.self_attn
    width = attn.head_dim
    local = index % 6 != 5
    heads = (8 if local else 1) if source.unified else HEADS
    ple = cfg.hidden_size_per_layer_input
    if (
        cfg.num_attention_heads // attn.num_key_value_groups != heads
        or width != (256 if local else 512)
        or owner != (index if source.unified else min(index, 22 if local else 23))
        or cfg.layer_types[index] != ("sliding_attention" if local else "full_attention")
        or (local and cfg.sliding_window != (1024 if source.unified else 512))
        or step.shared != (owner != index)
    ):
        raise ValueError("Unexpected dense Gemma4 attention layout")

    cos, sin = source.rotary(index, torch.arange(rows).unsqueeze(0))
    cache = torch.zeros(1, heads, capacity if step.shared else capacity - rows, width)
    inputs = dict(
        hidden=torch.zeros(1, rows, cfg.hidden_size),
        cos=cos,
        sin=sin,
        key=cache,
        value=cache.clone(),
        mask=causal_mask(
            rows, 0, step.shared, capacity, window=cfg.sliding_window if local else None
        ),
    )
    if ple:
        inputs["ple"] = torch.zeros(1, rows, ple)
    module = step
    if packed:
        inputs = pack_inputs(**inputs)
        module = PackedAttention(
            step, width, hidden=cfg.hidden_size, heads=heads, ple=ple, capacity=capacity
        )
    outputs = ("result",) if packed or step.shared else ("result", "new_key", "new_value")
    target.mkdir()
    export_step(target / "attention", module, inputs, outputs, 1, precision)
    info = dict(
        model=cfg.model_type,
        layer=index,
        rows=rows,
        packed=packed,
        capacity=capacity,
        precision=precision,
        cores=1,
        fixture=False,
        kind=cfg.layer_types[index],
        cache_owner=owner,
        cache_shape=list(cache.shape),
        inputs={name: list(value.shape) for name, value in inputs.items()},
        outputs=outputs,
    )
    (target / "layer.json").write_text(json.dumps(info, indent=2) + "\n")


@torch.no_grad()
def export_pair(source, index, target, precision, capacity=512):
    """Make both the query length and the complementary KV length symbolic."""
    if not source.unified or source.fixture is not None or not 0 <= index < 48:
        raise ValueError("A shape pair requires a complete Gemma4-12B layer")
    if precision not in ("w4a16", "w6a16", "w8a16"):
        raise ValueError("A shape pair requires an explicit weight precision")
    if capacity not in (512, 1024, 2048) or source.config.sliding_window != 1024:
        raise ValueError("Unexpected Gemma4-12B capacity or local window")
    heads, width = (8, 256) if index % 6 != 5 else (1, 512)
    module = PackedAttention(
        AttentionStep(source.layer(index)),
        width,
        hidden=3840,
        heads=heads,
        ple=0,
        capacity=capacity,
    )
    shapes = [
        [[1, rows, 3840 + 2 * width + capacity], [1, 2 * heads, capacity - rows, width]]
        for rows in (1, 128)
    ]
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
    (target / "pair.json").write_text(json.dumps(metadata) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, choices=sorted(set(ROWS + UNIFIED_ROWS)), required=True)
    parser.add_argument("--capacity", type=int, choices=(128, 512, 1024, 2048))
    ports = parser.add_mutually_exclusive_group()
    ports.add_argument("--packed", action="store_true")
    ports.add_argument(
        "--shape-pair", action="store_true", help="Packed M128/M1 with one weight file"
    )
    ports.add_argument("--packed-producers", action="store_true", help="Keep E4B readers separate")
    parser.add_argument(
        "--precision",
        choices=("w4a16", "w6a16", "w8a16"),
        help="Choose group-32 weights. Shape pairs require an explicit precision.",
    )
    args = parser.parse_args()
    if args.shape_pair:
        if args.rows != 128 or args.capacity not in (512, 1024, 2048):
            parser.error("Use --rows 128 and C512 or larger with --shape-pair")
        export_pair(
            Checkpoint(args.checkpoint), args.layer, args.output, args.precision, args.capacity
        )
        return
    if args.precision in ("w6a16", "w8a16") and (
        args.capacity not in (512, 1024, 2048)
        or not ((args.rows == 1 and args.packed) or (args.rows == 128 and args.packed_producers))
    ):
        parser.error(
            "E4B W6 and W8 require C512 or larger with packed M1 or M128 with packed producers"
        )
    export_layer(
        Checkpoint(args.checkpoint),
        args.layer,
        args.output,
        args.rows,
        args.packed,
        args.precision,
        capacity=args.capacity,
        packed_producers=args.packed_producers,
    )


if __name__ == "__main__":
    main()
