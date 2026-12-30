"""Export diagnostic C512 attention graphs for Qwen4.

The final four columns are scratch space. A per-query mask admits occupied
history and a causal prefix of these columns. The host must commit the new
KV rows before running another block. Use the single-row path for the tail.

Use --rows 1 for a separate Decode graph with only the new KV row returned.
Optionally join the original layer's input mixer and residual/MoE graphs.
This is a separate execution contract from a packaged single-row core.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from onnx import version_converter

from ..common.artifacts import digest, record_artifacts
from ..common.compiler import compile_onnx, fp16_ports
from ..common.graph_io import publish_model, rewrite
from .layout import CHECKPOINT_REVISION, HIDDEN

ROWS = 4
CAPACITY = 512
HISTORY = CAPACITY - ROWS
HEADS = 2
HEAD_WIDTH = 256


def causal_mask(occupied: int) -> torch.Tensor:
    if not 0 <= occupied <= HISTORY:
        raise ValueError("Insufficient room for four causal attention rows")
    mask = torch.full((1, 1, ROWS, CAPACITY), -10000.0)
    mask[..., :occupied] = 0
    mask[..., HISTORY:] = torch.triu(mask[..., HISTORY:], diagonal=1)
    return mask


def check_serial(step, rotary, generator, occupied: int):
    """Compare one block with four calls using the original M1 scratch slot."""
    hidden = torch.randn(1, ROWS, HIDDEN, generator=generator) * 0.12
    positions = torch.arange(occupied, occupied + ROWS)[None, None]
    cos, sin = rotary(hidden, positions)
    past = [
        torch.randn(1, HEADS, HISTORY, HEAD_WIDTH, generator=generator) * 0.12 for _ in range(2)
    ]
    for tensor in past:
        tensor[:, :, occupied:].zero_()
    inputs = hidden, cos, sin, *past, causal_mask(occupied)
    output, keys, values = step(*inputs)
    previous = [torch.nn.functional.pad(tensor, (0, 0, 0, ROWS - 1)) for tensor in past]
    outputs = []
    for row in range(ROWS):
        mask = torch.zeros(1, 1, 1, CAPACITY)
        mask[..., occupied + row : -1] = -10000.0
        current = (tensor[:, row : row + 1] for tensor in inputs[:3])
        result, *returned = step(*current, *previous, mask)
        outputs.append(result)
        for cache, new, full in zip(previous, returned, (keys, values), strict=True):
            torch.testing.assert_close(new[:, :, -1], full[:, :, HISTORY + row], rtol=0, atol=3e-5)
            if occupied + row < CAPACITY - 1:
                cache[:, :, occupied + row] = new[:, :, -1]
    serial = torch.cat(outputs, dim=1)
    torch.testing.assert_close(output, serial, rtol=0, atol=3e-5)

    changed = hidden.clone()
    changed[:, -1] *= -2
    perturbed = step(changed, *inputs[1:])[0]
    torch.testing.assert_close(output[:, :-1], perturbed[:, :-1], rtol=0, atol=0)
    return inputs, float((output - serial).abs().max())


def expose_new_rows(graph: onnx.GraphProto, rows: int) -> None:
    """Return the current rows directly without slicing materialized history."""
    rewrite(graph, "current-rows", rows=rows)


def expand_rotary(graph: onnx.GraphProto) -> None:
    """Split Q and K rotary products, preserving the original M1 control elsewhere."""
    rewrite(graph, "split-rotary")


@torch.no_grad()
def export_block(checkpoint: Path, index: int, target: Path) -> dict[int, float]:
    # The pinned Transformers overlay is required only for checkpoint execution.
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

    from .attention import INPUTS, OUTPUTS, AttentionStep, load_attention

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    step = AttentionStep(load_attention(checkpoint, config, index, capacity=CAPACITY)).eval()
    rotary = Qwen4MoeTextRotaryEmbedding(config)
    generator = torch.Generator().manual_seed(3617 + index)
    errors = {}
    for prefix in (0, 96, HISTORY):
        inputs, errors[prefix] = check_serial(step, rotary, generator, prefix)
    torch.onnx.export(
        step,
        inputs,
        str(target),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(target)
    expose_new_rows(model.graph, ROWS)
    expand_rotary(model.graph)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    return errors


def export_step(checkpoint: Path, index: int, target: Path) -> dict[str, float]:
    """Preserve the validated M1 graph through the final KV append."""
    from .attention import export_core

    control = target.parent / "single-row"
    source = export_core(checkpoint, control, index, CAPACITY)
    model = onnx.load(source)
    expose_new_rows(model.graph, 1)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    return json.loads((control / "manifest.json").read_text())["max_abs_vs_reference_by_prefix"]


def join_mixers(
    index: int, rows: int, before: Path, source: Path, after: Path, target: Path
) -> None:
    with TemporaryDirectory() as tmp:
        core = Path(tmp) / "core.onnx"
        onnx.save(version_converter.convert_version(onnx.load(source), 19), core)
        publish_model(
            core,
            target,
            "join-attention",
            pre=str(before.resolve()),
            post=str(after.resolve()),
            layer=index,
            rows=rows,
        )


def execute(args):
    args.output = Path(args.output)
    args.checkpoint = Path(args.checkpoint)
    args.mixers = Path(args.mixers) if args.mixers else None
    args.output.mkdir(parents=True)
    core = args.output / "core.onnx"
    if args.rows == 1:
        errors = export_step(args.checkpoint, args.layer, core)
    else:
        errors = export_block(args.checkpoint, args.layer, core)
    sources = {core.name: digest(core)}
    source = core
    if args.mixers:
        pre = args.mixers / "pre-source/pre.onnx"
        post = args.mixers / "post-source/post.onnx"
        source = args.output / "joined.onnx"
        join_mixers(args.layer, args.rows, pre, core, post, source)
        sources.update({path.name: digest(path) for path in (pre, post, source)})
    metadata = dict(
        checkpoint_revision=CHECKPOINT_REVISION,
        layer=args.layer,
        rows=args.rows,
        capacity=CAPACITY,
        source=source.name,
        source_sha256=sources,
        core_reference="checkpoint" if args.rows == 1 else "serial_attention",
        core_max_abs_by_prefix=errors,
    )
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.compile:
        from .attention import INPUTS, OUTPUTS

        target = args.output / "w8a16"
        target.mkdir()
        outputs = ("output", *OUTPUTS[1:]) if args.mixers else OUTPUTS
        compile_onnx(
            source,
            target,
            inputs=fp16_ports(INPUTS),
            outputs=fp16_ports(outputs),
            cores=1,
            precision="w8a16",
            enable_moe_tc=False if args.mixers else None,
        )
        record_artifacts(target)
