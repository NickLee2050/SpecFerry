"""Gemma4 MoE layer with device-resident residual and host-selected expert weights."""

import torch
from torch import nn

from ..common.compiler import compile_onnx, fp16_ports
from ..dense import AppendRow, AttentionStep, export_step
from .moe import GroupedExperts
from .rows import causal_mask, pack_inputs


class AttentionScores(nn.Module):
    def __init__(self, layer, width, heads, capacity, *, channel_softmax=False):
        super().__init__()
        self.layer = layer
        self.fields = (layer.hidden_size, width, width, capacity)
        self.heads = heads
        self.channel_softmax = channel_softmax

    def forward(self, bundle, history):
        hidden, cos, sin, mask = bundle.split(self.fields, dim=-1)
        cache = AppendRow(*history.split(self.heads, dim=1))
        layer = self.layer
        attention, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(hidden),
            position_embeddings=(cos, sin),
            attention_mask=mask.unsqueeze(1),
            shared_kv_states={},
            past_key_values=cache,
        )
        residual = (hidden + layer.post_attention_layernorm(attention)).flatten(0, 1)
        router = layer.router
        logits = router.proj(router.norm(residual) * router.scale * router.scalar_root_size)
        updates = [x.transpose(1, 2).flatten(2) for x in cache.row]
        if self.channel_softmax:
            # Keep the expert axis explicit across the two compiled shapes.
            scores = logits.reshape(-1, 64, 1, 1).softmax(1).reshape(-1, 64)
        else:
            scores = logits.softmax(-1)
        return residual, scores, torch.cat(updates, -1)


class RoutedFFN(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.experts = GroupedExperts(layer.experts)

    def forward(self, residual, scales):
        layer = self.layer
        dense = layer.mlp(layer.pre_feedforward_layernorm(residual))
        expert = self.experts.weighted(layer.pre_feedforward_layernorm_2(residual), scales)
        dense = layer.post_feedforward_layernorm_1(dense)
        mixed = dense + layer.post_feedforward_layernorm_2(expert)
        return (residual + layer.post_feedforward_layernorm(mixed)) * layer.layer_scalar


def export_ffn_pair(target, ffn, inputs, precision):
    """Compile M1 and M128 against one FFN weight stream."""
    shapes = [[[m, 2816], [m, 64]] for m in (1, 128)]
    if [list(x.shape) for x in inputs.values()] != shapes[1]:
        raise ValueError("Expected M128 residual and routing scales")
    target.mkdir()
    model = target / "step.onnx"
    torch.onnx.export(
        ffn.eval(),
        tuple(inputs.values()),
        str(model),
        input_names=list(inputs),
        output_names=["result"],
        dynamic_axes={name: {0: "rows"} for name in (*inputs, "result")},
        opset_version=17,
        dynamo=False,
    )
    compile_onnx(
        model,
        target,
        inputs=fp16_ports(tuple(inputs)),
        outputs=fp16_ports(("result",)),
        cores=8,
        precision=precision,
        dynamic_input=shapes,
    )


@torch.no_grad()
def export(source, index, hidden, target, *, capacity=512, precision="w6a16", ffn_pair=False):
    """Check against the original layer before compiling either part."""
    cfg = source.config
    rows = hidden.shape[1]
    if (
        not source.gemma
        or not cfg.enable_moe_block
        or not 0 <= index < 30
        or hidden.shape != (1, rows, 2816)
        or rows not in (16, 128)
        or capacity != 512
        or precision != "w6a16"
    ):
        raise ValueError("Expected Gemma4-14B-A4B W6 C512 M16 or M128")
    layer = source.layer(index)
    heads = cfg.num_attention_heads // layer.self_attn.num_key_value_groups
    cos, sin = source.rotary(index, torch.arange(rows).unsqueeze(0))
    cache = hidden.new_zeros(1, heads, capacity - rows, layer.self_attn.head_dim)
    mask = causal_mask(rows, 0, False, capacity)
    inputs = pack_inputs(hidden, cos, sin, cache, cache.clone(), mask)
    expected, key, value = AttentionStep(layer)(hidden, cos, sin, cache, cache.clone(), mask)
    attention = AttentionScores(layer, cos.size(-1), heads, capacity)
    ffn = RoutedFFN(layer)
    residual, scores, kv = attention(**inputs)
    probs, weights, indices = layer.router(residual)
    scales = torch.zeros_like(scores).scatter_(1, indices, weights)
    torch.testing.assert_close(scores, probs)
    expected_kv = torch.cat([x.transpose(1, 2).flatten(2) for x in (key, value)], -1)
    torch.testing.assert_close(kv, expected_kv)
    actual = ffn(residual, scales)
    torch.testing.assert_close(actual, expected[0], atol=1e-4, rtol=1e-4)
    target.mkdir()
    layer.router.per_expert_scale.float().numpy().tofile(target / "scale.f32")
    for name, x in dict(result=expected, kv=kv, scores=scores, scales=scales).items():
        x.float().numpy().tofile(target / f"{name}.f32")
    inputs["bundle"].half().numpy().tofile(target / "bundle.f16")
    (target / "shape").write_text(f"{index} {rows}\n")
    if ffn_pair:
        torch.testing.assert_close(ffn(residual[:1], scales[:1]), actual[:1], atol=1e-4, rtol=1e-4)
        residual.half().numpy().tofile(target / "residual.f16")
        return export_ffn_pair(
            target / "ffn", ffn, dict(residual=residual, scales=scales), precision
        )
    export_step(target / "attention", attention, inputs, ("residual", "scores", "kv"), 1, precision)
    inputs = dict(residual=residual, scales=scales)
    export_step(target / "ffn", ffn, inputs, ("result",), 8, precision)


@torch.no_grad()
def export_attention_pair(source, index, hidden, target, *, partner=1, channel_softmax=True):
    """Only the M1 partner supports generation. Other pairs probe the shared M128 path."""
    if partner not in (1, 4, 8, 16, 32, 64):
        raise ValueError("Unsupported M128 partner")
    if not 0 <= index < 30 or not source.config.enable_moe_block or hidden.shape != (1, 129, 2816):
        raise ValueError("Expected local or global Gemma4 routing probe")
    layer = source.layer(index)
    heads = source.config.num_attention_heads // layer.self_attn.num_key_value_groups
    width = layer.self_attn.head_dim
    attention = AttentionScores(layer, width, heads, 512, channel_softmax=channel_softmax).eval()
    names = ("residual", "scores", "kv")
    shapes = []
    target.mkdir()
    history = hidden.new_zeros(1, 2 * heads, 511, width)
    for rows, pos in ((128, 0), (1, 128)):
        cos, sin = source.rotary(index, torch.arange(pos, pos + rows).unsqueeze(0))
        x = hidden[:, pos : pos + rows]
        k, v = history[:, :, : 512 - rows].split(heads, dim=1)
        mask = causal_mask(rows, pos, False, 512)
        ports = pack_inputs(x, cos, sin, k, v, mask)
        outputs = attention(**ports)
        shapes.append([list(t.shape) for t in ports.values()])
        ports["bundle"].half().numpy().tofile(target / f"bundle{rows}.f16")
        for name, value in zip(names, outputs, strict=True):
            value.float().numpy().tofile(target / f"{name}{rows}.f32")
        if rows == 128:
            example = ports
            history[:, :, :128] = outputs[2].reshape(1, 128, 2 * heads, width).transpose(1, 2)
    model = target / "step.onnx"
    torch.onnx.export(
        attention,
        tuple(example.values()),
        str(model),
        input_names=list(example),
        output_names=list(names),
        dynamic_axes={
            "bundle": {1: "rows"},
            "history": {2: "past"},
            "kv": {1: "rows"},
            "residual": {0: "rows"},
            "scores": {0: "rows"},
        },
        opset_version=17,
        dynamo=False,
    )
    shapes[1][0][1] = partner
    shapes[1][1][2] = 512 - partner
    compile_onnx(
        model,
        target,
        inputs=fp16_ports(tuple(example)),
        outputs=fp16_ports(names),
        cores=1,
        precision="w6a16",
        dynamic_input=shapes[::-1],
    )
