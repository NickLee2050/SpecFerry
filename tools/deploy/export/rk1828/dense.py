"""Static one-token decoder graphs for Qwen3.5 and Gemma4 text.

Use a fresh directory per layer. Only offline tests may use
a local layer fixture. A deployable conversion must use the verified checkpoint.
"""

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextRotaryEmbedding,
)

from .common.compiler import compile_onnx, fp16_ports
from .common.planner import plan


@lru_cache(maxsize=8)
def _profile(config):
    # Replays can reopen a checkpoint for every fixture. Plan all layers together.
    return plan("dense", operation="checkpoint", config=json.loads(config))


@lru_cache(maxsize=16)
def _graphs(**options):
    return plan("dense", operation="graph", **options)


def cache_owner(config, index):
    """A Gemma reader uses the last producer of its attention type."""
    return _profile(config.to_json_string(use_diff=False))["layers"][index]["owner"]


class Checkpoint:
    """Load only requested tensors, leaving large embedding tables on disk."""

    def __init__(self, root: Path, fixture: Path | None = None):
        self.config = AutoConfig.from_pretrained(root, local_files_only=True).get_text_config()
        self.config._attn_implementation = "eager"
        self.profile = _profile(self.config.to_json_string(use_diff=False))
        self.unified = self.profile["family"] == "unified"
        self.gemma = self.profile["gemma"]
        if self.profile["family"] == "moe":
            self.config._experts_implementation = "eager"
        self.fixture = fixture
        self.paths = {}
        for path in [fixture] if fixture else sorted(root.glob("*.safetensors")):
            with safe_open(path, framework="pt") as handle:
                for key in handle.keys():
                    if key in self.paths:
                        raise ValueError(f"Duplicate checkpoint tensor {key}")
                    self.paths[key] = path

    def graph(self, mode, index, rows, capacity, precision, **options):
        graphs = _graphs(
            family=self.profile["family"],
            mode=mode,
            rows=rows,
            capacity=capacity,
            precision=precision,
            fixture=self.fixture is not None,
            window=getattr(self.config, "sliding_window", None),
            **options,
        )
        if not 0 <= index < len(graphs) or graphs[index] is None:
            raise ValueError("Invalid layer for the selected dense graph")
        return graphs[index]

    def table(self, name):
        key = f"model.language_model.{name}.weight"
        return key, self.paths[key]

    def tensor(self, name, rows=None):
        key = name if self.fixture or name == "lm_head.weight" else "model.language_model." + name
        with safe_open(self.paths[key], framework="pt") as handle:
            if rows is not None:
                table = handle.get_slice(key)
                if isinstance(rows, slice):
                    return table[rows].float()
                return torch.stack([table[i] for i in rows]).float()
            return handle.get_tensor(key).float()

    def layer(self, index):
        cls = Gemma4TextDecoderLayer if self.gemma else Qwen3_5DecoderLayer
        if self.unified:
            from transformers.models.gemma4_unified.modeling_gemma4_unified import (
                Gemma4UnifiedTextDecoderLayer,
            )

            cls = Gemma4UnifiedTextDecoderLayer
        with torch.device("meta"):
            module = cls(self.config, index)
        spec = self.profile["layers"][index]
        if hasattr(module, "linear_attn"):
            if spec["kind"] != "linear_attention":
                raise ValueError("Expected a dense attention layer")
        else:
            attention = module.self_attn
            if (
                spec["heads"] * attention.num_key_value_groups != self.config.num_attention_heads
                or spec["width"] != attention.head_dim
                or (spec["owner"] != index) != getattr(attention, "is_kv_shared_layer", False)
            ):
                raise ValueError(f"Unexpected decoder attention layout at layer {index}")
        weights = {key: self.tensor(f"layers.{index}.{key}") for key in module.state_dict()}
        module.load_state_dict(weights, strict=True, assign=True)
        return module.eval()

    def rotary(self, index, positions):
        cfg = self.config
        dummy = torch.empty(1)
        if self.unified:
            from transformers.models.gemma4_unified.modeling_gemma4_unified import (
                Gemma4UnifiedTextRotaryEmbedding,
            )

            return Gemma4UnifiedTextRotaryEmbedding(cfg)(dummy, positions, cfg.layer_types[index])
        if self.gemma:
            return Gemma4TextRotaryEmbedding(cfg)(dummy, positions, cfg.layer_types[index])
        return Qwen3_5TextRotaryEmbedding(cfg)(dummy, positions)


class PerLayerInputs(nn.Module):
    """Combine Gemma's token-specific table row with its projected text embedding."""

    def __init__(self, checkpoint):
        super().__init__()
        cfg = checkpoint.config
        self.width = cfg.hidden_size_per_layer_input
        self.layers = cfg.num_hidden_layers
        self.scale = cfg.hidden_size**-0.5
        self.register_buffer("projection", checkpoint.tensor("per_layer_model_projection.weight"))
        self.norm = Gemma4RMSNorm(self.width, eps=cfg.rms_norm_eps)
        self.norm.load_state_dict({"weight": checkpoint.tensor("per_layer_projection_norm.weight")})

    def forward(self, hidden, table):
        shape = (*hidden.shape[:-1], self.layers, self.width)
        projected = nn.functional.linear(hidden, self.projection) * self.scale
        return (
            self.norm(projected.reshape(shape)) + table.reshape(shape) * self.width**0.5
        ) * 2**-0.5


class DeltaProjection(nn.Module):
    """Keep the QKV, Z, A, B column order for every projection grouping."""

    def __init__(self, layer, grouping="separate"):
        super().__init__()
        self.layer = layer
        if grouping not in ("separate", "gates", "all"):
            raise ValueError("Unknown projection grouping")
        self.grouping = grouping
        if grouping != "separate":
            mixer = layer.linear_attn
            parts = [mixer.in_proj_a, mixer.in_proj_b]
            if grouping == "all":
                parts = [mixer.in_proj_qkv, mixer.in_proj_z, *parts]
            if any(part.bias is not None for part in parts):
                raise ValueError("Packed projections require bias-free weights")
            self.register_buffer("packed", torch.cat([part.weight.detach() for part in parts]))

    def forward(self, hidden):
        x = self.layer.input_layernorm(hidden)
        mixer = self.layer.linear_attn
        if self.grouping == "all":
            return nn.functional.linear(x, self.packed)
        if self.grouping == "gates":
            gates = nn.functional.linear(x, self.packed)
            return torch.cat((mixer.in_proj_qkv(x), mixer.in_proj_z(x), gates), dim=-1)
        return torch.cat(
            (mixer.in_proj_qkv(x), mixer.in_proj_z(x), mixer.in_proj_a(x), mixer.in_proj_b(x)),
            dim=-1,
        )


def delta_weights(layer):
    """Keep convolution, gates and normalization parameters in FP32."""
    mixer = layer.linear_attn
    return (
        torch.cat(
            [
                x.flatten()
                for x in (mixer.conv1d.weight, mixer.dt_bias, mixer.A_log, mixer.norm.weight)
            ]
        )
        .detach()
        .float()
    )


class DeltaOutput(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, mixed):
        x = hidden + self.layer.linear_attn.out_proj(mixed)
        return x + self.layer.mlp(self.layer.post_attention_layernorm(x))


class AppendRow:
    """Transformers cache adapter. Only the new KV row crosses the output boundary."""

    def __init__(self, key, value, repeat_current_kv=False):
        self.past = key, value
        self.repeat_current_kv = repeat_current_kv

    def update(self, key, value, layer_idx):
        self.row = key, value
        # The causal mask can place earlier rows of this block and the query's own
        # row in distinct physical bands without repeating either projection.
        copies = 2 if self.repeat_current_kv else 1
        return tuple(
            torch.cat((past,) + (new,) * copies, dim=2)
            for past, new in zip(self.past, self.row, strict=True)
        )


class AttentionStep(nn.Module):
    def __init__(self, layer, *, repeat_current_kv=False):
        super().__init__()
        self.layer = layer
        self.shared = getattr(layer.self_attn, "is_kv_shared_layer", False)
        self.repeat_current_kv = repeat_current_kv
        if self.shared and repeat_current_kv:
            raise ValueError("Repeating current KV requires a KV producer")

    def forward(self, hidden, cos, sin, key, value, mask, ple=None):
        extra = {}
        cache = AppendRow(key, value, self.repeat_current_kv)
        if ple is not None:
            extra["per_layer_input"] = ple
        if hasattr(self.layer.self_attn, "is_kv_shared_layer"):
            extra["shared_kv_states"] = {self.layer.self_attn.layer_type: (key, value)}
        result = self.layer(
            hidden,
            position_embeddings=(cos, sin),
            attention_mask=mask,
            past_key_values=None if self.shared else cache,
            **extra,
        )
        if self.shared:
            return result
        return result, *cache.row


def export_delta(layer, hidden, graph, target, cores, precision):
    delta_weights(layer).numpy().tofile(target / "delta.f32")
    export_step(
        target / "projection",
        DeltaProjection(layer, graph["grouping"]),
        dict(hidden=hidden),
        graph["projection"],
        cores,
        precision,
    )
    mixed = torch.zeros(*hidden.shape[:-1], layer.linear_attn.out_proj.in_features)
    export_step(
        target / "output",
        DeltaOutput(layer),
        dict(hidden=hidden, mixed=mixed),
        graph["outputs"],
        cores,
        precision,
    )


def pack_experts(source, layer, grouped=False):
    from .gemma4.moe import GroupedExperts, PackedExperts

    packed = (GroupedExperts if grouped else PackedExperts)(layer.experts)
    sample = source.tensor("embed_tokens.weight", [2, 106, 1000, 12000])
    _, weights, selected = layer.router(sample)
    values = layer.pre_feedforward_layernorm_2(sample)
    reference = layer.experts(values, selected, weights)
    actual = packed(values, selected, weights)
    error = (actual - reference).norm() / reference.norm()
    if not error < 1e-5:
        raise ValueError(f"Packed expert mismatch: {error}")
    layer.experts = packed
    return error.item()


def attention_inputs(source, index, graph, rows, mask):
    cfg = source.config
    cos, sin = source.rotary(index, torch.arange(rows).unsqueeze(0))
    cache = torch.zeros(graph["cache"])
    inputs = dict(
        hidden=torch.zeros(1, rows, cfg.hidden_size),
        cos=cos,
        sin=sin,
        key=cache,
        value=cache.clone(),
        mask=mask,
    )
    if source.gemma and cfg.hidden_size_per_layer_input:
        inputs["ple"] = torch.zeros(1, rows, cfg.hidden_size_per_layer_input)
    return inputs


def export_step(directory, module, inputs, outputs, cores, precision):
    directory.mkdir()
    model = directory / "step.onnx"
    torch.onnx.export(
        module.eval(),
        tuple(inputs.values()),
        str(model),
        input_names=list(inputs),
        output_names=list(outputs),
        opset_version=17,
        dynamo=False,
    )
    if precision:
        compile_onnx(
            model,
            directory,
            inputs=fp16_ports(tuple(inputs)),
            outputs=fp16_ports(tuple(outputs)),
            cores=cores,
            precision=precision,
        )


@torch.no_grad()
def export_layer(source, index, target, capacity, cores, precision):
    cfg = source.config
    graph = source.graph("step", index, 1, capacity, precision)
    layer = source.layer(index)
    target.mkdir()
    info = dict(
        model=cfg.model_type,
        layer=index,
        capacity=capacity,
        precision=precision,
        cores=cores,
        fixture=source.fixture is not None,
        kind=cfg.layer_types[index],
    )
    if hasattr(layer, "linear_attn"):
        export_delta(layer, torch.zeros(1, 1, cfg.hidden_size), graph, target, cores, precision)
    else:
        if source.profile["family"] == "moe":
            error = pack_experts(source, layer)
            info.update(moe=True, num_experts=cfg.num_experts, expert_relative_l2=error)
        step = AttentionStep(layer)
        inputs = attention_inputs(source, index, graph, 1, torch.zeros(1, 1, 1, capacity))
        info.update(cache_owner=graph["owner"], cache_shape=graph["cache"])
        export_step(target / "attention", step, inputs, graph["outputs"], cores, precision)
    return info


def execute(args):
    source = Checkpoint(Path(args.checkpoint), Path(args.fixture) if args.fixture else None)
    return export_layer(
        source, args.layer, Path(args.output), args.capacity, args.cores, args.precision
    )
