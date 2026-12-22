"""Static one-token decoder graphs for Qwen3.5-9B and Gemma4 text.

Use one process and a fresh directory per layer. Only offline tests may use
a local layer fixture. A deployable conversion must use the verified checkpoint.
"""

import argparse
import json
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


class Checkpoint:
    """Load only requested tensors, leaving large embedding tables on disk."""

    def __init__(self, root: Path, fixture: Path | None = None):
        self.config = AutoConfig.from_pretrained(root, local_files_only=True).get_text_config()
        self.config._attn_implementation = "eager"
        cfg = self.config
        self.unified = cfg.model_type == "gemma4_unified_text"
        self.gemma = self.unified or cfg.model_type == "gemma4_text"
        if self.unified:
            if (
                cfg.hidden_size,
                cfg.num_hidden_layers,
                cfg.hidden_size_per_layer_input,
                cfg.num_kv_shared_layers,
                cfg.enable_moe_block,
                cfg.attention_k_eq_v,
                cfg.intermediate_size,
                cfg.num_attention_heads,
            ) != (3840, 48, 0, 0, False, True, 15360, 16):
                raise ValueError("Expected the Gemma4-12B unified text decoder")
        elif self.gemma and cfg.enable_moe_block:
            cfg._experts_implementation = "eager"
            if (
                cfg.hidden_size,
                cfg.num_hidden_layers,
                cfg.hidden_size_per_layer_input,
                cfg.num_kv_shared_layers,
                cfg.top_k_experts,
                cfg.moe_intermediate_size,
                cfg.hidden_activation,
            ) != (2816, 30, 0, 0, 8, 704, "gelu_pytorch_tanh") or cfg.num_experts != 64:
                raise ValueError("Expected a 64-expert Gemma4 text decoder")
        elif self.gemma:
            if (
                cfg.hidden_size,
                cfg.num_hidden_layers,
                cfg.hidden_size_per_layer_input,
                cfg.num_kv_shared_layers,
                cfg.enable_moe_block,
            ) != (2560, 42, 256, 18, False):
                raise ValueError("Expected the dense Gemma4 text decoder")
        elif (
            cfg.model_type,
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            cfg.linear_conv_kernel_dim,
            cfg.rms_norm_eps,
        ) != ("qwen3_5_text", 4096, 32, 16, 32, 128, 128, 4, 1e-6):
            raise ValueError("Expected the Qwen3.5-9B text decoder")
        self.fixture = fixture
        self.paths = {}
        for path in [fixture] if fixture else sorted(root.glob("*.safetensors")):
            with safe_open(path, framework="pt") as handle:
                for key in handle.keys():
                    if key in self.paths:
                        raise ValueError(f"Duplicate checkpoint tensor {key}")
                    self.paths[key] = path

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
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden):
        x = self.layer.input_layernorm(hidden)
        mixer = self.layer.linear_attn
        return torch.cat(
            (mixer.in_proj_qkv(x), mixer.in_proj_z(x), mixer.in_proj_a(x), mixer.in_proj_b(x)),
            dim=-1,
        )


def delta_weights(layer):
    """Match specferry_qwen35_9b_delta_open, keeping the recurrence in FP32."""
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

    def __init__(self, key, value):
        self.past = key, value

    def update(self, key, value, layer_idx):
        self.row = key, value
        return tuple(
            torch.cat((past, new), dim=2) for past, new in zip(self.past, self.row, strict=True)
        )


class AttentionStep(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.shared = getattr(layer.self_attn, "is_kv_shared_layer", False)

    def forward(self, hidden, cos, sin, key, value, mask, ple=None):
        extra = {}
        cache = AppendRow(key, value)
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


def cache_owner(config, index):
    """A shared Gemma layer reads the last non-sharing layer of its own attention type."""
    first = config.num_hidden_layers - getattr(config, "num_kv_shared_layers", 0)
    if index < first:
        return index
    return next(
        i for i in reversed(range(first)) if config.layer_types[i] == config.layer_types[index]
    )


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
            outputs=fp16_ports(outputs),
            cores=cores,
            precision=precision,
        )


@torch.no_grad()
def export_layer(source, index, target, capacity, cores, precision):
    cfg = source.config
    layer = source.layer(index)
    hidden = torch.zeros(1, 1, cfg.hidden_size)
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
        delta_weights(layer).numpy().tofile(target / "delta.f32")
        export_step(
            target / "projection",
            DeltaProjection(layer),
            dict(hidden=hidden),
            ("projection",),
            cores,
            precision,
        )
        export_step(
            target / "output",
            DeltaOutput(layer),
            dict(hidden=hidden, mixed=torch.zeros(1, 1, layer.linear_attn.out_proj.in_features)),
            ("result",),
            cores,
            precision,
        )
    else:
        if source.gemma and cfg.enable_moe_block:
            from .gemma4.moe import PackedExperts

            packed = PackedExperts(layer.experts)
            sample = source.tensor("embed_tokens.weight", [2, 106, 1000, 12000])
            _, weights, selected = layer.router(sample)
            values = layer.pre_feedforward_layernorm_2(sample)
            reference = layer.experts(values, selected, weights)
            actual = packed(values, selected, weights)
            error = (actual - reference).norm() / reference.norm()
            if not error < 1e-5:
                raise ValueError(f"Packed expert mismatch: {error}")
            info.update(moe=True, num_experts=cfg.num_experts, expert_relative_l2=error.item())
            layer.experts = packed
        step = AttentionStep(layer)
        cos, sin = source.rotary(index, torch.zeros(1, 1, dtype=torch.long))
        attn = layer.self_attn
        owner = cache_owner(cfg, index)
        heads = cfg.num_attention_heads // attn.num_key_value_groups
        slots = capacity if step.shared else capacity - 1
        cache = torch.zeros(1, heads, slots, attn.head_dim)
        inputs = dict(
            hidden=hidden,
            cos=cos,
            sin=sin,
            key=cache,
            value=cache.clone(),
            mask=torch.zeros(1, 1, 1, capacity),
        )
        if source.gemma and cfg.hidden_size_per_layer_input:
            inputs["ple"] = torch.zeros(1, 1, cfg.hidden_size_per_layer_input)
        info.update(cache_owner=owner, cache_shape=list(cache.shape))
        outputs = ("result",) if step.shared else ("result", "new_key", "new_value")
        export_step(target / "attention", step, inputs, outputs, cores, precision)
    (target / "layer.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fixture", type=Path, help="Offline only, local layer keys without model.language_model"
    )
    parser.add_argument("--capacity", type=int, choices=(128, 512, 1024, 2048), default=128)
    parser.add_argument("--cores", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument(
        "--precision", choices=("w4a16", "w6a16", "w8a16"), help="Default exports ONNX only"
    )
    args = parser.parse_args()
    source = Checkpoint(args.checkpoint, args.fixture)
    if not 0 <= args.layer < source.config.num_hidden_layers:
        parser.error("Layer index outside checkpoint")
    export_layer(source, args.layer, args.output, args.capacity, args.cores, args.precision)


if __name__ == "__main__":
    main()
