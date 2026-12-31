"""Load Transformers decoder layers on demand and emit independent FP32 reference tensors."""

from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache


def library(config):
    if config.model_type == "gemma4_unified_text":
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedTextDecoderLayer,
            Gemma4UnifiedTextRotaryEmbedding,
        )

        return Gemma4UnifiedTextDecoderLayer, Gemma4UnifiedTextRotaryEmbedding
    if config.model_type == "gemma4_text":
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextDecoderLayer,
            Gemma4TextRotaryEmbedding,
        )

        return Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding
    if config.model_type == "qwen3_5_text":
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5TextRotaryEmbedding,
        )

        return Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding
    raise ValueError("Unsupported Transformers text model")


class Checkpoint:
    """Load one layer or selected embedding rows without materializing the whole model."""

    def __init__(self, root, fixtures=None):
        self.config = AutoConfig.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        ).get_text_config()
        self.config._attn_implementation = "eager"
        if getattr(self.config, "enable_moe_block", False):
            self.config._experts_implementation = "eager"
        self.decoder, rotary = library(self.config)
        self.rope = rotary(self.config)
        self.fixtures = fixtures
        self.paths = {}
        if fixtures:
            return
        for path in sorted(root.glob("*.safetensors")):
            with safe_open(path, framework="pt") as shard:
                for name in shard.keys():
                    if name in self.paths:
                        raise ValueError(f"Duplicate tensor {name}")
                    self.paths[name] = path

    def tensor(self, name, index=0, *, rows=None):
        key = name if self.fixtures else "model.language_model." + name
        path = Path(f"{self.fixtures}-{index}.safetensors") if self.fixtures else self.paths[key]
        with safe_open(path, framework="pt") as shard:
            if rows is not None:
                table = shard.get_slice(key)
                return torch.stack([table[i] for i in rows]).float().unsqueeze(0)
            return shard.get_tensor(key).float()

    def layer(self, index):
        with torch.device("meta"):
            layer = self.decoder(self.config, index)
        weights = {k: self.tensor(f"layers.{index}.{k}", index) for k in layer.state_dict()}
        layer.load_state_dict(weights, strict=True, assign=True)
        return layer.eval()


@torch.inference_mode()
def execute(args):
    source = Checkpoint(Path(args.checkpoint), args.fixtures)
    cfg, rope = source.config, source.rope
    gemma = cfg.model_type != "qwen3_5_text"
    shapes = {}

    def save(name, data):
        if data.dtype != torch.float32 or data.device.type != "cpu":
            raise ValueError("Expected CPU FP32 reference")
        shapes[name] = list(data.shape)
        with (Path(args.output) / f"{name}.f32").open("xb") as target:
            data.contiguous().numpy().tofile(target)

    hidden = source.tensor("embed_tokens.weight", rows=args.ids)
    if gemma:
        hidden *= cfg.hidden_size**0.5
    ple = None
    if getattr(cfg, "hidden_size_per_layer_input", 0):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

        with torch.device("meta"):
            model = Gemma4TextModel(cfg)
        for name in ("per_layer_model_projection", "per_layer_projection_norm"):
            weight = source.tensor(name + ".weight")
            getattr(model, name).load_state_dict({"weight": weight}, assign=True)
        table = source.tensor("embed_tokens_per_layer.weight", rows=args.ids)
        table = table.view(1, len(args.ids), cfg.num_hidden_layers, -1)
        ple = model.project_per_layer_inputs(hidden, table * cfg.hidden_size_per_layer_input**0.5)
        save("ple", ple)
    cache = DynamicCache(config=cfg)
    shared = {}
    pos = torch.arange(len(args.ids))[None]
    mask = torch.zeros(1, 1, pos.numel(), pos.numel()).masked_fill(pos > pos.T, -10000)
    for i in args.layers:
        layer = source.layer(i)
        extra = dict(shared_kv_states=shared) if gemma else {}
        if ple is not None:
            extra["per_layer_input"] = ple[:, :, i]
        delta = hasattr(layer, "linear_attn")
        hidden = layer(
            hidden,
            position_embeddings=rope(hidden, pos, cfg.layer_types[i])
            if gemma
            else rope(hidden, pos),
            attention_mask=None if delta else mask,
            past_key_values=cache,
            **extra,
        )
        save(f"layer.{i}.hidden", hidden)
        if delta:
            save(f"layer.{i}.convolution", cache.layers[i].conv_states[0])
            save(f"layer.{i}.recurrence", cache.layers[i].recurrent_states[0])
        elif not getattr(layer.self_attn, "is_kv_shared_layer", False):
            save(f"layer.{i}.key", cache.layers[i].keys)
            save(f"layer.{i}.value", cache.layers[i].values)
        del layer
    return shapes
