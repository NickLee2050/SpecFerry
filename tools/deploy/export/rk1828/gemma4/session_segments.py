"""Export one contiguous Gemma4-14B-A4B Session stage from the original checkpoint."""

from pathlib import Path

import onnx
import torch
from torch import nn
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextRotaryEmbedding

from ..common.graph_io import edit_model
from ..common.planner import plan
from ..dense import Checkpoint
from .moe import GroupedExperts

BOUNDARIES = (0, 8, 16, 24, 30)


class RankedRouter(nn.Module):
    """Select eight experts without producing or consuming dynamic integer indices."""

    def __init__(self, router):
        super().__init__()
        self.router = router
        self.register_buffer("earlier", torch.ones(64, 64).tril(-1))
        self.register_buffer("later", 1 - self.earlier)

    def weights(self, scores):
        candidate = scores.unsqueeze(-1)
        others = scores.unsqueeze(-2)
        # Break ties by ascending expert ID, including ties at the eighth score.
        wins = (others > candidate).float() * self.later
        wins = wins + (others >= candidate).float() * self.earlier
        selected = scores * (wins.sum(-1) < 8.0).float()
        return selected / selected.sum(-1, keepdim=True) * self.router.per_expert_scale

    def forward(self, hidden):
        router = self.router
        scores = router.proj(router.norm(hidden) * router.scale * router.scalar_root_size)
        scores = scores.softmax(-1)
        return scores, self.weights(scores), None


class RankedExperts(GroupedExperts):
    def forward(self, hidden, selected, weights):
        if selected is not None:
            raise ValueError("Expected dense routing weights")
        return self.weighted(hidden, weights)


class Segment(nn.Module):
    def __init__(self, source, index):
        super().__init__()
        cfg = self.config = source.config
        start, end = BOUNDARIES[index : index + 2]
        self.kinds = cfg.layer_types[start:end]
        self.rope = Gemma4TextRotaryEmbedding(cfg)
        self.layers = nn.ModuleList()
        for i in range(start, end):
            layer = source.layer(i)
            layer.router = RankedRouter(layer.router)
            layer.experts = RankedExperts(layer.experts)
            self.layers.append(layer)
        self.last = end == cfg.num_hidden_layers
        if self.last:
            self.norm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.norm.load_state_dict({"weight": source.tensor("norm.weight")})
            if not cfg.tie_word_embeddings or "lm_head.weight" in source.paths:
                raise ValueError("Expected a tied output projection")
            self.register_buffer("head", source.tensor("embed_tokens.weight"))

    def forward(self, x, mask, pos, local_mask, local_pos, keep=None):
        args = dict(config=self.config, inputs_embeds=x, past_key_values=None)
        causal = create_causal_mask(**args, attention_mask=mask, position_ids=pos)
        sliding = create_sliding_window_causal_mask(
            **args, attention_mask=local_mask, position_ids=local_pos
        )
        full_rope = self.rope(x, pos, "full_attention")
        local_rope = self.rope(x, local_pos, "sliding_attention")
        for layer, kind in zip(self.layers, self.kinds, strict=True):
            full = kind == "full_attention"
            x = layer(
                x,
                shared_kv_states={},
                position_embeddings=full_rope if full else local_rope,
                attention_mask=causal if full else sliding,
                position_ids=pos if full else local_pos,
            )
        if self.last:
            cap = self.config.final_logit_softcapping
            logits = nn.functional.linear(self.norm(x).index_select(1, keep), self.head)
            return torch.tanh(logits / cap) * cap
        return x


@torch.no_grad()
def export(root, index, *, output, router_layout="baseline"):
    if router_layout not in ("baseline", "split-k"):
        raise ValueError(f"Unknown router layout: {router_layout}")
    source = Checkpoint(root)
    cfg = source.config
    if not cfg.enable_moe_block or cfg.sliding_window != 1024 or len(cfg.layer_types) != 30:
        raise ValueError("Expected Gemma4-14B-A4B")
    model = Segment(source, index).eval()
    pos = torch.arange(7)[None]
    mask = torch.ones(1, 7)
    x = source.tensor("embed_tokens.weight", [2, 105, 2364, 107, 818, 4796, 5395])
    args = [x[None] * cfg.hidden_size**0.5, mask, pos, mask.clone(), pos.clone()]
    names = ["input_embeds", "attention_mask", "position_ids", "attention_mask_1", "position_ids_1"]
    dynamic = {name: {1: "sequence"} for name in names}
    if model.last:
        names.append("num_logits_to_keep")
        args.append(torch.tensor([6], dtype=torch.int32))
    else:
        dynamic["output"] = {1: "sequence"}
    output.mkdir()
    path = output / "block.onnx"
    torch.onnx.export(
        model,
        tuple(args),
        str(path),
        opset_version=19,
        input_names=names,
        output_names=["output"],
        dynamic_axes=dynamic,
        dynamo=True,
        external_data=True,
    )
    if router_layout == "split-k":
        start, end = BOUNDARIES[index : index + 2]
        graph = edit_model(path, "split-routers", start=start, end=end)
        # Keep the large sidecar as exported. Only the small router weights are embedded.
        path.write_bytes(graph.SerializeToString())
        onnx.checker.check_model(str(path))
    validate_export(index, path)


def validate_export(index, path):
    """Check both fresh and cached ONNX graphs before RKNN conversion."""
    start, end = BOUNDARIES[index : index + 2]
    plan(
        "onnx",
        action="validate-routers",
        source=str(path.resolve()),
        start=start,
        end=end,
    )
    print("Validated layers", start, end, "routers", end - start)


def execute(args):
    export(
        Path(args.checkpoint),
        args.index,
        output=Path(args.output),
        router_layout=args.router_layout,
    )
