"""Export one contiguous Gemma4-14B-A4B Session stage from the original checkpoint."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from tools.reference.rk1828_dense import Checkpoint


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


class RankedExperts(nn.Module):
    """Project groups of eight experts to keep RK1828 command buffers bounded."""

    def __init__(self, experts):
        super().__init__()
        gate, up = experts.gate_up_proj.detach().chunk(2, dim=1)
        if gate.shape[0] != 64:
            raise ValueError("Expected the Gemma4 64-expert layout")
        self.register_buffer("gate", gate.flatten(0, 1).contiguous())
        self.register_buffer("up", up.flatten(0, 1).contiguous())
        self.register_buffer("down", experts.down_proj.detach().transpose(0, 1).flatten(1))
        self.activation = experts.act_fn
        self.width = gate.shape[1]

    def forward(self, hidden, selected, weights):
        if selected is not None:
            raise ValueError("Expected dense routing weights")
        branches = []
        for first in range(0, 64, 8):
            end = first + 8
            span = slice(first * self.width, end * self.width)
            gate = self.activation(F.linear(hidden, self.gate[span]))
            rows = (gate * F.linear(hidden, self.up[span])).reshape(-1, 8, self.width)
            weighted = rows * weights[:, first:end].unsqueeze(-1)
            branches.append(F.linear(weighted.flatten(1), self.down[:, span]))
        return sum(branches[1:], branches[0])


class Segment(nn.Module):
    def __init__(self, source, start, end):
        super().__init__()
        cfg = self.config = source.config
        self.kinds = cfg.layer_types[start:end]
        self.rope = source.rope
        self.layers = nn.ModuleList()
        for i in range(start, end):
            layer = source.layer(i)
            if getattr(layer.self_attn, "is_kv_shared_layer", False):
                raise ValueError("Session segments require independent KV states")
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
            logits = F.linear(self.norm(x).index_select(1, keep), self.head)
            return torch.tanh(logits / cap) * cap
        return x


@torch.no_grad()
def execute(args):
    source = Checkpoint(Path(args.checkpoint))
    cfg = source.config
    if (
        cfg.model_type != "gemma4_text"
        or not cfg.enable_moe_block
        or cfg.sliding_window != 1024
        or len(cfg.layer_types) != 30
        or cfg.num_hidden_layers != 30
    ):
        raise ValueError("Expected Gemma4-14B-A4B")
    model = Segment(source, args.start, args.end).eval()
    pos = torch.arange(7)[None]
    mask = torch.ones(1, 7)
    x = source.tensor("embed_tokens.weight", rows=[2, 105, 2364, 107, 818, 4796, 5395])
    inputs = [x * cfg.hidden_size**0.5, mask, pos, mask.clone(), pos.clone()]
    names = ["input_embeds", "attention_mask", "position_ids", "attention_mask_1", "position_ids_1"]
    dynamic = {name: {1: "sequence"} for name in names}
    if model.last:
        names.append("num_logits_to_keep")
        inputs.append(torch.tensor([6], dtype=torch.int32))
    else:
        dynamic["output"] = {1: "sequence"}
    output = Path(args.output)
    output.mkdir()
    path = output / "block.onnx"
    torch.onnx.export(
        model,
        tuple(inputs),
        str(path),
        opset_version=19,
        input_names=names,
        output_names=["output"],
        dynamic_axes=dynamic,
        dynamo=True,
        external_data=True,
    )
