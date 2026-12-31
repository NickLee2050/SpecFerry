"""Independent eager BF16 text model for the offline greedy reference."""

from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig

from tools.deploy.export.rk1828.common.greedy import sample


def model_class(config):
    if config.model_type == "gemma4_unified_text":
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedForCausalLM,
        )

        return Gemma4UnifiedForCausalLM
    if config.model_type == "gemma4_text":
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

        return Gemma4ForCausalLM
    if config.model_type == "qwen3_5_text":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM
    raise ValueError(f"Unsupported text decoder {config.model_type}")


def load_model(root, config):
    source = root
    state = None
    if config.model_type in ("gemma4_text", "gemma4_unified_text"):
        # The multimodal checkpoints nest the entire decoder under
        # model.language_model. Never initialize the separate vision/audio models.
        prefix = "model.language_model."
        with safe_open(root / "model.safetensors", framework="pt") as weights:
            state = {
                "model." + name.removeprefix(prefix): weights.get_tensor(name)
                for name in weights.keys()
                if name.startswith(prefix)
            }
        source = None
    model, info = model_class(config).from_pretrained(
        source,
        state_dict=state,
        config=config,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        use_kernels=False,
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete text model: {str(info)[:650]}")
    return model.eval()


def execute(args):
    if not args.first:
        return sample(args, None)
    root = Path(args.checkpoint)
    config = AutoConfig.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    ).get_text_config()
    return sample(args, lambda: (load_model(root, config), None))
