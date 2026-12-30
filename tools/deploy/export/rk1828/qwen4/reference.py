"""Run the pinned Qwen4 BF16 reference on the exact token IDs sent to both boards.

Use the checkpoint's trusted local tokenizer and Transformers overlay. A shared
prompt can round-trip to different token IDs under Qwen4's native segmentation.
Keep the supplied IDs after checking decoded text and record any differences.
"""

import json
import sys
from pathlib import Path

from ..common.greedy import sample


def _observe(tokenizer, rows):
    observed = []
    for row in rows:
        text = tokenizer.decode(row["input_ids"])
        entry = dict(text=text, canonical=tokenizer.encode(text, add_special_tokens=False))
        prefix = "<|im_start|>user\n"
        if text.startswith(prefix) and "<|im_end|>" in text:
            user = text.removeprefix(prefix).split("<|im_end|>", 1)[0]
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                enable_thinking=False,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
            entry["chat"] = [len(chat), tokenizer.decode(chat)]
        observed.append(entry)
    return observed


def _load(args):
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    checkpoint = Path(args.checkpoint)
    assets = checkpoint.parent / "reference-assets"
    sys.path.insert(0, str(assets))
    try:
        from canonical import tokenization_qwen4 as module

        if not Path(module.__file__).resolve().is_relative_to((assets / "canonical").resolve()):
            raise ValueError("Tokenizer module does not belong to this reference")
        tokenizer = module.Qwen4Tokenizer.from_pretrained(
            assets / "canonical", local_files_only=True
        )
    finally:
        sys.path.pop(0)
    if hasattr(args, "rows"):
        return _observe(tokenizer, args.rows)
    model, loading = Qwen4MoeForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_kernels=False,
        output_loading_info=True,
    )
    model.eval()
    (Path(args.output) / "loading.json").write_text(json.dumps(loading, indent=2, default=list))
    if any(
        loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("Reference loading mismatch, see loading.json")
    return model, tokenizer


def execute(args):
    if hasattr(args, "rows"):
        return _load(args)
    return sample(args, lambda: _load(args))
