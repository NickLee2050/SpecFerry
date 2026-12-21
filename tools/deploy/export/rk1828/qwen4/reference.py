"""Run the pinned Qwen4 BF16 reference on the exact token IDs sent to both boards.

Use the checkpoint's trusted local tokenizer and Transformers overlay. A shared
prompt can round-trip to different token IDs under Qwen4's native segmentation.
Keep the supplied IDs after checking decoded text and record any differences.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .layout import CHECKPOINT_REVISION, PACKAGE_CAPACITIES


def load_requests(tokenizer, workload: Path, token_file: Path):
    prompts = json.loads(workload.read_text())
    pending = {prompt: name for name, prompt in prompts.items()}
    if not pending or len(pending) != len(prompts):
        raise ValueError("Workload must contain distinct prompts")

    requests = {}
    checks = {}
    for line in token_file.read_text().splitlines():
        if not line.strip():
            continue
        ids = list(map(int, line.split()))
        text = tokenizer.decode(ids)
        if text not in pending:
            raise ValueError("Shared IDs decode to a duplicate or unknown prompt")
        name = pending.pop(text)
        native = tokenizer.encode(text, add_special_tokens=False)
        checks[name] = {
            "same_text": True,
            "same_ids": ids == native,
            "input_count": len(ids),
            "q4_canonical_tokens": len(native),
        }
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
            checks[name]["q4_chat_tokens"] = len(chat)
            checks[name]["template_text_equal"] = tokenizer.decode(chat) == text
        requests[name] = ids
    if not requests:
        raise ValueError("Expected at least one shared token sequence")
    return requests, checks


def output_limit(input_count: int, capacity: int, requested: int) -> int:
    """The final prediction never enters the model's KV cache."""
    if not 0 < input_count <= capacity or requested < 1:
        raise ValueError("Invalid prompt or generation limit for this context")
    return min(requested, capacity - input_count + 1)


def generate(model, ids, eos_ids, limit):
    import torch

    current = torch.tensor([ids], dtype=torch.long)
    tokens = []
    elapsed = []
    cache = None
    with torch.inference_mode():
        for _ in range(limit):
            start = time.monotonic()
            prediction = model(input_ids=current, cache=cache, use_cache=True, logits_to_keep=1)
            cache = prediction.cache
            scores = prediction.logits[0, -1]
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite reference logits")
            token = int(scores.argmax())
            elapsed.append(time.monotonic() - start)
            tokens.append(token)
            if token in eos_ids:
                break
            current = torch.tensor([[token]], dtype=torch.long)
    return tokens, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Verified local Qwen4 reference directory")
    parser.add_argument("workload", type=Path, help="JSON object mapping case names to prompts")
    parser.add_argument(
        "ids",
        type=Path,
        help="One shared token sequence per row, selecting a subset of the workload",
    )
    parser.add_argument("output", type=Path, help="Fresh evidence directory")
    parser.add_argument(
        "--greedy",
        action="store_true",
        required=True,
        help="Explicitly override the checkpoint's sampling policy",
    )
    parser.add_argument("--capacity", type=int, choices=PACKAGE_CAPACITIES, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.threads < 1:
        parser.error("Output count and thread count must be positive")

    root = args.reference
    checkpoint = root / "checkpoint"
    manifest = json.loads((root / "reference-fixtures/manifest.json").read_text())
    if (
        manifest["checkpoint_revision"] != CHECKPOINT_REVISION
        or not (checkpoint / ".verified").is_file()
    ):
        raise ValueError("Expected the verified Qwen4-9B-A3B checkpoint")
    eos = manifest["reference_generation"]["eos_token_ids"]
    if not eos or eos != manifest["published_generation"]["eos_token_id"]:
        raise ValueError("Reference must retain the published end-of-sequence IDs")

    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    assets = root / "reference-assets"
    sys.path.insert(0, str(assets))
    from canonical.tokenization_qwen4 import Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer.from_pretrained(assets / "canonical", local_files_only=True)
    requests, checks = load_requests(tokenizer, args.workload, args.ids)
    limits = {
        name: output_limit(len(ids), args.capacity, args.max_new_tokens)
        for name, ids in requests.items()
    }
    args.output.mkdir(parents=True)
    (args.output / "tokenizer.json").write_text(json.dumps(checks, indent=2) + "\n")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(2)
    model, loading = Qwen4MoeForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_kernels=False,
        output_loading_info=True,
    )
    model.eval()
    (args.output / "loading.json").write_text(json.dumps(loading, indent=2, default=list))
    if any(
        loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("Reference loading mismatch, see loading.json")

    with (args.output / "results.jsonl").open("x") as stream:
        for name, ids in requests.items():
            limit = limits[name]
            tokens, elapsed = generate(model, ids, eos, limit)
            reason = "capacity" if limit < args.max_new_tokens else "max_new_tokens"
            result = {
                "name": name,
                "input_ids": ids,
                "input_count": len(ids),
                "output_ids": tokens,
                "output_count": len(tokens),
                "stop_reason": "eos" if tokens[-1] in eos else reason,
                "decoded_text": tokenizer.decode(tokens),
                "seconds_per_step": elapsed,
                "policy": {
                    "do_sample": False,
                    "eos_token_ids": eos,
                    "max_new_tokens": limit,
                    "attention": "eager",
                    "precision": "BF16",
                    "capacity_budget": args.capacity,
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "transformers_revision": manifest["transformers_revision"],
                },
            }
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            print(name, len(tokens), result["stop_reason"], flush=True)


if __name__ == "__main__":
    main()
