"""Offline text references for new RK1828 adapters, with no repository code execution.

Use a local, verified safetensors checkpoint. The shape-only mode reads shard headers
extracted during acquisition. It never interprets missing weights as successful
inference or as permission to start a device.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig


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


def check_shapes(root, config):
    with torch.device("meta"):
        expected = model_class(config)(config).state_dict()
    shapes = {}
    for header in root.glob("*.safetensors.header.json"):
        data = json.loads(header.read_text())
        for name, tensor in data.items():
            key = name.replace("model.language_model.", "model.")
            if key in shapes:
                raise ValueError(f"Duplicate tensor {key}")
            shapes[key] = tensor["shape"]
    if config.tie_word_embeddings and "model.embed_tokens.weight" in shapes:
        shapes.setdefault("lm_head.weight", shapes["model.embed_tokens.weight"])
    checked = expected.keys() & shapes.keys()
    mismatch = [k for k in checked if list(expected[k].shape) != shapes[k]]
    missing = expected.keys() - checked
    if mismatch or missing:
        raise ValueError(f"Incompatible shapes {mismatch[:4]}, missing {sorted(missing)[:4]}")
    return dict(matched=len(checked), required=len(expected))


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


@torch.inference_mode()
def generate(model, prompt, eos, limit, suppressed=()):
    ids = torch.tensor([prompt])
    state = None
    output = []
    for _ in range(limit):
        result = model(input_ids=ids, use_cache=True, logits_to_keep=1, past_key_values=state)
        state = result.past_key_values
        logits = result.logits[0, -1]
        if state is None or not torch.isfinite(logits).all():
            raise ValueError("Missing state or nonfinite logits")
        if suppressed:
            logits[list(suppressed)] = -torch.inf
        token = int(logits.argmax())
        output.append(token)
        if token in eos:
            break
        ids = torch.tensor([[token]])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-shapes", action="store_true")
    action.add_argument("--greedy-ids", type=Path)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    root = args.checkpoint
    if min(args.max_new, args.threads) < 1:
        parser.error("Use positive lengths and thread counts")
    torch.set_num_threads(args.threads)
    config = AutoConfig.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    ).get_text_config()
    if args.check_shapes:
        print(json.dumps(check_shapes(root, config)))
        return
    prompts = [
        list(map(int, line.split()))
        for line in args.greedy_ids.read_text().splitlines()
        if line.strip()
    ]
    if not prompts or any(
        min(p) < 0
        or max(p) >= config.vocab_size
        or len(p) + args.max_new > config.max_position_embeddings
        for p in prompts
    ):
        parser.error("Missing or invalid prompt IDs")
    settings = root / "generation_config.json"
    suppressed = []
    if settings.is_file():
        policy = json.loads(settings.read_text())
        eos = policy["eos_token_id"]
        suppressed = policy.get("suppress_tokens") or []
    elif config.model_type == "qwen3_5_text":
        # Qwen3.5-9B omits generation_config.json. Include the chat turn
        # terminator as well as the decoder's end-of-text token.
        tokenizer = json.loads((root / "tokenizer_config.json").read_text())
        turn = tokenizer["eos_token"]
        (stop,) = [
            int(key)
            for key, value in tokenizer["added_tokens_decoder"].items()
            if value["content"] == turn
        ]
        eos = [stop, config.eos_token_id]
    else:
        parser.error("Missing checkpoint stop policy")
    if isinstance(eos, int):
        eos = [eos]
    model = load_model(root, config)
    for prompt in prompts:
        ids = generate(model, prompt, eos, args.max_new, suppressed)
        print(
            json.dumps(
                dict(
                    input_ids=prompt,
                    tokens=ids,
                    stop_ids=eos,
                    suppress_tokens=suppressed,
                    greedy=True,
                    stop_reason="eos" if ids[-1] in eos else "max_new_tokens",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
