"""Independent one-step Transformers inference with either KV-cache API."""

import time


def generate(model, request, *, maximum=None, tokenizer=None):
    import torch

    policy = request.get("policy")
    cache_key = "cache" if policy else "past_key_values"
    stop = policy["eos_token_ids"] if policy else request["stop_ids"]
    suppressed = request.get("suppress_tokens")
    current = torch.tensor([request["input_ids"]], dtype=torch.long)
    tokens, elapsed = [], []
    cache = None
    with torch.inference_mode():
        for _ in range(policy["max_new_tokens"] if policy else maximum):
            start = time.monotonic()
            result = model(
                input_ids=current, use_cache=True, logits_to_keep=1, **{cache_key: cache}
            )
            cache = getattr(result, cache_key)
            scores = result.logits[0, -1]
            if cache is None or not torch.isfinite(scores).all():
                raise ValueError("Missing state or nonfinite logits")
            if suppressed:
                scores[suppressed] = -torch.inf
            token = int(scores.argmax())
            elapsed.append(time.monotonic() - start)
            tokens.append(token)
            if token in stop:
                break
            current = torch.tensor([[token]], dtype=torch.long)
    return dict(
        tokens=tokens,
        elapsed=elapsed,
        text=tokenizer.decode(tokens) if tokenizer is not None else None,
    )


# The worker is serial. Keep model weights only for the current set of prompts.
_loaded = None


def sample(args, load):
    global _loaded
    if args.first:
        _loaded = None
        _loaded = load()
    if _loaded is None:
        raise ValueError("Reference batch lost its model")
    model, tokenizer = _loaded
    try:
        maximum = getattr(args, "maximum", None)
        return generate(model, args.prompt, maximum=maximum, tokenizer=tokenizer)
    finally:
        if args.last:
            _loaded = None
