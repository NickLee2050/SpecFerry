"""Prepare and compare OPT token IDs, final logits and last-layer KV for one RK1828 request."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tools.deploy.execute.np101.opt.request import resolve_selection
from tools.deploy.export.opt.config import TOLERANCES
from tools.reference.opt.model import load_model
from tools.validate.arrays import compare_arrays, save_tensor


@torch.inference_mode()
def prepare(checkpoint, request, maximum, output, capacity=256):
    from transformers import GenerationConfig

    if resolve_selection(checkpoint)["mode"] != "greedy":
        raise ValueError("this runner requires the checkpoint's greedy generation policy")
    tokens = list(map(int, request.read_text().split()))
    if not 0 < len(tokens) <= capacity or any(not 0 <= token < 50272 for token in tokens):
        raise ValueError("invalid fixed-capacity OPT prompt IDs")
    if not 1 <= maximum <= capacity:
        raise ValueError("max-new exceeds graph capacity")
    model, _ = load_model(checkpoint)
    model.generation_config = GenerationConfig.from_pretrained(checkpoint, local_files_only=True)
    ids = torch.tensor([tokens])
    generated = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=min(maximum, capacity + 1 - len(tokens)),
    )[0, len(tokens) :].tolist()
    trajectory = tokens + generated[:-1]
    result = model(input_ids=torch.tensor([trajectory]), use_cache=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / "requests.txt").write_text(" ".join(map(str, tokens)) + "\n")
    (output / "expected.json").write_text(
        json.dumps({"tokens": generated, "consumed": len(trajectory)}) + "\n"
    )
    save_tensor(output / "logits.bin", result.logits[0, -1])
    for part in ("key", "value"):
        save_tensor(
            output / f"{part}.bin", getattr(result.past_key_values.layers[-1], part + "s")[0]
        )


def compare(reference, actual, capacity=256):
    expected = json.loads((reference / "expected.json").read_text())
    report = json.loads((actual / "generation.json").read_text())
    consumed = expected["consumed"]
    checks = {name: {"passed": report[name] == expected[name]} for name in ("tokens", "consumed")}
    for name in ("logits", "key", "value"):
        golden = np.fromfile(reference / f"{name}.bin", dtype="<f2")
        observed = np.fromfile(actual / f"{name}.bin", dtype="<f2")
        if name != "logits":
            cache = observed.reshape(16, capacity, 64)
            checks[f"{name}_unused_slots"] = {"passed": bool(np.all(cache[:, consumed:] == 0))}
            observed = cache[:, :consumed].reshape(-1)
        checks[name] = compare_arrays(observed, golden, **TOLERANCES["device"])
    print(json.dumps(checks, indent=2))
    return all(entry["passed"] for entry in checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    source = sub.add_parser("prepare")
    source.add_argument("checkpoint", type=Path)
    source.add_argument("request", type=Path)
    source.add_argument("max_new", type=int)
    source.add_argument("output", type=Path)
    check = sub.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("actual", type=Path)
    for command in (source, check):
        command.add_argument("--capacity", type=int, choices=(64, 128, 256, 512), default=256)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.checkpoint, args.request, args.max_new, args.output, args.capacity)
        return 0
    return int(not compare(args.reference, args.actual, args.capacity))


if __name__ == "__main__":
    raise SystemExit(main())
