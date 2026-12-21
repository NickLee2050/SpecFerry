"""Validate and stage Gemma4 text graphs for four-card M1 generation."""

import argparse
import json
import tempfile
from pathlib import Path

from ..common.artifacts import digest, link, stage_graph
from ..common.placement import MIB, graph_cost, place


def moe_history_shape(layer, capacity):
    heads, width = (2, 512) if layer % 6 == 5 else (8, 256)
    return heads, capacity - 1, width


def place_fixed_kv(costs):
    """Screen A4B M1 against the observed core classes. Recheck live free bytes before load."""
    plan, usage = place(costs, core_mib=592, card_mib=5000)
    for card, row in enumerate(usage):
        for core, size in enumerate(row):
            # The two largest layers land on cores 0 and 1. Only these cores
            # may use the reduced margin previously tested with 12B.
            if core >= 2 and size >= 550 * MIB:
                raise ValueError(f"Card {card} core {core} exceeds the ordinary core budget")
    return plan, usage


def pack(
    directory,
    target,
    *,
    variant="e4b",
    capacity=128,
    precision="w4a16",
    base=None,
    fixed_kv_budget=False,
):
    layers, width, experts = {
        "e4b": (42, 2560, 0),
        "12b": (48, 3840, 0),
        "14b-a4b": (30, 2816, 64),
    }[variant]
    moe = experts > 0
    shared = variant == "e4b"
    unified = variant == "12b"
    if fixed_kv_budget and (
        not moe or (precision, capacity) not in (("w6a16", 2048), ("w8a16", 1024))
    ):
        raise ValueError("Fixed KV accounting requires Gemma4-14B-A4B W6 C2048 or W8 C1024")
    if precision != "w4a16" and not (capacity >= 512 and precision in ("w6a16", "w8a16")):
        raise ValueError("Higher precision requires C512 or larger")
    if capacity not in (128, 512, 1024, 2048):
        raise ValueError("Unsupported Gemma capacity")
    packed = shared and capacity >= 512
    costs = [{} for _ in range(4)]
    if base is not None:
        # Only the head, PLE and embeddings survive a context upgrade. All
        # attention layers, readers included, need the new cache geometry.
        previous = (base / "placement.tsv").read_text().splitlines()[0]
        allowed = set()
        for length in (128, 512, 1024):
            if length < capacity and (length >= 512 or precision == "w4a16"):
                suffix = " packed-m1" if shared and length >= 512 else ""
                allowed.add(f"specferry-gemma4-{variant}-c{length}-{precision}-v1{suffix}")
        if previous not in allowed:
            raise ValueError("Expected a smaller Gemma M1 package at matching precision")
        prior = json.loads((base / "plan.json").read_text())["bytes_by_graph"]
        if len(prior) != 4:
            raise ValueError("Expected four Gemma card budgets")

    def stage(card, name, *, fixed_kv_shape=None):
        if base is not None and (name == "ple" or name.startswith("head")):
            cost = prior[card][name]
            if stage_graph(base / name, target / name) > cost:
                raise ValueError(f"Weight exceeds base graph budget for {name}")
            costs[card][name] = cost
            return
        costs[card][name] = graph_cost(directory / name, fixed_kv_shape=fixed_kv_shape)
        stage_graph(directory / name, target / name)

    def metadata(path):
        info = json.loads((directory / path).read_text())
        if (info["model"], info["precision"], info["cores"], info["fixture"]) != (
            "gemma4_unified_text" if unified else "gemma4_text",
            precision,
            1,
            False,
        ):
            raise ValueError(f"Unexpected Gemma graph in {path}")
        return info

    for i in range(layers):
        name = f"layer-{i:02}"
        meta = metadata(name + "/layer.json")
        local = i % 6 != 5
        owner = min(i, 22 if local else 23) if shared else i
        heads = (2 if shared else 8) if local else (1 if unified else 2)
        shape = [1, heads, capacity - int(owner == i), 256 if local else 512]
        if moe and meta.get("num_experts") != experts:
            raise ValueError(f"Wrong expert count in layer {i}")
        if packed and (meta.get("rows") != 1 or meta.get("packed") is not True):
            raise ValueError(f"Expected packed E4B M1 at layer {i}")
        if (
            meta["layer"],
            meta["capacity"],
            meta["cache_owner"],
            meta["cache_shape"],
            meta.get("moe", False),
            meta["kind"],
        ) != (i, capacity, owner, shape, moe, "sliding_attention" if local else "full_attention"):
            raise ValueError(f"Invalid Gemma layer {i}")
        history = moe_history_shape(i, capacity) if fixed_kv_budget else None
        stage(i * 4 // layers, name + "/attention", fixed_kv_shape=history)

    for i in range(4):
        name = f"head{i}"
        card = 1 + 2 * (i // 2) if moe and precision != "w4a16" else i
        if base is not None:
            stage(card, name)
            continue
        head = metadata(name + "/part.json")
        if (unified or experts == 64) and (head.get("hidden_size"), head.get("num_experts")) != (
            width,
            experts or None,
        ):
            raise ValueError(f"Wrong Gemma variant in head {i}")
        if (head["start"], head["stop"]) != (65536 * i, 65536 * (i + 1)):
            raise ValueError(f"Invalid vocabulary slice {i}")
        # The 8/7/8/7 layer split leaves the last core free on cards 1 and 3.
        # Each of those cores fits two heads, avoiding a head plus a large decoder.
        stage(card, name)
    tables = {
        "embed_tokens.bf16": 262144 * width * 2,
        "full_attention.f16": capacity * 512 * 4,
        "sliding_attention.f16": capacity * 256 * 4,
    }
    if shared:
        if base is None:
            ple = metadata("ple/part.json")
            if ple["part"] != "ple" or ple.get("rows", 1) != 1:
                raise ValueError("Missing per-layer input projection")
        stage(0, "ple")
        tables["embed_tokens_per_layer.bf16"] = 262144 * 42 * 256 * 2
    (target / "tables").mkdir()
    for name, size in tables.items():
        source = base if base is not None and name.endswith(".bf16") else directory
        link(source / "tables" / name, target / "tables" / name, size)

    # Extended placements require live node and card checks before loading.
    if fixed_kv_budget:
        plan, usage = place_fixed_kv(costs)
    elif precision == "w8a16" or (moe and precision == "w4a16" and capacity == 2048):
        plan, usage = place(costs, core_mib=550, card_mib=4800)
    elif moe and precision == "w6a16" and capacity == 1024:
        # Keep the W6 per-core limit and the full 768 MiB card reserve.
        plan, usage = place(costs, core_mib=512, card_mib=4800)
    else:
        plan, usage = place(costs)
    report = dict(bytes_by_graph=costs, bytes_by_core=usage)
    if fixed_kv_budget:
        report["fixed_kv_budget"] = True
    (target / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    suffix = " packed-m1" if packed else ""
    lines = [f"specferry-gemma4-{variant}-c{capacity}-{precision}-v1{suffix}"]
    lines.extend(f"{name}\t{card}\t{core}" for name, (card, core) in sorted(plan.items()))
    (target / "placement.tsv").write_text("\n".join(lines) + "\n")
    paths = sorted(p for p in target.rglob("*") if p.is_file())
    (target / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(target)}\n" for p in paths)
    )
    print("Peak core MiB", [round(max(row) / 2**20, 1) for row in usage])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("e4b", "12b", "14b-a4b"), default="e4b")
    parser.add_argument("--precision", choices=("w4a16", "w6a16", "w8a16"), default="w4a16")
    parser.add_argument("--capacity", type=int, choices=(128, 512, 1024, 2048), default=128)
    parser.add_argument(
        "--fixed-kv-budget",
        action="store_true",
        help="Count one fixed K/V binding for A4B M1. Requires separate live admission.",
    )
    parser.add_argument(
        "--base", type=Path, help="Verified smaller M1 package at matching precision"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)
        pack(
            args.converted,
            root,
            variant=args.variant,
            capacity=args.capacity,
            precision=args.precision,
            base=args.base,
            fixed_kv_budget=args.fixed_kv_budget,
        )
        root.rename(args.output)


if __name__ == "__main__":
    main()
