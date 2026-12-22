"""Stage the Qwen3.5-9B dense decoder on four RK1828 cards."""

import argparse
import json
import tempfile
from pathlib import Path

from ..common.artifacts import digest, link, stage_graph
from ..common.placement import MIB, assess, graph_cost, place

MODEL = "qwen3_5_text"
LAYERS = 32
WIDTH = 4096


def read_base(base, precision, capacity):
    """Keep the same-precision mapping fixed when widening only the eight attention layers."""
    checksums = {}
    for line in (base / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        checksums[name] = checksum
    for name in ("placement.tsv", "plan.json"):
        if checksums.get(name) != digest(base / name):
            raise ValueError(f"Base deployment metadata changed for {name}")
    header, *lines = (base / "placement.tsv").read_text().splitlines()
    allowed = {
        f"specferry-qwen35-9b-c{previous}-{precision}-v1"
        for previous in (128, 512, 1024)
        if previous < capacity and (previous != 128 or precision == "w4a16")
    }
    if header not in allowed or len(lines) != 60:
        raise ValueError("Expected a smaller Qwen3.5-9B deployment at matching precision")
    plan = {}
    for line in lines:
        name, card, core = line.split("\t")
        if name in plan:
            raise ValueError(f"Duplicate graph in base package: {name}")
        plan[name] = (int(card), int(core))
    report = json.loads((base / "plan.json").read_text())
    costs = report["bytes_by_graph"]
    if len(costs) != 4 or assess(costs, plan) != report["bytes_by_core"]:
        raise ValueError("Inconsistent Qwen3.5-9B base budget")
    return plan, costs, checksums


def validate_layer(meta, index, capacity, precision="w4a16"):
    if (
        meta["layer"],
        meta["capacity"],
        meta["precision"],
        meta["cores"],
        meta["model"],
        meta["fixture"],
    ) != (index, capacity, precision, 1, MODEL, False):
        raise ValueError(f"Incompatible Qwen3.5-9B layer {index}")
    if index % 4 == 3:
        if (meta["cache_owner"], meta["cache_shape"]) != (index, [1, 4, capacity - 1, 256]):
            raise ValueError(f"Unexpected KV layout in layer {index}")


def pack(directory, target, *, capacity=128, base=None, precision="w4a16"):
    if capacity not in (128, 512, 1024, 2048):
        raise ValueError("Expected Qwen3.5-9B capacity 128, 512, 1024 or 2048")
    if base is not None and capacity < 512:
        raise ValueError("A base deployment can only be reused for C512 or larger")
    if precision != "w4a16" and (precision not in ("w6a16", "w8a16") or capacity < 512):
        raise ValueError("W6/W8 require C512 or larger")
    costs = [{} for _ in range(4)]
    if base is not None:
        plan, base_costs, checksums = read_base(base, precision, capacity)

    def stage(card, name):
        reuse = base is not None and not name.endswith("/attention")
        source = base if reuse else directory
        size = base_costs[card][name] if reuse else graph_cost(directory / name)
        if stage_graph(source / name, target / name) > size:
            raise ValueError(f"Weight exceeds planned memory for {name}")
        costs[card][name] = size

    static = base if base is not None else directory
    for i in range(LAYERS):
        card = i * 4 // LAYERS
        name = f"layer-{i:02}"
        if base is None or i % 4 == 3:
            meta = json.loads((directory / name / "layer.json").read_text())
            validate_layer(meta, i, capacity, precision)
        if i % 4 == 3:
            stage(card, name + "/attention")
        else:
            for part in ("projection", "output"):
                stage(card, name + "/" + part)
            link(static / name / "delta.f32", target / name / "delta.f32", 131840)

    for i in range(4):
        name = f"head{i}"
        if base is None:
            meta = json.loads((directory / name / "part.json").read_text())
            if (meta["start"], meta["stop"], meta["precision"], meta["cores"], meta["model"]) != (
                62080 * i,
                62080 * (i + 1),
                precision,
                1,
                MODEL,
            ):
                raise ValueError(f"Invalid vocabulary slice {i}")
        stage(i, name)
    (target / "tables").mkdir()
    for source, name, size in (
        (static, "embed_tokens.bf16", 248320 * WIDTH * 2),
        (directory, "full_attention.f16", capacity * 64 * 4),
    ):
        link(source / "tables" / name, target / "tables" / name, size)

    if base is None:
        plan, usage = place(costs)
    else:
        usage = assess(costs, plan)
    (target / "plan.json").write_text(
        json.dumps(dict(bytes_by_graph=costs, bytes_by_core=usage), indent=2) + "\n"
    )
    lines = [f"specferry-qwen35-9b-c{capacity}-{precision}-v1"]
    lines.extend(f"{name}\t{card}\t{core}" for name, (card, core) in sorted(plan.items()))
    (target / "placement.tsv").write_text("\n".join(lines) + "\n")
    manifest = []
    for path in sorted(p for p in target.rglob("*") if p.is_file()):
        name = str(path.relative_to(target))
        # Retain original checksums only for unchanged hardlinks. The complete
        # manifest is checked on deployment, including the reused files.
        unchanged = base is not None and path.samefile(base / name)
        checksum = checksums[name] if unchanged else digest(path)
        manifest.append(f"{checksum}  {name}\n")
    (target / "SHA256SUMS").write_text("".join(manifest))
    print("Peak core MiB", [round(max(row) / MIB, 1) for row in usage])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, choices=(128, 512, 1024, 2048), default=128)
    parser.add_argument("--precision", choices=("w4a16", "w6a16", "w8a16"), default="w4a16")
    parser.add_argument(
        "--base",
        type=Path,
        help="Reuse a smaller verified package with eight replacement attention layers and RoPE",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)
        pack(args.converted, root, capacity=args.capacity, base=args.base, precision=args.precision)
        root.rename(args.output)


if __name__ == "__main__":
    main()
