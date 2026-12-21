"""Stage an additional Gemma4-E4B decoder bank without duplicating the M1 tables or head."""

import argparse
import json
import tempfile
from pathlib import Path

from ..common.artifacts import GRAPH_FILES, digest, link, stage_graph
from ..common.placement import assess, graph_cost


def paired_plan(narrow: Path, wide: Path, *, base=None, base_costs=None, readers=None):
    """Budget the 90 fixed graph bindings of the E4B generation runner."""
    if (base is None) != (base_costs is None):
        raise ValueError("A separate E4B base requires its own graph costs")
    profile = (wide / "bank.txt").read_text().split()[0]
    if profile not in {
        f"gemma4-e4b-c{cap}-w{bits}a16-v1" for bits in (4, 6, 8) for cap in (512, 1024, 2048)
    }:
        raise ValueError("Expected a Gemma4-E4B wide bank at C512 or above")
    integrated = base is None and not (narrow / "bank.txt").exists()
    banks = [(wide, "128 producers" if readers is None else "128 packed")]
    if not integrated:
        banks.append((narrow, "1 packed"))
    if readers is not None:
        banks.append((readers, "128 separate"))
    for root, layout in banks:
        if (root / "bank.txt").read_text().strip() != f"{profile} {layout}":
            raise ValueError(f"Expected {profile} {layout} in {root}")

    if integrated:
        plan = json.loads((narrow / "plan.json").read_text())
        single = {key: cost for card in plan["bytes_by_graph"] for key, cost in card.items()}
    else:
        single = json.loads((narrow / "costs.json").read_text())
    multi = json.loads((wide / "costs.json").read_text())
    if base is None:
        base, base_costs = narrow, single
    header = f"specferry-{profile}" + (" packed-m1" if integrated else "")
    if (base / "placement.tsv").read_text().splitlines()[0] != header:
        raise ValueError(f"Expected a Gemma4-E4B {profile.split('-')[2].upper()} base")
    costs = [{} for _ in range(4)]
    placements = {}
    weight_bytes = 0

    def add(root, budget, name, card, core, prefix=""):
        nonlocal weight_bytes
        key = prefix + name
        size = budget.get(name)
        weight = (root / name / "model.weight").stat().st_size
        if type(size) is not int or not 0 < weight <= min(size, 1 << 30):
            raise ValueError(f"Invalid graph cost or weight size for {key}")
        weight_bytes += weight
        costs[card][key] = size
        placements[key] = (card, core)

    # Mirror the Rust Gemma4 layer_core rule. W8 M1 leaves too little room on core 0 for layers 21 and 32.
    w8_c1024 = profile == "gemma4-e4b-c1024-w8a16-v1"
    overrides = {}
    if profile.startswith("gemma4-e4b-c1024-"):
        target = 4 if w8_c1024 else 0
        overrides = {21: target, 32: target, 33: 3}
    for i in range(42):
        name = f"layer-{i:02}/attention"
        card = i * 4 // 42
        if readers is not None and i >= 24 and not (readers / name).samefile(wide / name):
            raise ValueError(f"Reader does not match the budgeted wide graph for {name}")
        add(narrow, single, name, card, i % 4)
        wide_core = overrides.get(i, i % 4 + 4)
        add(wide, multi, name, card, wide_core, "wide/")
    add(base, base_costs, "ple", 0, 2)
    add(wide, multi, "ple", 0, 6, "wide/")
    for card, core in enumerate((3, 1, 0, 2)):
        add(base, base_costs, f"head{card}", card, core)
    # Preserve the supervised W8 C1024 limits only for the integrated M1 + producer bank.
    limits = {}
    if w8_c1024 and integrated and readers is None:
        limits = dict(core_mib=550, card_mib=4800)
    return dict(
        bytes_by_graph=costs,
        bytes_by_core=assess(costs, placements, **limits),
        placements=placements,
        weight_bytes=weight_bytes,
    )


def e4b_packed(index: int, capacity: int, rows: int, packed: bool, packed_producers: bool):
    """Use the same port convention when exporting each layer and assembling the bank."""
    if packed and packed_producers:
        raise ValueError("Choose only one Gemma4-E4B packing policy")
    if capacity in (512, 1024, 2048):
        if not ((rows == 1 and packed) or (rows == 128 and packed_producers)):
            raise ValueError(
                "E4B at C512 and above requires --packed for M1 or --packed-producers for M128"
            )
    elif capacity != 128 or rows not in (1, 16, 48, 64) or (rows == 1 and packed_producers):
        raise ValueError("Invalid E4B capacity, row count or packing policy")
    return packed or (packed_producers and index < 24)


def reuse_base(source: Path, rotary: Path, target: Path, costs: dict, capacity: int):
    """Attach capacity-independent E4B graphs and tables from a verified C128 package."""
    header = (source / "placement.tsv").read_text().splitlines()[0]
    if header != "specferry-gemma4-e4b-c128-w4a16-v1":
        raise ValueError("Expected a verified Gemma4-E4B C128 base")
    plans = json.loads((source / "plan.json").read_text())["bytes_by_graph"]
    for name in ("ple", "head0", "head1", "head2", "head3"):
        (cost,) = (card[name] for card in plans if name in card)
        if stage_graph(source / name, target / name) > cost:
            raise ValueError(f"Invalid base graph budget for {name}")
        costs[name] = cost
    tables = target / "tables"
    tables.mkdir()
    for key, width in (("embed_tokens", 2560), ("embed_tokens_per_layer", 42 * 256)):
        name = f"{key}.bf16"
        link(source / "tables" / name, tables / name, 262144 * width * 2)
    for name, width in (("full_attention.f16", 512), ("sliding_attention.f16", 256)):
        link(rotary / name, tables / name, capacity * width * 4)
    (target / "placement.tsv").write_text(f"specferry-gemma4-e4b-c{capacity}-w4a16-v1\n")


def reuse_wide_ple(source: Path, target: Path, precision: str) -> int:
    """Reuse the row-dependent per-layer embedding projection from a C512 M128 bank."""
    manifest = {}
    for line in (source / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        manifest[name] = checksum
    for name in ("bank.txt", "costs.json", *(f"ple/{f}" for f in GRAPH_FILES)):
        if manifest.get(name) != digest(source / name):
            raise ValueError(f"Unverified projection bank entry {name}")
    expected = f"gemma4-e4b-c512-{precision}-v1 128 producers"
    if (source / "bank.txt").read_text().strip() != expected:
        raise ValueError(f"Expected {expected} for projection reuse")
    cost = json.loads((source / "costs.json").read_text())["ple"]
    weight = (source / "ple/model.weight").stat().st_size
    if type(cost) is not int or cost < weight:
        raise ValueError("Invalid projection bank budget")
    stage_graph(source / "ple", target / "ple")
    return cost


def stage_bank(
    directory: Path,
    target: Path,
    rows: int,
    packed: bool,
    *,
    capacity=128,
    packed_producers=False,
    base=None,
    rotary=None,
    paired_m1=None,
    precision="w4a16",
    ple_bank=None,
):
    costs = {}
    if ple_bank is not None and (capacity != 1024 or rows != 128 or not packed_producers):
        raise ValueError("Projection reuse requires an E4B C1024 M128 producer bank")
    if precision != "w4a16" and (
        precision not in ("w6a16", "w8a16")
        or (capacity not in (512, 1024, 2048) or rows != 128 or not packed_producers)
    ):
        raise ValueError("Use high precision only for the E4B C512 or larger M128 producer bank")
    if paired_m1 is not None and (
        capacity not in (512, 1024, 2048) or rows != 128 or not packed_producers
    ):
        raise ValueError("Use --paired-m1 only for E4B C512 or larger M128 with --packed-producers")
    if base is not None or rotary is not None:
        if (
            base is None
            or rotary is None
            or capacity not in (512, 1024, 2048)
            or rows != 1
            or not packed
        ):
            raise ValueError(
                "Use --base and --rotary together for packed E4B C512 or larger M1 only"
            )
        reuse_base(base, rotary, target, costs, capacity)

    def stage(source, name):
        costs[name] = graph_cost(source)
        stage_graph(source, target / name)

    def metadata(path):
        data = json.loads(path.read_text())
        if (
            data["model"] != "gemma4_text"
            or data["fixture"]
            or data["precision"] != precision
            or data["cores"] != 1
            or data["rows"] != rows
        ):
            raise ValueError(f"Unexpected bank graph {path}")
        return data

    for i in range(42):
        name = f"layer-{i:02}"
        info = metadata(directory / name / "layer.json")
        local = i % 6 != 5
        owner = min(i, 22 if local else 23)
        slots = capacity - rows if i == owner else capacity
        if (
            info["layer"] != i
            or info["packed"] != e4b_packed(i, capacity, rows, packed, packed_producers)
            or info["capacity"] != capacity
            or info["cache_owner"] != owner
            or info["cache_shape"] != [1, 2, slots, 256 if local else 512]
        ):
            raise ValueError(f"Invalid history metadata for {name}")
        stage(directory / name / "attention", name + "/attention")

    if ple_bank is not None:
        costs["ple"] = reuse_wide_ple(ple_bank, target, precision)
    elif rows > 1:
        projection = directory / "ple"
        if not projection.exists():
            projection = directory.parent / f"ple{rows}"
        if metadata(projection / "part.json")["part"] != "ple":
            raise ValueError("Missing wide per-layer projection")
        stage(projection, "ple")

    (target / "costs.json").write_text(json.dumps(costs, indent=2) + "\n")
    kind = "producers" if packed_producers else "packed" if packed else "separate"
    (target / "bank.txt").write_text(f"gemma4-e4b-c{capacity}-{precision}-v1 {rows} {kind}\n")
    if paired_m1 is not None:
        plan = paired_plan(paired_m1, target)
        (target / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    files = sorted(p for p in target.rglob("*") if p.is_file())
    (target / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(target)}\n" for p in files)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", required=True, type=int, choices=(1, 16, 48, 64, 128))
    parser.add_argument("--capacity", type=int, choices=(128, 512, 1024, 2048), default=128)
    parser.add_argument("--precision", choices=("w4a16", "w6a16", "w8a16"), default="w4a16")
    ports = parser.add_mutually_exclusive_group()
    ports.add_argument("--packed", action="store_true")
    ports.add_argument("--packed-producers", action="store_true", help="Keep E4B readers separate")
    parser.add_argument(
        "--base", type=Path, help="Reuse C128 heads, PLE and embeddings in a larger M1 bank"
    )
    parser.add_argument("--rotary", type=Path, help="Matching rotary table directory for --base")
    parser.add_argument(
        "--paired-m1", type=Path, help="Budget M128 with a packed M1 bank including its base"
    )
    parser.add_argument(
        "--ple-bank", type=Path, help="Reuse a verified C512 M128 projection at C1024"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        target = Path(temporary)
        stage_bank(
            args.directory,
            target,
            args.rows,
            args.packed,
            capacity=args.capacity,
            packed_producers=args.packed_producers,
            base=args.base,
            rotary=args.rotary,
            paired_m1=args.paired_m1,
            precision=args.precision,
            ple_bank=args.ple_bank,
        )
        target.rename(args.output)


if __name__ == "__main__":
    main()
