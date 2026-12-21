"""Combine selected Gemma4-12B Prefill layers with a verified C512 M1 package."""

import argparse
import json
import tempfile
from pathlib import Path

from ..common.artifacts import digest, link, stage_graph
from ..common.placement import graph_cost, place

BASE = "specferry-gemma4-12b-c512-w4a16-v1"
LAYERS = 48


def validate_layer(info, index, rows, packed):
    local = index % 6 != 5
    heads, width = (8, 256) if local else (1, 512)
    slots = 512 - rows
    expected = dict(
        model="gemma4_unified_text",
        layer=index,
        kind="sliding_attention" if local else "full_attention",
        cache_owner=index,
        cache_shape=[1, heads, slots, width],
        cores=1,
        fixture=False,
        precision="w4a16",
        packed=packed,
        capacity=512,
        rows=rows,
    )
    if packed:
        inputs = dict(
            bundle=[1, rows, 3840 + 2 * width + 512], history=[1, 2 * heads, slots, width]
        )
    else:
        inputs = dict(
            hidden=[1, rows, 3840],
            cos=[1, rows, width],
            sin=[1, rows, width],
            key=expected["cache_shape"],
            value=expected["cache_shape"],
            mask=[1, 1, rows, 512],
        )
    expected.update(
        inputs=inputs, outputs=["result"] if packed else ["result", "new_key", "new_value"]
    )
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"Gemma4-12B layer {index} has incompatible {key}")


def split_head_cost(path, index):
    info = json.loads((path / "part.json").read_text())
    expected = dict(
        model="gemma4_unified_text",
        part=f"head{index}",
        hidden_size=3840,
        precision="w4a16",
        cores=1,
        fixture=False,
        start=index * 32768,
        stop=(index + 1) * 32768,
    )
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected vocabulary slice {index}")
    return graph_cost(path)


def pair_cost(path, index, precision, capacity=512):
    """Count one constant allocation, the larger workspace and per-port maxima."""
    info = json.loads((path / "pair.json").read_text())
    if info != dict(
        model="gemma4_unified_text", layer=index, precision=precision, capacity=capacity
    ):
        raise ValueError(f"Wrong dual-shape layer at {path}")
    report = (path / "tmp/model_report.html").read_text()
    model = json.JSONDecoder().raw_decode(report.split("const modelData = ", 1)[1])[0]
    (sub,) = model["sub_models"]
    graphs = sub["compute_graphs"]
    configs = model["header"]["io_configs"]
    if len(configs) != 2 or len(graphs) != 2:
        raise ValueError("Expected exactly two shape configurations")
    weight = (path / "model.weight").stat().st_size
    peak = 0
    for graph in graphs:
        (core,) = graph["memory_allocations"]
        if core["core_index"] != 0 or core["weights_size"] != weight:
            raise ValueError("Shape pair does not have a common weight budget")
        peak = max(peak, core["total_size"])
    buffers = {}
    heads, width = (8, 256) if index % 6 != 5 else (1, 512)
    for shape_id, (config, rows) in enumerate(zip(configs, (128, 1), strict=True)):
        expected = {
            "bundle": [1, rows, 3840 + width * 2 + capacity],
            "history": [1, 1, capacity - rows, width, 16],
            "result": [1, rows, 3840 + heads * width * 2],
        }
        ports = config["inputs"] + config["outputs"]
        if (
            config["shape_id"] != shape_id
            or len(config["inputs"]) != 2
            or [p["name"] for p in ports] != list(expected)
        ):
            raise ValueError("Unexpected shape order or ports")
        for port in ports:
            name = port["name"]
            if port["shape"] != expected[name] or port["type"] != "float16":
                raise ValueError(f"Invalid shape pair port {name}")
            size = (port["plan_size"] + 4095) // 4096 * 4096
            buffers[name] = max(buffers.get(name, 0), size)
    return peak + 2 * sum(buffers.values()) + 262144


def pack(
    base,
    directory,
    target,
    layers,
    rows,
    packed,
    prefill_only,
    *,
    resident=False,
    heads=None,
    pair_precision=None,
    capacity=512,
    rotary=None,
):
    if capacity not in (512, 1024, 2048) or (
        capacity > 512 and (not pair_precision or rotary is None)
    ):
        raise ValueError("Long contexts require shape pairs and matching rotary tables")
    identity = BASE
    if pair_precision is not None:
        if (
            pair_precision not in ("w4a16", "w6a16", "w8a16")
            or heads is not None
            or prefill_only
            or not resident
        ):
            raise ValueError("Shape pairs require resident M1 generation with four heads")
        identity = BASE.replace("w4a16", pair_precision)
    allowed = {identity}
    if pair_precision is not None and capacity > 512:
        # A verified pair already contains all four head slices and embeddings.
        allowed.add(f"{identity} generate 128 packed pair4")
    if (base / "placement.tsv").read_text().splitlines()[0] not in allowed:
        raise ValueError("Expected a verified Gemma4-12B C512 M1 package at matching precision")
    if (
        rows not in (64, 128)
        or not layers
        or len(set(layers)) != len(layers)
        or not set(layers) <= set(range(LAYERS))
    ):
        raise ValueError("Expected distinct Gemma4-12B layers and M64 or M128")
    existing = json.loads((base / "plan.json").read_text())["bytes_by_graph"]
    costs = [{} for _ in range(4)]
    sources = {}

    def add(card, name, source, size):
        if not 0 < (source / "model.weight").stat().st_size <= size:
            raise ValueError(f"Missing or invalid cost for {name}")
        costs[card][name] = size
        sources[name] = source

    if resident:
        expected = 11 if heads is None and pair_precision is None else 12
        if (
            prefill_only
            or not packed
            or rows != 128
            or any(sum(i // 12 == card for i in layers) != expected for card in range(4))
        ):
            raise ValueError(
                "Resident M128 requires 11 wide layers per card or 12 with split heads or pairs"
            )
    elif heads is not None:
        raise ValueError("Split heads require the resident schedule")

    if heads is None:
        for card in range(4):
            head = f"head{card}"
            add(card, head, base / head, existing[card][head])
    else:
        for index in range(8):
            head = f"head{index}"
            add(index // 2, head, heads / head, split_head_cost(heads / head, index))
    for i in range(LAYERS):
        card = i // 12
        layer = f"layer-{i:02}"
        name = layer + "/attention"
        if pair_precision is not None:
            source = directory / layer
            add(card, name, source, pair_cost(source, i, pair_precision, capacity))
            continue
        # A TTFT-only deployment needs just one graph per layer. Generation
        # keeps all M1 layers for Decode, even those with a wide Prefill graph.
        if not prefill_only or i not in layers:
            add(card, name, base / name, existing[card][name])
        if i in layers:
            info = json.loads((directory / layer / "layer.json").read_text())
            validate_layer(info, i, rows, packed)
            source = directory / name
            add(card, "wide/" + name, source, graph_cost(source))

    # An opt-in bound for supervised, preflighted 12B deployments only.
    limits = dict(core_mib=550, card_mib=4850) if resident else {}
    placement, usage = place(costs, **limits)
    mode = "prefill" if prefill_only else "generate"
    kind = "packed" if packed else "separate"
    profile = ""
    if resident:
        profile = " resident8" if heads is not None else " resident4"
    if pair_precision is not None:
        profile = " pair4"
    identity = identity.replace("-c512-", f"-c{capacity}-")
    lines = [f"{identity} {mode} {rows} {kind}{profile}"]
    for name, (card, core) in sorted(placement.items()):
        weight = stage_graph(sources[name], target / name)
        lines.append(f"{name}\t{card}\t{core}\t{costs[card][name]}\t{weight}")
    (target / "placement.tsv").write_text("\n".join(lines) + "\n")
    (target / "tables").mkdir()
    for name, size in [
        ("embed_tokens.bf16", 262144 * 3840 * 2),
        ("full_attention.f16", capacity * 512 * 4),
        ("sliding_attention.f16", capacity * 256 * 4),
    ]:
        directory = base / "tables" if name == "embed_tokens.bf16" or rotary is None else rotary
        link(directory / name, target / "tables" / name, size)
    (target / "plan.json").write_text(
        json.dumps(dict(bytes_by_graph=costs, bytes_by_core=usage), indent=2) + "\n"
    )
    files = sorted(p for p in target.rglob("*") if p.is_file())
    (target / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(target)}\n" for p in files)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, choices=(64, 128), required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(LAYERS)))
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--pair-precision", choices=("w4a16", "w6a16", "w8a16"))
    parser.add_argument("--resident", action="store_true", help="Require verified node headroom")
    parser.add_argument("--split-heads", type=Path, help="Eight ordered vocabulary slices")
    parser.add_argument(
        "--prefill-only",
        action="store_true",
        help="Omit M1 duplicates and allow only one prediction",
    )
    parser.add_argument("--capacity", type=int, choices=(512, 1024, 2048), default=512)
    parser.add_argument("--rotary", type=Path, help="Matching absolute rotary tables")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        target = Path(temporary)
        pack(
            args.base,
            args.directory,
            target,
            args.layers,
            args.rows,
            args.packed,
            args.prefill_only,
            resident=args.resident,
            heads=args.split_heads,
            pair_precision=args.pair_precision,
            capacity=args.capacity,
            rotary=args.rotary,
        )
        target.rename(args.output)


if __name__ == "__main__":
    main()
