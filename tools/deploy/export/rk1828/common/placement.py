"""Account for per-graph workspace, IO copies and card reserves before deployment."""

import json

MIB = 1 << 20


def _fixed_kv_bytes(io, shape):
    """Count K and V once for the verified, statically bound M1 input layout."""
    heads, slots, width = shape
    row = width * 16
    elements = slots * row
    ports = io["inputs"]
    if [port["name"] for port in ports] != ["hidden", "cos", "sin", "key", "value", "mask"]:
        raise ValueError("Expected separate static key and value inputs")
    for port in ports[3:5]:
        if (
            port["orig_shape"] != [1, heads, slots, width]
            or port["shape"] != [1, 1, slots, width, 16]
            or port["stride"] != [elements, elements, row, 16, 1]
            or port["layout"] != "NC1HWC2"
            or port["type"] != "float16"
            or port["plan_core_id"] != 0
            or port["plan_size"] != 2 * elements
        ):
            raise ValueError("Unexpected static KV input allocation")
    return 2 * ((2 * elements + 4095) // 4096 * 4096)


def graph_cost(source, *, fixed_kv_shape=None):
    report = (source / "tmp/model_report.html").read_text()
    model = json.JSONDecoder().raw_decode(report.split("const modelData = ", 1)[1])[0]
    (sub,) = model["sub_models"]
    (graph,) = sub["compute_graphs"]
    (core,) = graph["memory_allocations"]
    (io,) = model["header"]["io_configs"]
    buffers = sum((p["plan_size"] + 4095) // 4096 * 4096 for p in io["inputs"] + io["outputs"])
    if core["core_index"] != 0 or core["weights_size"] != (source / "model.weight").stat().st_size:
        raise ValueError(f"Unexpected weight plan in {source}")
    # Graph::bind creates one device allocation per port. Keep the second
    # allowance for every port except explicitly checked, fixed KV inputs.
    extra = buffers
    if fixed_kv_shape is not None:
        extra -= _fixed_kv_bytes(io, fixed_kv_shape)
    return core["total_size"] + buffers + extra + 262144


def assess(costs, placements, *, core_mib=512, card_mib=4083):
    """Check both fresh placements and the original bindings of an upgraded package."""
    budgets = []
    for card, items in enumerate(costs):
        usage = [0] * 8
        for name, size in items.items():
            owner, core = placements[name]
            if owner != card or not 0 <= core < 8 or size <= 0:
                raise ValueError(f"Invalid placement for {name} on card {card}")
            usage[core] += size
        if max(usage) >= core_mib * MIB or sum(usage) + 768 * MIB >= card_mib * MIB:
            raise ValueError(f"Card {card} plan exceeds budget: {[round(x / MIB) for x in usage]}")
        budgets.append(usage)
    if len(placements) != sum(map(len, costs)):
        raise ValueError("Graph count differs from the placement")
    return budgets


def place(costs, *, core_mib=512, card_mib=4083):
    """Keep each card's consecutive layer group. Assign the largest graphs first."""
    placements = {}
    for card, items in enumerate(costs):
        usage = [0] * 8
        for name, size in sorted(items.items(), key=lambda pair: -pair[1]):
            core = usage.index(min(usage))
            usage[core] += size
            placements[name] = (card, core)
    return placements, assess(costs, placements, core_mib=core_mib, card_mib=card_mib)
