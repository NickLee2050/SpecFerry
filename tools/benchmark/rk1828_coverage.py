"""Merge completed RK1828 queue samples into a copy of the reviewed request ledger."""

import argparse
import csv
import json
import math
import shlex
from collections import defaultdict
from pathlib import Path
from statistics import median

from tools.benchmark.decode_budget import check_capacity
from tools.benchmark.rk1828_workload import BASELINE

TIMINGS = {
    "ttft_s": "ttft_range_s",
    "wall_s": "wall_range_s",
    "output_tok_s": "output_range_tok_s",
    "decode_tok_s": "decode_range_tok_s",
}
SETUP = ("prepare_s", "host_setup_s", "session_setup_s", "reset_s", "first_decode_s")


def key(row):
    return row["model"], row["backend"], row["decoder"], int(row["input"])


def released_samples(root, issues=None, alias=""):
    """The controller appends the terminal task record after all sample lines."""
    evidence = root / "evidence"
    if not (evidence / "tasks.tsv").exists():
        return
    done = {}
    with (evidence / "tasks.tsv").open() as tasks:
        for line in tasks:
            if not line.endswith("\n"):
                continue
            _, tag, state, count = line.rstrip("\n").split("\t")
            if issues is not None and (
                state
                in {
                    "decode-deferred",
                    "no-eligible-seed",
                    "unsupported",
                    "blocked",
                    "admission-blocked",
                    "failed",
                    "halt",
                }
                or "review-" in state
                or "mismatch" in state
                or (state == "stopped" and count != "0")
            ):
                issues.append((f"{alias}/{tag}", f"{state} ({count})"))
            if set(state.split(",")) <= {"exact", "prefix", "observed", "diagnostic"}:
                done[tag] = int(count)
            elif "mismatch" in state or "review-" in state:
                print(f"Excluded {tag} pending review ({state})")

    if not done:
        return
    batches = defaultdict(list)
    with (evidence / "samples.jsonl").open() as samples:
        for line in samples:
            if line.endswith("\n"):
                sample = json.loads(line)
                if sample["tag"] in done:
                    batches[sample["tag"]].append(sample)

    for tag, count in done.items():
        run = root / "results" / tag
        if (
            len(batches[tag]) != count
            or (run / "halt").exists()
            or not all((run / name).is_file() for name in ("pass", "released"))
            or (run / "status").read_text().strip() != "0"
        ):
            if issues is None:
                raise ValueError(f"{tag} has incomplete execution or release evidence")
            issues.append((f"{alias}/{tag}", "incomplete execution or release"))
            continue
        yield shlex.split((run / "command").read_text()), batches[tag]


def schedule(sample, command):
    """Recognize the reviewed schedules only. Never infer a feature from capacity."""
    if sample["backend"] == "Session":
        return "native"
    if sample["model"] == "Qwen4-9B-A3B":
        flags = {"--paired-rows", "--compact-kv-graphs", "--delta-pair-graphs"}
        if flags.issubset(command) and sample.get("comparison") == "exact":
            return "paired-compact-joined"
    if sample["model"] in {"Qwen3.5-9B", "Gemma4-14B-A4B"}:
        if Path(command[0]).name != "specferry_rk1828_dense_generate":
            raise ValueError("Expected the dense text adapter")
        layout = Path(command[1]) / "layout"
        grouped = layout.is_file() and layout.read_text().strip() == "grouped-c512"
        if not layout.parent.is_dir() or (layout.exists() and not grouped):
            raise ValueError(f"Missing package or unknown layout for {sample['tag']}")
        if sample["model"] == "Qwen3.5-9B" and "--pipeline-delta" in command:
            return "grouped-pipeline" if grouped else "pipeline"
        if sample["model"] == "Gemma4-14B-A4B" and "--ranged-kv" in command:
            return "grouped-M1" if grouped else "M1"
    if sample["model"] == "Gemma4-E4B" and "--m1-tail" in command and "wide" in sample["variant"]:
        return "M128-M1-tail" if "tail2" in sample["variant"] else "M128"
    raise ValueError(f"Unreviewed schedule for {sample['tag']}")


def validate(sample, fixtures):
    n, cap, output = (int(sample[k]) for k in ("input", "limit", "output"))
    check_capacity(n, cap, int(sample["capacity"]))
    family = "g4" if sample["model"].startswith("Gemma4") else "q9"
    matches = [base / f"{family}-{n}.ids" for base in fixtures]
    expected = {tuple(f.read_text().split()) for f in matches if f.is_file()}
    if len(sample["prompt_ids"].split()) != n or expected != {tuple(sample["prompt_ids"].split())}:
        raise ValueError(f"Missing, ambiguous or different prompt for {sample['tag']} at {n}")
    if (
        sample["valid"] is not True
        or not 0 < output <= cap
        or len(sample["ids"].split()) != output
        or sample["stop"] not in ("eos", "max_new_tokens")
        or (sample["stop"] == "max_new_tokens" and output != cap)
    ):
        raise ValueError(f"Invalid generation for {sample['tag']}")
    first, wall = float(sample["ttft_s"]), float(sample["wall_s"])
    if not 0 < first <= wall or not math.isfinite(wall) or (output > 1 and first == wall):
        raise ValueError(f"Invalid timing for {sample['tag']}")
    rates = {"output_tok_s": output / wall}
    if output > 1:
        rates["decode_tok_s"] = (output - 1) / (wall - first)
    for name, rate in rates.items():
        if not math.isclose(rate, float(sample[name]), rel_tol=0.0001, abs_tol=0.000001):
            raise ValueError(f"Inconsistent {name} for {sample['tag']}")


def summarize(samples, path, alias):
    row = samples[0]
    identity = ("model", "backend", "precision", "capacity", "input", "prompt_ids", "limit", "tag")
    if any(str(s[k]) != str(row[k]) for s in samples for k in identity):
        raise ValueError(f"Mixed deployments or prompts for {row['tag']}")
    if len({(r["ids"], r["stop"], r.get("variant")) for r in samples}) != 1:
        raise ValueError(f"Divergent repeats for {row['tag']}")
    # A reviewed screen can repeat a prompt on separate request lines in one process.
    observations = {
        (int(r.get("index", 0)) if path == "screen" else 0, int(r["repeat"])) for r in samples
    }
    if len(observations) != len(samples):
        raise ValueError(f"Duplicate observation for {row['tag']}")
    result = {k: row[k] for k in ("model", "backend", "input", "capacity", "output", "stop")}
    scope = "repeated" if len(samples) >= 3 else "single"
    if any(s.get("comparison") == "diagnostic" for s in samples) or (
        row["backend"] == "SpecFerry"
        and row["precision"] == "W4A16"
        and row["model"] in ("Gemma4-14B-A4B", "Qwen3.5-0.8B")
    ):
        scope = "diagnostic"
    result.update(
        decoder=row["precision"],
        path=path,
        cap=row["limit"],
        runs=len(samples),
        scope=scope,
        source=f"{alias}/{row['tag']}",
    )
    for field in (*TIMINGS, *SETUP):
        if field == "decode_tok_s" and int(row["output"]) == 1:
            continue
        if any(s.get(field) in (None, "") for s in samples):
            continue
        values = [float(s[field]) for s in samples]
        result[field] = f"{median(values):.6f}"
        if field in TIMINGS and len(values) > 1:
            result[TIMINGS[field]] = f"{min(values):.6f}..{max(values):.6f}"
    return result


def priority(row):
    # Prefer the largest admitted cap. Otherwise retain established controls on ties.
    verified_join = row["path"] == "paired-compact-joined" and row["scope"] == "repeated"
    tail = row["path"] == "M128-M1-tail" and int(row["input"]) % 128 in (1, 2)
    return (int(row["cap"] or 0), verified_join, tail, -int(row["capacity"]), int(row["runs"]))


def update(ledger, alias, root, fixtures, issues=None, *, workload=BASELINE):
    for command, batch in released_samples(root, issues, alias):
        groups = defaultdict(list)
        for row in batch:
            n, cap = int(row["input"]), int(row["limit"])
            if not workload.admits(n, cap):
                continue
            validate(row, fixtures)
            group = (
                row["model"],
                row["backend"],
                row["precision"],
                n,
                cap,
                row["capacity"],
                schedule(row, command),
            )
            groups[group].append(row)
        for group, samples in groups.items():
            if issues is not None and len({(s["ids"], s["stop"]) for s in samples}) > 1:
                issues.append((f"{alias}/{samples[0]['tag']}", f"divergent repeats at {group[3]}"))
                continue
            candidate = summarize(samples, group[-1], alias)
            cell = key(candidate)
            previous = ledger[cell]
            if previous["scope"] == "excluded-capacity":
                continue
            if candidate["scope"] == "diagnostic" and previous["scope"] in {"repeated", "single"}:
                if issues is not None:
                    issues.append((candidate["source"], "diagnostic retained outside control"))
                continue
            if priority(candidate) > priority(previous):
                ledger[cell] = {field: candidate.get(field, "") for field in previous}


def screen_side(side, backend, fixtures):
    """Read one reviewed deployment. Never select a comparison just by input length."""
    samples = side["samples"]
    if not samples or side["policy"] != "greedy" or int(side["cards"]) <= 0:
        raise ValueError("Expected a nonempty greedy screen with a known card count")
    source = side["source"]
    first = samples[0]
    for sample in samples:
        validate(sample, fixtures)
        if sample["backend"] != backend or sample["tag"] != source.split("/")[-1]:
            raise ValueError(f"Unexpected source or backend for {source}")
        if sample.get("comparison") not in (None, "observed", "exact"):
            raise ValueError(f"Unverified comparison for {source}")
    row = summarize(samples, "screen", source.split("/")[0])
    if row["scope"] == "diagnostic":
        raise ValueError(f"Diagnostic deployment in screen {source}")
    return row, first["prompt_ids"].split(), first["ids"].split()


def matched_screen(pair, fixtures):
    """Use per-arm timing medians. Keep native longest-cap ledger selections separate."""
    left, prompt, answer = screen_side(pair["spec"], "SpecFerry", fixtures)
    right, other_prompt, other_answer = screen_side(pair["session"], "Session", fixtures)
    fields = ("model", "input", "cap", "output", "stop")
    if prompt != other_prompt or any(str(left[k]) != str(right[k]) for k in fields):
        raise ValueError(f"Unmatched workload for {left['source']} and {right['source']}")
    result = {k: left[k] for k in fields}
    result["same_ids"] = answer == other_answer
    for name, arm in (("spec", left), ("session", right)):
        result[f"{name}_cards"] = pair[name]["cards"]
        for k in ("source", "decoder", "capacity", "runs", "ttft_s", "wall_s", "decode_tok_s"):
            result[f"{name}_{k}"] = arm.get(k, "")
    for metric in ("ttft_s", "wall_s", "decode_tok_s"):
        a, b = (left, right) if metric != "decode_tok_s" else (right, left)
        result[metric + "_gap"] = (
            f"{float(a[metric]) / float(b[metric]):.4f}" if metric in a and metric in b else ""
        )
    return result


def write_screens(pairs, fixtures, output):
    rows = [matched_screen(pair, fixtures) for pair in pairs]
    if not rows:
        raise ValueError("No matched screens supplied")
    with (output / "matched.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_exceptions(ledger, issues, output):
    with (output / "exceptions.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["model", "backend", "decoder", "input", "source", "reason"])
        for cell, row in ledger.items():
            if not int(row["runs"]) or row["scope"] == "diagnostic":
                writer.writerow([*cell, row["source"], row["scope"]])
        for source, reason in sorted(set(issues)):
            writer.writerow(["", "", "", "", source, reason])


def write_report(ledger, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "ledger.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=next(iter(ledger.values())).keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(ledger.values())

    features = defaultdict(lambda: defaultdict(list))
    for (model, backend, decoder, n), row in ledger.items():
        path = row["path"] or row["scope"]
        features[model, backend, path][decoder].append(f"{n}@{row['capacity']}:{row['scope']}")
    with (output / "features.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        widths = sorted({cell[2] for cell in ledger})
        writer.writerow(["model", "backend", "path", *widths])
        for profile, cells in features.items():
            writer.writerow([*profile, *(" ".join(cells[w]) for w in widths)])


def coverage_summary(ledger, backend):
    rows = [row for row in ledger.values() if row["backend"] == backend]
    eligible = [row for row in rows if row["scope"] != "excluded-capacity"]
    count = sum(int(row["runs"]) > 0 for row in eligible)
    diagnostics = sum(row["scope"] == "diagnostic" for row in eligible)
    return (
        f"{backend} {count}/{len(eligible)} executed including {diagnostics} diagnostic"
        f", {len(rows) - len(eligible)} excluded for capacity"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger", type=Path, default=Path("docs/rk1828/performance/generation-coverage.tsv")
    )
    parser.add_argument("--queue", nargs=2, action="append", metavar=("ALIAS", "DIR"), default=[])
    parser.add_argument("--fixtures", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screens", type=Path, help="Reviewed greedy pairs in JSON format")
    args = parser.parse_args()
    with args.ledger.open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    ledger = {key(row): row for row in rows}
    if not rows or len(ledger) != len(rows):
        parser.error("Expected unique, nonempty request cells")
    if args.ledger.resolve() == (args.output / "ledger.tsv").resolve():
        parser.error("Write the candidate ledger separately from the reviewed ledger")
    issues = []
    for alias, name in args.queue:
        root = Path(name)
        if not (root / "evidence").is_dir() or args.output.resolve().is_relative_to(root.resolve()):
            parser.error(f"Expected a queue and a separate output directory for {alias}")
        update(ledger, alias, root, args.fixtures, issues)
    write_report(ledger, args.output)
    write_exceptions(ledger, issues, args.output)
    if args.screens:
        write_screens(json.loads(args.screens.read_text()), args.fixtures, args.output)
    for backend in sorted({row["backend"] for row in rows}):
        print(coverage_summary(ledger, backend))


if __name__ == "__main__":
    main()
