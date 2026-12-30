"""Standard release programs published by the workspace build."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _runtime(target: str) -> Path:
    return ROOT / "build/runtime" / target / "default/release"


EP_RUNTIME = _runtime("np101-ep")
SOC_RUNTIME = _runtime("np101-soc")
HOST_SUPERVISOR = _runtime("host") / "specferry_supervise"


def query(*args, payload=None, blocks=None):
    """Batch offline host work through the release CLI of this checkout only."""
    cli = ROOT / "build/specferry"
    if not cli.is_file():
        raise ValueError(
            "Build the host CLI with make cli before exporting models or analyzing runs"
        )
    # The CLI consumes all source data before publishing the inventory. Keep stderr
    # out of the pipe so a rejected stream cannot deadlock on a long diagnostic.
    import tempfile

    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(
            [str(cli), "--location", str(ROOT), *args, "--json"],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as process,
    ):
        try:
            with process.stdin as pipe:
                if payload is not None:
                    pipe.write(json.dumps(payload, allow_nan=False).encode() + b"\n")
                if blocks is not None:
                    for block in blocks:
                        pipe.write(block)
        except BrokenPipeError:
            pass
        data = process.stdout.read()
        if process.wait():
            log.seek(0)
            raise ValueError(
                log.read().decode(errors="replace").strip() or "SpecFerry host analysis failed"
            )
    report = json.loads(data)
    if report["incomplete"] or report["omitted"] or len(report["rows"]) != report["total"]:
        raise ValueError("Incomplete SpecFerry host report")
    return report["rows"]
