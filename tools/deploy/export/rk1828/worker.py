"""Private library adapter for one Rust-managed export batch."""

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

# Keep native stdout (including SDK diagnostics) out of the response stream.
channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tools.deploy.export.rk1828.common import planner  # noqa: E402


def send(**message):
    data = dict(version=1, id=request["id"], **message)
    print(json.dumps(data, allow_nan=False), file=channel, flush=True)


def callback(task, **fields):
    send(callback=dict(task=task, request=fields))
    reply = json.loads(sys.stdin.readline())
    if reply["version"] != 1 or reply["id"] != request["id"]:
        raise RuntimeError("Unexpected planner response")
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]


planner.callback = callback
initialized = False
for line in sys.stdin:
    request = json.loads(line)
    if request["version"] != 1:
        raise ValueError("Unsupported worker version")
    try:
        name = request["module"]
        args = SimpleNamespace(**request["args"])
        if not name.startswith("tools.reference."):
            name = "tools.deploy.export.rk1828." + name
        if not initialized and ".qwen4" in name and os.getenv("SPECFERRY_QWEN4_SOURCE"):
            overlay = Path(os.environ["SPECFERRY_QWEN4_SOURCE"]).resolve(strict=True)
            sys.path.insert(1, str(overlay))
            spec = importlib.util.find_spec("transformers")
            if not spec or str(overlay / "transformers") not in (
                spec.submodule_search_locations or ()
            ):
                raise ImportError("Unexpected Transformers source")
        if name.endswith(".common.compiler") and os.getenv("SPECFERRY_EXPORT_TOOLKIT"):
            toolkit = Path(os.environ["SPECFERRY_EXPORT_TOOLKIT"]).resolve(strict=True)
            sys.path.insert(1, str(toolkit))
            if deps := os.getenv("SPECFERRY_EXPORT_DEPS"):
                sys.path.insert(2, str(Path(deps).resolve(strict=True)))
            spec = importlib.util.find_spec("rknn")
            if not spec or str(toolkit / "rknn") not in (spec.submodule_search_locations or ()):
                raise ImportError("Unexpected RKNN3 toolkit location")
        adapter = importlib.import_module(name)
        if not initialized and hasattr(args, "threads"):
            import torch

            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(2 if name.endswith(".qwen4.reference") else 1)
        initialized = True
        send(result=adapter.execute(args))
    except Exception as exc:
        traceback.print_exc()
        send(error=f"{type(exc).__name__}: {exc}")
        break
