"""Standard release programs published by the workspace build."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _runtime(target: str) -> Path:
    return ROOT / "build/runtime" / target / "default/release"


EP_RUNTIME = _runtime("np101-ep")
SOC_RUNTIME = _runtime("np101-soc")
HOST_SUPERVISOR = _runtime("host") / "specferry_supervise"
