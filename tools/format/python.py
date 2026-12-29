#!/usr/bin/env python3
"""Apply safe Ruff lint fixes, sort imports, and format project Python code."""

import argparse
import importlib.util
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check without modifying files")
    parser.add_argument("paths", nargs="*", default=["."], help="project paths to format")
    args = parser.parse_args()

    local = ROOT / ".specferry/local.toml"
    path = None
    if local.is_file():
        with local.open("rb") as config:
            path = tomllib.load(config).get("format", {}).get("ruff")
    if path is not None:
        if (
            not isinstance(path, str)
            or not (ROOT / path).is_file()
            or not os.access(ROOT / path, os.X_OK)
        ):
            parser.error("Expected format.ruff to point to an executable file.")
        command = [str(ROOT / path)]
    elif importlib.util.find_spec("ruff") is not None:
        command = [sys.executable, "-m", "ruff"]
    else:
        parser.error("Ruff not found. Activate SpecFerry and install the environment.yml packages.")
    # Judge line length after formatting. Safe fixes include import sorting.
    if not args.check:
        fixes = subprocess.run([*command, "check", "--fix-only", "--", *args.paths], cwd=ROOT)
        if fixes.returncode:
            return fixes.returncode
    format_options = ["--check"] if args.check else []
    formatting = subprocess.run([*command, "format", *format_options, "--", *args.paths], cwd=ROOT)
    lint = subprocess.run([*command, "check", "--", *args.paths], cwd=ROOT)
    return int(lint.returncode != 0 or formatting.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
