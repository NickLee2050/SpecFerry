"""Publish one untimed experiment summary using the same validator as the CLI."""

import json
import subprocess
from pathlib import Path


def write_experiment(directory, *, name, target, scope, metrics, cli="specferry", **fields):
    """Pass custom data under extensions. Keep bulk data in relative attachments."""
    record = {
        "schema_version": 1,
        "execution": "unknown",
        "numerics": "unknown",
        "release": "unknown",
        **fields,
        "name": name,
        "target": target,
        "scope": scope,
        "metrics": metrics,
    }
    result = subprocess.run(
        [cli, "manage", "reports", "--from", "-", "--output", directory, "--json"],
        input=json.dumps(record, allow_nan=False),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return Path(json.loads(result.stdout)["summary"]["output"])
