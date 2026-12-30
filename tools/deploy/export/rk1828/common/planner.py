"""Thin adapter for the Rust RK1828 export and reference planner."""

from tools.deploy.programs import query

callback = None


def plan(task, **request):
    if callback is not None:
        return callback(task, **request)
    (row,) = query("manage", "artifacts", "rk1828", payload={"task": task, "request": request})
    return row["result"]
