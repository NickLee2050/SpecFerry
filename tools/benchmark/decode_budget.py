"""Admit natural generation using complete, untraced runs on the same deployment."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    deployment: str
    source: str
    generated: int
    first_seconds: float
    total_seconds: float


def check_capacity(prompt_tokens: int, cap: int, capacity: int) -> None:
    """Reserve all requested rows, including a final prediction that may never be consumed."""
    if min(prompt_tokens, cap) < 1 or prompt_tokens + cap > capacity:
        raise ValueError(f"Request {prompt_tokens}+{cap} does not fit C{capacity}")


def estimate_decode(deployment: str, cap: int, samples: list[Observation]):
    """Return forecast seconds and the selected shorter run, or None without evidence.

    The caller excludes warmup, replay, profiling and invalid runs before supplying samples.
    Deployment includes backend, model, precision, capacity and execution settings.
    """
    if not deployment or cap < 2:
        raise ValueError("Expected a deployment and an output cap of at least two")
    best = None
    for sample in samples:
        if sample.deployment != deployment or not 2 <= sample.generated < cap:
            continue
        if not 0 <= sample.first_seconds < sample.total_seconds < math.inf:
            raise ValueError(f"Invalid generation timing for {sample.source}")
        rate = (sample.generated - 1) / (sample.total_seconds - sample.first_seconds)
        seconds = (cap - 1) / (1.25 * rate)
        if best is None or seconds < best[0]:
            best = seconds, sample
    return best


def largest_output(deployment: str, samples: list[Observation], seconds: float = 60.0):
    """Apply only the time rule. Capacity and device admission are independent."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive finite Decode budget")
    for cap in (1024, 512, 256, 128, 64, 16):
        estimate = estimate_decode(deployment, cap, samples)
        if estimate is not None and estimate[0] <= seconds:
            return cap, *estimate
    return None
