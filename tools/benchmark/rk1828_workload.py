"""Natural generation request limits for the seven baseline inputs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    fixed_caps: tuple[tuple[int, int], ...]
    variable_input: int
    minimum_cap: int

    def admits(self, length: int, cap: int) -> bool:
        if length == self.variable_input:
            return cap >= self.minimum_cap
        return (length, cap) in self.fixed_caps


BASELINE = Workload(
    fixed_caps=((64, 16), (193, 64), (384, 16), (513, 16), (1025, 16), (1920, 16)),
    variable_input=896,
    minimum_cap=16,
)
