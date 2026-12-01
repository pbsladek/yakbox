"""Measure only the operation under test in time and Python allocation baselines."""

import tracemalloc
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter


@dataclass(slots=True)
class ResourceUsage:
    seconds: float = 0.0
    peak_bytes: int = 0


@contextmanager
def measure_resources() -> Generator[ResourceUsage]:
    usage = ResourceUsage()
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    initial, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    started = perf_counter()
    try:
        yield usage
    finally:
        usage.seconds = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        usage.peak_bytes = peak - initial
        if not already_tracing:
            tracemalloc.stop()
