"""Use measured host memory to bound local build work."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from yakbox.audio.processes import run_command

_TIGHT_MEMORY_PERCENT = 25
_CRITICAL_MEMORY_PERCENT = 12
_DEFAULT_BATCH_SIZE = 16
_TIGHT_BATCH_SIZE = 4
_UNKNOWN_BATCH_SIZE = 4


def available_memory_percent() -> int | None:
    """Read available memory, including reclaimable pages on Apple Silicon."""
    try:
        if sys.platform == "darwin":
            result = run_command(["/usr/bin/memory_pressure", "-Q"], timeout=2)
            match = re.search(r"memory free percentage:\s*(\d{1,3})%", result.stdout)
            if result.returncode == 0 and match:
                return int(match.group(1))
        elif sys.platform.startswith("linux"):
            return _linux_memory_percent(Path("/proc/meminfo").read_text())
    except OSError, subprocess.TimeoutExpired:
        pass
    return None


def _linux_memory_percent(report: str) -> int | None:
    values = {
        name: int(size)
        for name, size in re.findall(
            r"^(MemTotal|MemAvailable):\s*(\d+)\s*kB", report, re.M
        )
    }
    if values.get("MemTotal", 0) > 0 and "MemAvailable" in values:
        return 100 * values["MemAvailable"] // values["MemTotal"]
    return None


@dataclass(slots=True)
class AdaptiveBatchBudget:
    """Reduce request size after pressure or an allocator failure."""

    ceiling: int = _DEFAULT_BATCH_SIZE

    async def request_size(self) -> int:
        available = await asyncio.to_thread(available_memory_percent)
        if available is None:
            return min(self.ceiling, _UNKNOWN_BATCH_SIZE)
        if available < _CRITICAL_MEMORY_PERCENT:
            return 1
        if available < _TIGHT_MEMORY_PERCENT:
            return min(self.ceiling, _TIGHT_BATCH_SIZE)
        return self.ceiling

    def reduce_after_failure(self, attempted: int) -> None:
        self.ceiling = min(self.ceiling, max(1, attempted // 2))


async def media_jobs(configured: int, *, memory_aware: bool) -> int:
    if not memory_aware:
        return configured
    available = await asyncio.to_thread(available_memory_percent)
    return 1 if available is None or available < _TIGHT_MEMORY_PERCENT else configured
