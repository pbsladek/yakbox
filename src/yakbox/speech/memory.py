"""Memory exhaustion reported by local synthesis backends."""

from __future__ import annotations

import errno

from yakbox.errors import BuildError


class SynthesisMemoryError(BuildError):
    """A local model ran out of memory while synthesizing speech."""

    code = "synthesis_memory_exhausted"


class SynthesisWorkerInterruptedError(BuildError):
    """A local inference child was killed before sending its next result."""

    code = "synthesis_worker_interrupted"


def is_memory_failure(error: BaseException) -> bool:
    """Identify allocation failures and worker interruptions eligible for retry."""
    if isinstance(
        error, MemoryError | SynthesisMemoryError | SynthesisWorkerInterruptedError
    ):
        return True
    if isinstance(error, OSError) and error.errno == errno.ENOMEM:
        return True
    if type(error).__name__ in {"OutOfMemoryError", "AllocationError"}:
        return True
    return isinstance(error, RuntimeError) and any(
        message in str(error).casefold()
        for message in (
            "out of memory",
            "cannot allocate memory",
            "failed to allocate memory",
        )
    )
