"""Ownership of concurrent operations with a shared lifetime."""

import asyncio
from collections.abc import Coroutine


async def gather_owned[T](*operations: Coroutine[object, None, T]) -> tuple[T, ...]:
    """Drain siblings before propagating the operation's original exception."""
    tasks = [asyncio.create_task(operation) for operation in operations]
    try:
        return tuple(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
