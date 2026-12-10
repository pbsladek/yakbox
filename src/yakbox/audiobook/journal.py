from __future__ import annotations

import asyncio
import fcntl
import json
import os
from collections.abc import AsyncGenerator, Generator
from contextlib import (
    AbstractContextManager,
    ExitStack,
    asynccontextmanager,
    contextmanager,
)
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from yakbox import __version__
from yakbox._files import atomic_write_bytes, safe_child
from yakbox.contracts import is_schema_version, schema_uri
from yakbox.errors import ArtifactError, BuildError


@dataclass(frozen=True, slots=True)
class JournalEvent:
    schema: str
    schema_version: int
    yakbox_version: str
    timestamp: str
    run_id: str
    event: str
    node_id: str | None = None
    fingerprint: str | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    error: str | None = None
    usage: dict[str, object] | None = None


class RunJournal:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(
        self,
        event: str,
        *,
        node_id: str | None = None,
        fingerprint: str | None = None,
        artifact_path: str | None = None,
        artifact_sha256: str | None = None,
        error: str | None = None,
        usage: dict[str, object] | None = None,
    ) -> JournalEvent:
        if not event.strip():
            raise BuildError("Journal event name must not be empty")
        record = JournalEvent(
            schema=schema_uri("audiobook-journal"),
            schema_version=1,
            yakbox_version=__version__,
            timestamp=datetime.now(UTC).isoformat(),
            run_id=self.run_id,
            event=event,
            node_id=node_id,
            fingerprint=fingerprint,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha256,
            error=error,
            usage=usage,
        )
        payload = json.dumps(_event_dict(record), sort_keys=True)
        with self.path.open("ab") as stream:
            stream.write(payload.encode() + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        return record

    def events(self) -> tuple[dict[str, object], ...]:
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return ()
        events: list[dict[str, object]] = []
        valid_bytes = 0
        torn_tail: bytes | None = None
        with stream:
            for index, line in enumerate(stream, 1):
                if not line.endswith(b"\n"):
                    torn_tail = line
                    break
                try:
                    value = json.loads(line)
                except ValueError as error:
                    raise BuildError(f"Corrupt journal record {index}") from error
                _validate_event(value, self.run_id, index)
                events.append(value)
                valid_bytes += len(line)
        if torn_tail is not None:
            events.append(_event_dict(self._recover_tail(torn_tail, valid_bytes)))
        return tuple(events)

    def _recover_tail(self, tail: bytes, offset: int) -> JournalEvent:
        diagnostic = self.path.with_suffix(".torn")
        atomic_write_bytes(diagnostic, tail, overwrite=True)
        with self.path.open("r+b") as stream:
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())
        return self.append(
            "journal_recovered",
            error="discarded and preserved a torn final journal record",
        )


def new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid4().hex[:8]}"


class _LockBusyError(BuildError):
    """Another owner holds an incompatible advisory lock."""


@contextmanager
def file_lock(
    path: Path, *, wait: bool = False, shared: bool = False
) -> Generator[None]:
    """Lock a stable inode. The kernel releases it when the descriptor closes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(stream, mode | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise _LockBusyError(f"Resource is already locked: {path}") from error
        yield


def _legacy_owner_active(marker: Path) -> bool:
    """Recognize live PID markers left by a pre-flock Yakbox process."""
    try:
        record = marker.read_text(encoding="ascii")
    except FileNotFoundError:
        return False
    except UnicodeError:
        return True
    if record.endswith("flock-v1\n"):
        return False  # The stable flock is authoritative for this marker.
    try:
        pid = int(record.strip().removeprefix("pid="))
        if pid > 0:
            os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except ValueError, OverflowError, PermissionError:
        pass
    return True


def file_locked(path: Path) -> bool:
    """Probe an exclusive lock without creating the file."""
    try:
        with path.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
    except FileNotFoundError:
        return False


def target_locked(state_root: Path, target: str) -> bool:
    """Read kernel lock ownership and recognize active pre-flock builds."""
    locks = safe_child(state_root, state_root / "locks")
    marker = safe_child(locks, locks / f"{target}.lock")
    return file_locked(
        safe_child(locks, marker.with_suffix(".flock"))
    ) or _legacy_owner_active(marker)


OUTPUT_LOCK_NAME = ".yakbox-output.lock"


def synthesis_cache_lock(
    workspace: Path, *, shared: bool, wait: bool = False
) -> AbstractContextManager[None]:
    """Allow concurrent chapter users, or one cleanup from recheck through deletion."""
    path = safe_child(
        workspace, workspace / ".yakbox" / "cache" / ".synthesis-maintenance.lock"
    )
    return file_lock(path, shared=shared, wait=wait)


@asynccontextmanager
async def chapter_cache_lock(workspace: Path) -> AsyncGenerator[None]:
    """Wait for active cleanup without blocking other coroutines or cancellation."""
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(synthesis_cache_lock(workspace, shared=True))
                break
            except _LockBusyError:
                await asyncio.sleep(0.05)
        yield


def output_lock(root: Path) -> AbstractContextManager[None]:
    return file_lock(safe_child(root, root / OUTPUT_LOCK_NAME))


@contextmanager
def target_lock(
    state_root: Path, target: str, *, output_root: Path | None = None
) -> Generator[None]:
    locks = safe_child(state_root, state_root / "locks")
    marker = safe_child(locks, locks / f"{target}.lock")
    with ExitStack() as stack:
        stack.enter_context(file_lock(safe_child(locks, marker.with_suffix(".flock"))))
        if marker.exists():
            if _legacy_owner_active(marker):
                raise BuildError(f"Target is already locked: {marker}")
            marker.unlink(missing_ok=True)
        # Older clients claim the lock by creating this marker exclusively.
        try:
            atomic_write_bytes(marker, f"pid={os.getpid()}\nflock-v1\n".encode())
        except ArtifactError:
            if marker.exists():
                raise BuildError(f"Target is already locked: {marker}") from None
            raise
        stack.callback(marker.unlink, missing_ok=True)
        if output_root is not None:
            stack.enter_context(output_lock(output_root))
        yield


def _event_dict(record: JournalEvent) -> dict[str, object]:
    return {
        "$schema" if field == "schema" else field: value
        for field, value in asdict(record).items()
        if value is not None
    }


def _validate_event(value: object, run_id: str, index: int) -> None:
    if not isinstance(value, dict):
        raise BuildError(f"Invalid journal record {index}")
    if value.get("$schema") != schema_uri("audiobook-journal") or not is_schema_version(
        value.get("schema_version")
    ):
        raise BuildError(f"Unsupported journal record {index}")
    if value.get("run_id") != run_id:
        raise BuildError(f"Journal run identity mismatch at record {index}")
    if not isinstance(value.get("event"), str) or not isinstance(
        value.get("timestamp"), str
    ):
        raise BuildError(f"Invalid journal record {index}")
