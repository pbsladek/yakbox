"""Persistent sequential builds with checkpoints at chapter boundaries."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from yakbox._files import atomic_write_json, safe_child
from yakbox.audio.processes import run_media
from yakbox.audiobook.backend import BuildSpeechSession
from yakbox.audiobook.build import (
    PreparedBuild,
    prepare_build,
)
from yakbox.audiobook.build_artifacts import PlanArtifacts
from yakbox.audiobook.journal import file_lock, new_run_id
from yakbox.audiobook.manifest import load_manifest
from yakbox.contracts import (
    is_schema_version,
    is_timestamp,
    runtime_metadata,
    schema_uri,
)
from yakbox.errors import BuildError, ValidationError, YakboxError, stable_error_code


@dataclass(frozen=True, slots=True)
class QueueJob:
    id: str
    manifest: str
    target: str
    chapter: str | None
    status: str = "queued"
    plan_fingerprint: str | None = None
    completed_chapters: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class BuildQueue:
    paused: bool = False
    jobs: tuple[QueueJob, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            **runtime_metadata("audiobook-build-queue"),
            "paused": self.paused,
            "jobs": [asdict(job) for job in self.jobs],
        }


def _read_job(value: object) -> QueueJob:
    if not isinstance(value, dict) or value.keys() != {
        f.name for f in fields(QueueJob)
    }:
        raise ValidationError("Invalid build queue job")
    for field in ("id", "manifest", "target"):
        if not isinstance(value.get(field), str) or not value[field]:
            raise ValidationError(f"Invalid build queue job field: {field}")
    for field in ("chapter", "plan_fingerprint", "error"):
        if value.get(field) is not None and not isinstance(value[field], str):
            raise ValidationError(f"Invalid build queue job field: {field}")
    fingerprint = value.get("plan_fingerprint")
    if fingerprint is not None and not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValidationError("Invalid build queue plan fingerprint")
    status = value.get("status")
    completed = value.get("completed_chapters")
    if (
        status not in ("queued", "running", "failed", "complete")
        or not isinstance(completed, list)
        or any(not isinstance(item, str) for item in completed)
        or len(set(completed)) != len(completed)
    ):
        raise ValidationError("Invalid build queue checkpoint")
    return QueueJob(
        value["id"],
        value["manifest"],
        value["target"],
        value.get("chapter"),
        status,
        value.get("plan_fingerprint"),
        tuple(completed),
        value.get("error"),
    )


def _valid_queue_metadata(raw: dict[str, object]) -> bool:
    return (
        raw.get("$schema") == schema_uri("audiobook-build-queue")
        and is_schema_version(raw.get("schema_version"))
        and isinstance(raw.get("yakbox_version"), str)
        and is_timestamp(raw.get("timestamp"), require_utc=False)
    )


def read_queue(path: Path) -> BuildQueue:
    """Read the last committed queue state."""
    try:
        raw = json.loads(path.read_bytes())
    except FileNotFoundError:
        return BuildQueue()
    except (OSError, ValueError) as error:
        raise ValidationError(f"Cannot read build queue: {path}") from error
    if (
        not isinstance(raw, dict)
        or not _valid_queue_metadata(raw)
        or type(raw.get("paused")) is not bool
        or not isinstance(raw.get("jobs"), list)
    ):
        raise ValidationError(f"Invalid build queue: {path}")
    jobs = tuple(_read_job(job) for job in raw["jobs"])
    if len({job.id for job in jobs}) != len(jobs):
        raise ValidationError("Build queue contains duplicate job IDs")
    return BuildQueue(raw["paused"], jobs)


def _queue_lock(path: Path, suffix: str) -> Path:
    return safe_child(path.parent, path.with_name(f".{path.name}.{suffix}.lock"))


def _change_queue(path: Path, change: Callable[[BuildQueue], BuildQueue]) -> BuildQueue:
    with file_lock(_queue_lock(path, "state"), wait=True):
        state = change(read_queue(path))
        atomic_write_json(path, state.to_dict())
    return state


def enqueue_build(
    path: Path, manifest_path: Path, *, target: str, chapter: str | None
) -> QueueJob:
    """Append a validated build request without starting inference."""
    manifest = load_manifest(manifest_path)
    prepare_build(manifest, target_name=target, chapter_selector=chapter)
    job = QueueJob(new_run_id(), str(manifest.path), target, chapter)
    _change_queue(path, lambda state: replace(state, jobs=(*state.jobs, job)))
    return job


def pause_queue(path: Path) -> BuildQueue:
    """Request a durable pause before the next chapter starts."""
    return _change_queue(path, lambda state: replace(state, paused=True))


def resume_queue(path: Path) -> BuildQueue:
    """Make paused work and failed checkpoints eligible for the next run."""
    return _change_queue(
        path,
        lambda state: BuildQueue(
            jobs=tuple(
                replace(job, status="queued", error=None)
                if job.status == "failed"
                else job
                for job in state.jobs
            )
        ),
    )


def _save_job(path: Path, job: QueueJob, *, pause: bool = False) -> None:
    _change_queue(
        path,
        lambda state: BuildQueue(
            state.paused or pause,
            tuple(job if entry.id == job.id else entry for entry in state.jobs),
        ),
    )


async def drain_queue(path: Path) -> BuildQueue:
    """Run queued chapters serially, under a lock that survives process interruption."""
    with file_lock(_queue_lock(path, "runner")):
        while True:
            queue = read_queue(path)
            if queue.paused:
                return queue
            job = next(
                (job for job in queue.jobs if job.status in {"queued", "running"}), None
            )
            if job is None:
                return queue
            await _run_job(path, job)


async def _run_job(path: Path, job: QueueJob) -> None:
    try:
        prepared = prepare_build(
            load_manifest(Path(job.manifest)),
            target_name=job.target,
            chapter_selector=job.chapter,
        )
        if job.plan_fingerprint != prepared.plan.fingerprint:
            job = replace(
                job, plan_fingerprint=prepared.plan.fingerprint, completed_chapters=()
            )
        job = replace(job, status="running", error=None)
        _save_job(path, job)
        log_root = safe_child(
            prepared.manifest.root, prepared.manifest.root / ".yakbox" / "queue-logs"
        )
        log = safe_child(log_root, log_root / f"{job.id}.log")
        with prepared.execution_lock():
            prepared = prepared.with_run_history()
            await run_media(prepared.validate_storage)
            async with AsyncExitStack() as stack:
                await _run_chapters(
                    path, job, prepared, prepared.speech_session(stack, log)
                )
    except (YakboxError, OSError, ValueError) as error:
        current = next(entry for entry in read_queue(path).jobs if entry.id == job.id)
        _save_job(
            path,
            replace(current, status="failed", error=stable_error_code(error)),
            pause=True,
        )
        raise


async def _run_chapters(
    path: Path, job: QueueJob, prepared: PreparedBuild, speech: BuildSpeechSession
) -> None:
    chapter_ids = tuple(dict.fromkeys(node.chapter_id for node in prepared.nodes))
    artifacts = PlanArtifacts(prepared.plan, prepared.target.output_root)
    completed = set(job.completed_chapters)
    for chapter_id in chapter_ids:
        if read_queue(path).paused:
            return
        chapter = prepared.for_chapters(frozenset({chapter_id}))
        if chapter_id in completed and await run_media(
            artifacts.all_reusable, chapter.nodes
        ):
            continue
        result = await chapter.execute_locked(
            dry_run=False,
            resume=True,
            progress=None,
            shared_speech=speech,
            retain_speech=chapter_id != chapter_ids[-1],
        )
        if result.failed_nodes:
            raise BuildError(f"Queued build did not complete chapter {chapter_id}")
        completed.add(chapter_id)
        job = replace(
            job,
            completed_chapters=tuple(item for item in chapter_ids if item in completed),
        )
        _save_job(path, job)
    _save_job(path, replace(job, status="complete"))
