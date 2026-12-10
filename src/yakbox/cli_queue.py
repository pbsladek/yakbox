"""Commands for persistent chapter-by-chapter builds."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NoReturn

import click

from yakbox._files import safe_child
from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.build_queue import (
    BuildQueue,
    drain_queue,
    enqueue_build,
    pause_queue,
    read_queue,
    resume_queue,
)
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.time_estimate import BuildTimeEstimate
from yakbox.cli_completion import discover_manifest
from yakbox.cli_options import manifest_option
from yakbox.errors import YakboxError, stable_error_code


def register_queue_commands(
    main: click.Group,
    *,
    emit: Callable[[dict[str, object], str], None],
    fail: Callable[[Exception], NoReturn],
) -> None:
    @main.group("queue")
    @click.option(
        "--file",
        type=click.Path(dir_okay=False, path_type=Path),
        help="Use this file instead of the project's .yakbox/queue.json.",
    )
    @click.pass_context
    def queue(ctx: click.Context, file: Path | None) -> None:
        """Queue and resume book builds one chapter at a time."""
        ctx.meta["queue_file"] = file

    def dispatch(operation: Callable[[Path], BuildQueue]) -> None:
        try:
            _show_queue(operation(_queue_path()), emit)
        except (YakboxError, OSError, ValueError) as error:
            fail(error)

    @queue.command("add")
    @manifest_option
    @click.option("--target", default="default", help="Build this named target.")
    @click.option("--chapter", help="Queue only these chapters.")
    def add(manifest: Path, target: str, chapter: str | None) -> None:
        """Append a build to the queue."""

        dispatch(
            partial(_append_queue, manifest=manifest, target=target, chapter=chapter)
        )

    @queue.command("list")
    @click.option(
        "--estimate", is_flag=True, help="Estimate remaining work from local history."
    )
    def list_jobs(estimate: bool) -> None:
        """Show queued jobs and their completed chapters."""
        try:
            _show_queue(read_queue(_queue_path()), emit, estimate=estimate)
        except (YakboxError, OSError, ValueError) as error:
            fail(error)

    @queue.command("run")
    def run() -> None:
        """Run ready jobs in order until the queue empties or pauses."""
        dispatch(lambda path: asyncio.run(drain_queue(path)))

    @queue.command("pause")
    def pause() -> None:
        """Pause the queue after the current chapter finishes."""
        dispatch(pause_queue)

    @queue.command("resume")
    def resume() -> None:
        """Clear the pause so the next run can continue."""
        dispatch(resume_queue)


def _queue_path() -> Path:
    file = click.get_current_context().meta["queue_file"]
    if file is not None:
        return Path(file).expanduser().resolve()
    root = discover_manifest(Path.cwd()).parent
    return safe_child(root, root / ".yakbox" / "queue.json")


def _show_queue(
    state: BuildQueue,
    emit: Callable[[dict[str, object], str], None],
    *,
    estimate: bool = False,
) -> None:
    rows = [
        f"{job.id}  {job.status}  {job.target}  {job.manifest}" for job in state.jobs
    ]
    header = "Queue paused" if state.paused else "Queue ready"
    data = {**state.to_dict(), "queue_file": str(_queue_path())}
    if estimate:
        estimates, total = _queue_estimates(state)
        data["job_time_estimates"] = estimates
        data["time_estimate"] = total.to_dict()
        rows.append(total.summary())
    emit(data, "\n".join((f"{header} · {_queue_path()}", *rows)))


def _queue_estimates(
    state: BuildQueue,
) -> tuple[list[dict[str, object]], BuildTimeEstimate]:
    estimates: list[dict[str, object]] = []
    lower = upper = 0.0
    evidence = 0
    missing: set[str] = set()
    for job in state.jobs:
        if job.status == "complete":
            continue
        try:
            prepared = prepare_build(
                load_manifest(Path(job.manifest)),
                target_name=job.target,
                chapter_selector=job.chapter,
            )
            timing = prepared.preflight().time_estimate
        except (YakboxError, OSError, ValueError) as error:
            missing.add(f"job {job.id}")
            estimates.append({"id": job.id, "error": stable_error_code(error)})
            continue
        if timing is not None:
            estimates.append({"id": job.id, "estimate": timing.to_dict()})
            lower += timing.lower_seconds or 0.0
            upper += timing.upper_seconds or 0.0
            evidence += timing.sample_runs
            missing.update(timing.missing_stages)
    total = BuildTimeEstimate(
        None if missing else lower,
        None if missing else upper,
        evidence,
        tuple(sorted(missing)),
    )
    return estimates, total


def _append_queue(
    path: Path, *, manifest: Path, target: str, chapter: str | None
) -> BuildQueue:
    enqueue_build(path, manifest, target=target, chapter=chapter)
    return read_queue(path)
