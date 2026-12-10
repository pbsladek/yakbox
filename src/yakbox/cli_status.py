"""Human-readable live build status without changing JSON output contracts."""

from __future__ import annotations

import shlex
import time
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.text import Text

from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.planner import BuildStage
from yakbox.audiobook.status import (
    RunProgress,
    SavedRetry,
    known_run_ids,
    read_run_progress,
    read_saved_failures,
    read_saved_timings,
)
from yakbox.errors import BuildError, YakboxError, stable_error_code

_TERMINAL_STATES = {"complete", "failed", "interrupted", "cancelled", "stopped"}


def watch_status(
    workspace: Path,
    target: str,
    console: Console,
    *,
    interval: float = 2,
) -> None:
    """Refresh read-only progress until interrupted."""
    with Live(console=console, auto_refresh=False) as display:
        while True:
            snapshot = read_run_progress(workspace, target)
            summary = (
                _progress_message(snapshot, target)
                if snapshot
                else f"Waiting for a build for target {target}"
            )
            rendered = Text(
                f"{summary}\nRefreshing every {interval:g} seconds. Ctrl+C to stop."
            )
            if console.is_terminal:
                display.update(rendered, refresh=True)
            else:
                console.print(rendered)
            time.sleep(interval)


def wait_for_run(
    workspace: Path,
    target: str | None,
    run_id: str | None,
    *,
    timeout: float,
    interval: float,
) -> RunProgress:
    """Wait for one run, excluding existing runs when watching for a new one."""
    excluded = known_run_ids(workspace) if run_id is None else frozenset()
    deadline = time.monotonic() + timeout
    while True:
        progress = read_run_progress(workspace, target, run_id=run_id, exclude=excluded)
        if progress is not None:
            run_id = progress.run_id
            if progress.state in _TERMINAL_STATES:
                return progress
        elif run_id is not None:
            where = f" for target {target!r}" if target is not None else ""
            raise BuildError(f"No run {run_id!r}{where}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BuildError(f"Timed out waiting for {run_id or 'the next run'}")
        time.sleep(min(interval, remaining))


def current_status(manifest: Path, target: str) -> tuple[dict[str, object], str]:
    """Summarize the latest run separately from readiness of the current source."""
    progress = read_run_progress(manifest.parent, target)
    summary = _progress_message(progress, target)
    data: dict[str, object] = {
        "current_run": run_status(progress) if progress is not None else None,
    }
    try:
        state, detail, command = _readiness(manifest, target, progress)
    except (YakboxError, OSError, ValueError) as error:
        message = (
            str(error).replace("\n", " ")[:2048]
            if isinstance(error, YakboxError)
            else "Could not read the current build inputs"
        )
        data["readiness_error"] = {"code": stable_error_code(error), "message": message}
        return data, f"{summary}\nReadiness unavailable · {message}"
    argv = ("yakbox", *command, "--manifest", str(manifest), "--target", target)
    data["readiness"] = state
    return data, f"{summary}\nReadiness · {detail}\nNext command · {shlex.join(argv)}"


def _readiness(
    manifest: Path, target: str, progress: RunProgress | None
) -> tuple[str, str, tuple[str, ...]]:
    if progress is not None and progress.state in {"running", "waiting"}:
        return "building", "Build in progress", ("status", "--watch")
    prepared = prepare_build(load_manifest(manifest), target_name=target)
    pending = prepared.work().report.pending_nodes
    if pending:
        return (
            "needs_build",
            f"{pending} pending stages in the current project",
            ("build",),
        )
    if prepared.through_stage is not BuildStage.INSPECT:
        return (
            "partial_target",
            "This target is configured for a partial build",
            ("plan",),
        )
    return (
        "ready_to_check",
        "Build output is current. Check release readiness.",
        ("release", "check"),
    )


def run_status(progress: RunProgress) -> dict[str, object]:
    """Serialize one run's state and progress counts."""
    return {
        "run_id": progress.run_id,
        "target": progress.target,
        "state": progress.state,
        "completed_chapters": progress.completed_chapters,
        "chapters": len(progress.chapters),
        "completed_stages": progress.completed_nodes,
        "stages": len(progress.nodes),
    }


def _progress_message(progress: RunProgress | None, target: str) -> str:
    if progress is None:
        return f"No build yet for target {target}"
    lines = [
        f"Target: {target} | Latest run: {progress.run_id} | State: {progress.state}",
        f"Chapters: {progress.completed_chapters}/{len(progress.chapters)} complete",
        f"Stages: {progress.completed_nodes}/{len(progress.nodes)} complete, "
        f"{sum(node.state == 'reused' for node in progress.nodes)} reused, "
        f"{sum(node.state == 'failed' for node in progress.nodes)} failed, "
        f"{sum(node.state == 'skipped' for node in progress.nodes)} skipped",
    ]
    lines.extend(
        f"{node.state.capitalize()}: {node.chapter} ({node.stage})"
        for node in progress.nodes
        if node.state == "failed"
        or (node.state == "running" and progress.state == "running")
    )
    return "\n".join(lines)


def status_timings(
    workspace: Path, runs: tuple[dict[str, object], ...]
) -> tuple[list[dict[str, object]], str]:
    """Present stage time and the three slowest chapters per saved run."""
    reports: list[dict[str, object]] = []
    lines = []
    for run in runs:
        run_id = str(run["run_id"])
        timings = read_saved_timings(workspace, run_id)
        if timings is None:
            continue
        reports.append(asdict(timings, dict_factory=dict[str, object]))
        lines.append(f"Run {run_id} · {timings.wall_seconds:.2f}s elapsed")
        lines.extend(
            f"  {stage}: {seconds:.2f}s"
            for stage, seconds in timings.stage_seconds.items()
        )
        slowest = sorted(
            timings.chapter_seconds.items(), key=lambda item: (-item[1], item[0])
        )[:3]
        lines.extend(
            f"  Chapter {chapter}: {seconds:.2f}s" for chapter, seconds in slowest
        )
    return reports, "\n".join(lines) or "No saved build timings"


def status_failures(
    workspace: Path, manifest: Path, target: str, run: dict[str, object]
) -> tuple[list[dict[str, object]], str]:
    """Describe a failed attempt and its chapter-scoped retry commands."""
    failures, retry = read_saved_failures(workspace, str(run["run_id"]))
    options = _retry_options(retry)
    details: list[dict[str, object]] = []
    lines = []
    for item in failures:
        argv = (
            "yakbox",
            "build",
            "--manifest",
            str(manifest),
            "--target",
            target,
            "--chapter",
            item.chapter_id,
            *options,
        )
        details.append(
            {**asdict(item, dict_factory=dict[str, object]), "retry_argv": list(argv)}
        )
        source = (
            f" · {item.source_path}:{item.start_line}-{item.end_line}"
            if item.source_path is not None
            else ""
        )
        lines.append(
            f"Failed: {item.chapter_id} ({item.stage}){source}\n"
            f"Retry: {shlex.join(argv)}"
        )
    return details, "\n".join(
        lines
    ) or "Build failed before a chapter stage was recorded"


def _retry_options(retry: SavedRetry) -> tuple[str, ...]:
    flags = []
    if retry.profile is not None:
        flags.extend(("--profile", retry.profile))
    if retry.from_stage is not None:
        option = "--refresh-from" if retry.refresh else "--from"
        flags.extend((option, retry.from_stage.value))
    if retry.through_stage is not None:
        flags.extend(("--through", retry.through_stage.value))
    if retry.cache_only:
        flags.append("--cache-only")
    if retry.memory_aware:
        flags.append("--memory-aware")
    if retry.media_jobs is not None:
        flags.extend(("--media-jobs", str(retry.media_jobs)))
    return tuple(flags)
