"""Human-readable live build status without changing JSON output contracts."""

from __future__ import annotations

import shlex
import time
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.text import Text

from yakbox.audiobook.status import (
    RunProgress,
    SavedRetry,
    read_run_progress,
    read_saved_failures,
    read_saved_timings,
)


def watch_status(
    workspace: Path,
    target: str,
    console: Console,
    *,
    interval: float = 2,
    exit_when_done: bool = False,
) -> bool:
    """Refresh read-only status; optionally return whether a terminal run succeeded."""
    with Live(console=console, auto_refresh=False) as display:
        while True:
            snapshot = read_run_progress(workspace, target)
            rendered = Text(_progress_message(snapshot, target, interval))
            if console.is_terminal:
                display.update(rendered, refresh=True)
            else:
                console.print(rendered)
            if (
                exit_when_done
                and snapshot is not None
                and snapshot.state
                in {"complete", "failed", "interrupted", "cancelled", "stopped"}
            ):
                return snapshot.state == "complete"
            time.sleep(interval)


def _progress_message(
    progress: RunProgress | None, target: str, interval: float
) -> str:
    if progress is None:
        return f"Waiting for a build for target {target}. Ctrl+C to stop."
    lines = [
        f"Target: {target} | Run: {progress.run_id} | State: {progress.state}",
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
    lines.append(f"Refreshing every {interval:g} seconds. Ctrl+C to stop.")
    return "\n".join(lines)


def status_timings(
    workspace: Path, runs: tuple[dict[str, object], ...]
) -> tuple[list[dict[str, object]], str]:
    """Present stage time and the three slowest chapters per saved run."""
    reports = []
    lines = []
    for run in runs:
        run_id = str(run["run_id"])
        timings = read_saved_timings(workspace, run_id)
        if timings is None:
            continue
        reports.append(asdict(timings))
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
    details = []
    lines = []
    for item in failures:
        argv = (
            "yakbox",
            "build",
            str(manifest),
            "--target",
            target,
            "--chapter",
            item.chapter_id,
            *options,
        )
        details.append({**asdict(item), "retry_argv": list(argv)})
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
