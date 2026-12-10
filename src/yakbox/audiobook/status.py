"""Read-only progress snapshots from build plans and append-only journals."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from yakbox._files import safe_child
from yakbox.audiobook.journal import _validate_event, file_locked
from yakbox.audiobook.planner import BuildStage
from yakbox.contracts import is_schema_version, schema_uri
from yakbox.errors import BuildError

_NODE_EVENTS = {
    "node_started": "running",
    "node_completed": "complete",
    "node_reused": "reused",
    "node_failed": "failed",
    "node_not_run": "skipped",
}
_RUN_EVENTS = {
    "run_started": "running",
    "run_resumed": "running",
    "run_complete": "complete",
    "run_failed": "failed",
    "run_interrupted": "interrupted",
    "run_cancelled": "cancelled",
}


@dataclass(frozen=True, slots=True)
class NodeStatus:
    """Latest recorded state of one planned chapter stage."""

    id: str
    chapter: str
    stage: str
    state: str = "pending"


@dataclass(frozen=True, slots=True)
class RunProgress:
    """An in-memory snapshot; reading it never recovers or modifies a journal."""

    run_id: str
    target: str
    state: str
    nodes: tuple[NodeStatus, ...]

    @property
    def completed_nodes(self) -> int:
        """Count completed or reused stages without counting retries twice."""
        return sum(node.state in {"complete", "reused"} for node in self.nodes)

    @property
    def chapters(self) -> tuple[str, ...]:
        """Return the selected chapter IDs in plan order."""
        return tuple(dict.fromkeys(node.chapter for node in self.nodes))

    @property
    def completed_chapters(self) -> int:
        """Count chapters whose selected stages have all completed."""
        unfinished = {
            node.chapter
            for node in self.nodes
            if node.state not in {"complete", "reused"}
        }
        return len(self.chapters) - len(unfinished)


def read_run_history(
    workspace: Path, target: str, *, limit: int | None = None
) -> tuple[dict[str, object], ...]:
    """Read target summaries newest first, stopping after the requested count."""
    if limit is not None and limit < 1:
        raise ValueError("Run history limit must be positive")
    root = workspace.resolve()
    runs = safe_child(root, root / ".yakbox" / "runs")
    candidates: list[tuple[int, str, Path]] = []
    for candidate in runs.glob("*/run.json"):
        path = safe_child(root, candidate)
        try:
            modified = path.stat().st_mtime_ns
        except FileNotFoundError:
            continue
        candidates.append((modified, path.parent.name, path))
    summaries: list[dict[str, object]] = []
    for _, _, path in sorted(candidates, reverse=True):
        try:
            summary = _read_summary(path)
        except FileNotFoundError:
            continue  # Cleanup may have removed the run.
        if summary["target"] == target:
            summaries.append(summary)
            if limit is not None and len(summaries) >= limit:
                break
    return tuple(summaries)


def _read_summary(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_bytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise BuildError("Invalid saved run summary") from error
    if (
        not isinstance(raw, dict)
        or raw.get("$schema") != schema_uri("audiobook-run")
        or not is_schema_version(raw.get("schema_version"))
        or raw.get("run_id") != path.parent.name
        or not isinstance(raw.get("target"), str)
    ):
        raise BuildError("Invalid saved run summary")
    return cast(dict[str, object], raw)


def known_run_ids(workspace: Path) -> frozenset[str]:
    """Identify run directories already present when waiting for a new run."""
    root = workspace.resolve()
    runs = safe_child(root, root / ".yakbox" / "runs")
    return (
        frozenset(path.name for path in runs.iterdir())
        if runs.is_dir()
        else frozenset()
    )


def read_run_progress(
    workspace: Path,
    target: str | None,
    *,
    run_id: str | None = None,
    exclude: frozenset[str] = frozenset(),
) -> RunProgress | None:
    """Read a named or recent run for a target, including unfinished runs."""
    root = workspace.resolve()
    runs = safe_child(root, root / ".yakbox" / "runs")
    if (
        run_id is not None
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id) is None
    ):
        raise BuildError("Expected a run ID")
    plans = (
        (safe_child(runs, runs / run_id / "plan.json"),)
        if run_id is not None
        else _recent_plans(root, runs)
    )
    for plan_path in plans:
        if plan_path.parent.name in exclude:
            continue
        try:
            plan = _read_plan(plan_path)
        except FileNotFoundError:
            continue  # Cleanup may have removed the run.
        plan_target = plan.get("target")
        if not isinstance(plan_target, str) or (
            target is not None and plan_target != target
        ):
            continue
        nodes = _plan_nodes(plan)
        return _journal_progress(root, plan_path, plan_target, nodes)
    return None


def _journal_progress(
    root: Path, plan_path: Path, target: str, nodes: tuple[NodeStatus, ...]
) -> RunProgress:
    run_id = plan_path.parent.name
    journal = safe_child(root, plan_path.with_name("journal.ndjson"))
    active = file_locked(journal)
    state, updated = _apply_events(nodes, _read_events(journal, run_id))
    if state in {"running", "waiting"} and not active and not file_locked(journal):
        state = "stopped"
    return RunProgress(run_id, target, state, updated)


def _recent_plans(root: Path, runs: Path) -> tuple[Path, ...]:
    candidates: list[tuple[int, str, Path]] = []
    for candidate in runs.glob("*/plan.json"):
        path = safe_child(root, candidate)
        journal = safe_child(root, path.with_name("journal.ndjson"))
        try:
            activity = journal.stat() if journal.exists() else path.stat()
        except FileNotFoundError:
            continue
        candidates.append((activity.st_mtime_ns, path.parent.name, path))
    return tuple(path for _, _, path in sorted(candidates, reverse=True))


def _read_plan(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_bytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise BuildError("Invalid saved build plan") from error
    if (
        not isinstance(raw, dict)
        or raw.get("$schema") != schema_uri("audiobook-plan")
        or not is_schema_version(raw.get("schema_version"))
    ):
        raise BuildError("Unsupported saved build plan")
    return cast(dict[str, object], raw)


def _plan_nodes(plan: dict[str, object]) -> tuple[NodeStatus, ...]:
    raw_nodes = plan.get("nodes")
    if not isinstance(raw_nodes, list):
        raise BuildError("Invalid saved build nodes")
    nodes = tuple(_node(value) for value in raw_nodes)
    ids = {node.id for node in nodes}
    if len(ids) != len(nodes):
        raise BuildError("Duplicate saved build node")
    execution = plan.get("execution")
    if execution is None:
        return nodes
    selected = execution.get("node_ids") if isinstance(execution, dict) else None
    if not isinstance(selected, list) or any(
        not isinstance(item, str) for item in selected
    ):
        raise BuildError("Invalid saved build execution selection")
    selected_ids = set(selected)
    if not selected_ids.issubset(ids) or len(selected_ids) != len(selected):
        raise BuildError("Invalid saved build execution selection")
    return tuple(node for node in nodes if node.id in selected_ids)


def _node(value: object) -> NodeStatus:
    if not isinstance(value, dict):
        raise BuildError("Invalid saved build node")
    identifier, chapter, stage = (
        value.get("id"),
        value.get("chapter_id"),
        value.get("stage"),
    )
    if (
        not isinstance(identifier, str)
        or not identifier
        or not isinstance(chapter, str)
        or not chapter
        or not isinstance(stage, str)
        or stage not in {item.value for item in BuildStage}
    ):
        raise BuildError("Invalid saved build node fields")
    return NodeStatus(identifier, chapter, cast(str, stage))


def _read_events(path: Path, run_id: str) -> tuple[dict[str, object], ...]:
    try:
        with path.open("rb") as stream:
            # Later appends belong to the next snapshot.
            content = stream.read(os.fstat(stream.fileno()).st_size)
    except FileNotFoundError:
        return ()
    result: list[dict[str, object]] = []
    # A final record without LF may still be in flight.
    for index, line in enumerate(content.split(b"\n")[:-1], start=1):
        try:
            raw = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            raise BuildError(f"Corrupt journal record {index}") from error
        _validate_event(raw, run_id, index)
        result.append(cast(dict[str, object], raw))
    return tuple(result)


def _apply_events(
    nodes: tuple[NodeStatus, ...], events: tuple[dict[str, object], ...]
) -> tuple[str, tuple[NodeStatus, ...]]:
    state = "waiting"
    states: dict[str, str] = {}
    ids = {node.id for node in nodes}
    for event in events:
        name = cast(str, event["event"])
        if name in {"run_started", "run_resumed"}:
            states.clear()
        if name in _RUN_EVENTS:
            state = _RUN_EVENTS[name]
        if name in _NODE_EVENTS:
            identifier = event.get("node_id")
            if not isinstance(identifier, str) or identifier not in ids:
                raise BuildError("Run journal references an unplanned node")
            states[identifier] = _NODE_EVENTS[name]
    return state, tuple(
        replace(node, state=states.get(node.id, "pending")) for node in nodes
    )


@dataclass(frozen=True, slots=True)
class SavedFailure:
    """Chapter and stage failure with source coordinates when available."""

    chapter_id: str
    stage: str
    source_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True, slots=True)
class SavedRetry:
    profile: str | None = None
    from_stage: BuildStage | None = None
    through_stage: BuildStage | None = None
    refresh: bool = False
    cache_only: bool = False
    memory_aware: bool = False
    media_jobs: int | None = None


def _saved_retry(plan: dict[str, object]) -> SavedRetry:
    profile = plan.get("profile")
    execution = plan.get("execution")
    flags = execution if isinstance(execution, dict) else {}
    stages = {
        stage.value: stage for stage in BuildStage if stage is not BuildStage.RELEASE
    }
    jobs = flags.get("media_jobs")
    return SavedRetry(
        profile if isinstance(profile, str) else None,
        stages.get(str(flags.get("from_stage"))),
        stages.get(str(flags.get("through_stage"))),
        flags.get("refresh") is True,
        flags.get("cache_only") is True,
        flags.get("memory_aware") is True,
        jobs if type(jobs) is int and jobs > 0 else None,
    )


def read_saved_failures(
    workspace: Path, run_id: str
) -> tuple[tuple[SavedFailure, ...], SavedRetry]:
    """Read the latest attempt's failures from its saved plan and journal."""
    directory = _saved_run_directory(workspace, run_id)
    try:
        plan = _read_plan(safe_child(directory, directory / "plan.json"))
    except FileNotFoundError:
        return (), SavedRetry()
    events = _read_events(safe_child(directory, directory / "journal.ndjson"), run_id)
    _, nodes = _apply_events(_plan_nodes(plan), events)
    failures = {node.id: node for node in nodes if node.state == "failed"}
    saved_nodes = cast(list[dict[str, object]], plan["nodes"])
    details = {
        str(event["node_id"]): event.get("error")
        for event in events
        if event["event"] == "node_failed" and event.get("node_id") in failures
    }
    result = tuple(
        _saved_failure(failures[node_id], raw.get("chunks"), details[node_id])
        for raw in saved_nodes
        if (node_id := str(raw["id"])) in details
    )
    return result, _saved_retry(plan)


def _saved_failure(node: NodeStatus, chunks: object, error: object) -> SavedFailure:
    fallback = SavedFailure(node.chapter, node.stage)
    if not isinstance(chunks, list) or not isinstance(error, str):
        return fallback
    match = re.match(rf"{re.escape(node.chapter)} chunk ([1-9][0-9]{{0,8}}) \(", error)
    if match is None or (index := int(match[1]) - 1) >= len(chunks):
        return fallback
    chunk = chunks[index]
    source = chunk.get("source") if isinstance(chunk, dict) else None
    if not isinstance(source, dict):
        return fallback
    path, first, last = (
        source.get("path"),
        source.get("start_line"),
        source.get("end_line"),
    )
    if (
        not isinstance(path, str)
        or type(first) is not int
        or type(last) is not int
        or not 1 <= first <= last
    ):
        return fallback
    return SavedFailure(node.chapter, node.stage, path, first, last)


@dataclass(frozen=True, slots=True)
class SavedTimings:
    """Elapsed build time and accumulated work by stage and chapter."""

    run_id: str
    wall_seconds: float
    stage_seconds: dict[str, float]
    chapter_seconds: dict[str, float]


def read_saved_timings(workspace: Path, run_id: str) -> SavedTimings | None:
    """Read timings from a completed attempt's existing performance report."""
    directory = _saved_run_directory(workspace, run_id)
    path = safe_child(directory, directory / "performance.json")
    try:
        raw = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise BuildError("Invalid saved performance report") from error
    if (
        not isinstance(raw, dict)
        or raw.get("$schema") != schema_uri("audiobook-performance")
        or not is_schema_version(raw.get("schema_version"))
        or raw.get("run_id") != run_id
    ):
        raise BuildError("Invalid saved performance report")
    stages = _timing_values(raw.get("stage_seconds"))
    chapters = (
        _timing_values(raw["chapter_seconds"])
        if "chapter_seconds" in raw
        else _legacy_chapter_timings(_timing_values(raw.get("node_seconds")))
    )
    wall = raw.get("wall_seconds")
    if not _valid_seconds(wall):
        raise BuildError("Invalid saved timing duration")
    return SavedTimings(run_id, float(cast(int | float, wall)), stages, chapters)


def _legacy_chapter_timings(nodes: dict[str, float]) -> dict[str, float]:
    chapters: dict[str, float] = {}
    for node, seconds in nodes.items():
        chapter, separator, _ = node.rpartition(":")
        if separator:
            chapters[chapter] = chapters.get(chapter, 0.0) + seconds
    return chapters


def _saved_run_directory(workspace: Path, run_id: str) -> Path:
    runs = safe_child(workspace, workspace / ".yakbox" / "runs")
    return safe_child(runs, runs / run_id)


def _timing_values(raw: object) -> dict[str, float]:
    if not isinstance(raw, dict) or any(
        not isinstance(key, str) or not _valid_seconds(value)
        for key, value in raw.items()
    ):
        raise BuildError("Invalid saved timing values")
    return {key: float(value) for key, value in raw.items()}


def _valid_seconds(value: object) -> bool:
    return (
        type(value) is int or type(value) is float
    ) and 0 <= value <= sys.float_info.max
