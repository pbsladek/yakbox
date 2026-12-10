"""Estimate pending build time from comparable, successful local runs."""

from __future__ import annotations

import json
import math
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from yakbox._files import sha256_bytes
from yakbox.contracts import is_schema_version, is_string_dict, schema_uri
from yakbox.fingerprints import backend_fingerprint, media_tool_fingerprint

if TYPE_CHECKING:
    from yakbox.audiobook.manifest import BackendProfile

_RECENT_RUNS = 64
_MATCHING_RUNS = 12
_MIN_CHAPTER_CHARACTERS = 200
_SECONDS_PER_MINUTE = 60


@dataclass(frozen=True, slots=True)
class BuildTimeEstimate:
    lower_seconds: float | None
    upper_seconds: float | None
    sample_runs: int
    missing_stages: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "missing_stages": list(self.missing_stages)}

    def summary(self) -> str:
        if self.upper_seconds is None or self.lower_seconds is None:
            stages = ", ".join(self.missing_stages)
            return f"ETA unavailable (no timing history for {stages})"
        if self.upper_seconds == 0:
            return "ETA 0s of rendering"
        return f"ETA {_duration(self.lower_seconds)} to {_duration(self.upper_seconds)}"


def _duration(seconds: float) -> str:
    if seconds < _SECONDS_PER_MINUTE:
        return f"{math.ceil(seconds)}s"
    minutes = math.ceil(seconds / _SECONDS_PER_MINUTE)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02}m" if hours else f"{minutes}m"


@dataclass(frozen=True, slots=True)
class TimedWork:
    chapter: str
    stage: str
    characters: int
    new_chunks: int = 0

    @property
    def kind(self) -> str:
        if self.stage == "synthesize":
            return "speech generation" if self.new_chunks else "cached speech assembly"
        return self.stage

    @property
    def units(self) -> int:
        if self.stage == "synthesize" and self.new_chunks:
            return self.new_chunks
        return max(_MIN_CHAPTER_CHARACTERS, self.characters)


def timing_fingerprint(profile: BackendProfile) -> str:
    """Bind new history to the selected runtime and device family."""
    fields = (
        platform.system(),
        platform.machine(),
        backend_fingerprint(profile),
        *(
            getattr(profile.options, key, None)
            for key in ("device", "variant", "model_fingerprint")
        ),
        media_tool_fingerprint(),
    )
    return sha256_bytes(json.dumps(fields).encode())


def estimate_build_time(
    workspace: Path,
    target: str,
    profile: str,
    timing_key: str,
    work: tuple[TimedWork, ...],
) -> BuildTimeEstimate:
    """Estimate execution time using per-stage samples scaled to pending work."""
    if not work:
        return BuildTimeEstimate(0.0, 0.0, 0)
    samples = _sample_runs(workspace, target, profile, timing_key)
    totals: dict[str, int] = defaultdict(int)
    for item in work:
        totals[item.kind] += item.units
    missing = tuple(sorted(set(totals) - samples.keys()))
    used = {run for kind in totals for run, _ in samples.get(kind, ())}
    if missing:
        return BuildTimeEstimate(None, None, len(used), missing)
    lower = upper = 0.0
    for kind, units in totals.items():
        rates = [rate for _, rate in samples[kind]]
        middle = median(rates)
        lower += units * min(*rates, middle * 0.75)
        upper += units * max(*rates, middle * 1.35)
    return BuildTimeEstimate(lower, upper, len(used))


def _sample_runs(
    workspace: Path, target: str, profile: str, timing_key: str
) -> dict[str, list[tuple[str, float]]]:
    root = workspace / ".yakbox" / "runs"
    if root.resolve() != root or not root.is_dir():
        return {}
    collected: dict[str, list[tuple[str, float]]] = defaultdict(list)
    matches = 0
    try:
        directories = sorted(root.iterdir(), reverse=True)[:_RECENT_RUNS]
    except OSError:
        return {}
    for directory in directories:
        if directory.is_symlink() or not directory.is_dir():
            continue
        plan = _matching_plan(directory, target, profile, timing_key)
        if plan is None:
            continue
        evidence = _sample_work(
            plan, _report(directory, "performance", "audiobook-performance")
        )
        if not evidence:
            continue
        for kind, rate in evidence:
            collected[kind].append((directory.name, rate))
        matches += 1
        if matches >= _MATCHING_RUNS:
            break
    return collected


def _matching_plan(
    directory: Path, target: str, profile: str, timing_key: str
) -> dict[str, object] | None:
    run = _report(directory, "run", "audiobook-run")
    if (
        not run
        or run.get("target") != target
        or run.get("status") != "complete"
        or run.get("resumed")
    ):
        return None
    plan = _report(directory, "plan", "audiobook-plan")
    if plan and (
        plan.get("profile") == profile
        and plan.get("fingerprint") == run.get("plan_fingerprint")
        and plan.get("timing_fingerprint", timing_key) == timing_key
    ):
        return plan
    return None


def _report(directory: Path, name: str, schema: str) -> dict[str, object] | None:
    path = directory / f"{name}.json"
    if path.is_symlink():
        return None
    try:
        raw = json.loads(path.read_bytes())
    except OSError, ValueError:
        return None
    if (
        is_string_dict(raw)
        and raw.get("$schema") == schema_uri(schema)
        and is_schema_version(raw.get("schema_version"))
    ):
        return raw
    return None


def _sample_work(
    plan: dict[str, object], performance: dict[str, object] | None
) -> tuple[tuple[str, float], ...]:
    durations = performance.get("node_seconds") if performance is not None else None
    preflight = plan.get("preflight")
    nodes = plan.get("nodes")
    if (
        not isinstance(durations, dict)
        or not isinstance(preflight, dict)
        or not isinstance(nodes, list)
    ):
        return ()
    chapters = preflight.get("chapter_work")
    if not isinstance(chapters, list):
        return ()
    counts = {
        node["chapter_id"]: _saved_characters(node.get("chunks"))
        for node in nodes
        if isinstance(node, dict)
        and node.get("stage") == "synthesize"
        and isinstance(node.get("chapter_id"), str)
    }
    return tuple(
        sample
        for chapter in chapters
        for sample in _chapter_samples(chapter, durations, counts)
    )


def _chapter_samples(
    chapter: object, durations: dict[str, object], counts: dict[str, int]
) -> tuple[tuple[str, float], ...]:
    if not isinstance(chapter, dict):
        return ()
    identity, stages, chunk_count = (
        chapter.get("chapter_id"),
        chapter.get("pending_stages"),
        chapter.get("chunks_to_generate"),
    )
    if (
        not isinstance(identity, str)
        or not isinstance(stages, list)
        or type(chunk_count) is not int
    ):
        return ()
    rates = []
    for stage in stages:
        if not isinstance(stage, str):
            continue
        seconds = _known_duration(durations.get(f"{identity}:{stage}"))
        if seconds is not None:
            work = TimedWork(identity, stage, counts.get(identity, 0), chunk_count)
            rates.append((work.kind, seconds / work.units))
    return tuple(rates)


def _known_duration(value: object) -> float | None:
    if not isinstance(value, float | int) or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if seconds > 0 and math.isfinite(seconds) else None


def _saved_characters(chunks: object) -> int:
    if not isinstance(chunks, list):
        return 0
    return sum(
        count
        for item in chunks
        if isinstance(item, dict)
        and type(count := item.get("characters")) is int
        and count > 0
        and item.get("boundary") != "explicit_pause"
    )
