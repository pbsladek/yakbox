"""Draft an editable Drama 3 script from a verified chapter performance."""

from __future__ import annotations

import json
import os
import re
import subprocess
import wave
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from yakbox._files import safe_child, sha256_bytes
from yakbox.audiobook.assembly_manifest import (
    assembly_manifest_path,
    load_assembly_manifest,
)
from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.manifest import AudiobookManifest
from yakbox.audiobook.narration_review import Review, review_chapter, speech_joins
from yakbox.audiobook.planner import BuildStage, PlanNode, SpeechChunk
from yakbox.audiobook.sources import DIALOGUE_QUOTE_PATTERN
from yakbox.audiobook.tts_markdown import PerformancePassage, TtsMarkdown
from yakbox.errors import BackendUnavailableError, ValidationError, WorkerProtocolError
from yakbox.speech.models import Drama3Options
from yakbox.speech.native_whisper import NativeWhisper
from yakbox.speech.qwen_director_worker import DIRECTIONS, GAPS_MS, pickup_choices

_SHORT_REPLY_WORDS = 12
_ACTION = re.compile(
    r"\b(?:laughed|sighed|(?:gave|snorted|let out) a "
    r"(?:(?:small|short|quiet|dry|soft|deep) )?(?:laugh|sigh))\b",
    re.IGNORECASE,
)


def _point_cue(text: str) -> str | None:
    """Offer one cue only for an unambiguous, unquoted narrative action."""
    if "[" in text or re.search(
        r'["“”«»]|\b(?:never|not|almost|if|nearly)\b', text, re.I
    ):
        return None
    matches = list(_ACTION.finditer(text))
    if len(matches) != 1:
        return None
    action = matches[0]
    tag = "[laughs]" if "laugh" in action[0].lower() else "[sighs]"
    return f"{text[: action.end()]} {tag}{text[action.end() :]}"


@dataclass(frozen=True)
class Recording:
    path: Path
    spans: dict[str, tuple[float, float]]


def _recording(
    root: Path, timeline: Path, node: PlanNode, *, current: bool = False
) -> Recording:
    data = load_assembly_manifest(timeline, workspace=root)
    if current and data.get("synthesis_fingerprint") != node.fingerprint:
        raise ValidationError(
            "Rebuild the current chapter after changing its performance"
        )
    raw = safe_child(root, root / str(data["raw_audio"]))
    chunks = data.get("chunks")
    if data.get("chapter_id") != node.chapter_id or not isinstance(chunks, list):
        raise ValidationError("Expected a matching chapter assembly")
    try:
        with wave.open(str(raw)) as wav:
            rate, frames = wav.getframerate(), wav.getnframes()
    except (EOFError, wave.Error, OSError) as error:
        raise ValidationError("Cannot decode chapter WAV") from error
    if rate != data.get("sample_rate") or frames != data.get("total_frames"):
        raise ValidationError("Chapter timing does not match its audio")
    if len(chunks) != len(node.chunk_ids):
        raise ValidationError("Chapter chunk counts differ")
    spans = {}
    previous = 0
    for item, cid, text in zip(chunks, node.chunk_ids, node.chunks, strict=True):
        if (
            not isinstance(item, dict)
            or item.get("id") != cid
            or item.get("text_sha256") != sha256_bytes(text.encode())
        ):
            raise ValidationError("The recordings must match the planned passages")
        start, end = item.get("start_frame"), item.get("end_frame")
        if (
            type(start) is not int
            or type(end) is not int
            or not previous <= start < end <= frames
        ):
            raise ValidationError("Invalid chapter assembly timing")
        spans[cid] = (start / rate, end / rate)
        previous = end
    return Recording(raw, spans)


@dataclass(frozen=True)
class LocalDirector:
    python: Path
    model: Path

    def suggest(self, job: dict[str, object]) -> dict[str, str]:
        """Run the isolated Thinker with local weights and no provider access."""
        worker = Path(__file__).parents[1] / "speech" / "qwen_director_worker.py"
        if not (self.model / "config.json").is_file():
            raise ValidationError("Select a local Qwen2.5-Omni checkpoint directory")
        try:
            result = subprocess.run(  # noqa: S603 - explicit local interpreter and packaged worker
                [self.python.absolute(), "-I", worker, self.model.resolve()],
                input=json.dumps(job).encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=7200,
                check=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            )
        except OSError, subprocess.SubprocessError:
            raise BackendUnavailableError(
                "Qwen2.5-Omni failed. Check the interpreter, weights and memory."
            ) from None
        try:
            answers = json.loads(result.stdout)
        except ValueError, UnicodeError:
            raise WorkerProtocolError("Invalid director response") from None
        if not isinstance(answers, dict) or not all(
            isinstance(v, str) for v in answers.values()
        ):
            raise WorkerProtocolError("Expected one direction per passage")
        return cast(dict[str, str], answers)


def _suggestion(value: str) -> str:
    match = re.fullmatch(r"([B-PR-V])[.)]?", value.strip(), re.IGNORECASE)
    return DIRECTIONS[match[1].upper()] if match else ""


def _scene(
    parts: list[SpeechChunk],
    index: int,
    recordings: tuple[Recording, ...],
    *,
    cast_reading: bool,
) -> dict[str, object]:
    part = parts[index]

    def line(p: SpeechChunk) -> str:
        return f"{p.route.speaker}: {p.text}" if cast_reading else p.text

    scene: dict[str, object] = {
        "id": part.id,
        "text": part.text,
        "before": " ".join(line(p) for p in parts[max(0, index - 3) : index])[-1200:],
        "after": " ".join(line(p) for p in parts[index + 1 : index + 3])[:800],
        "times": [r.spans[part.id] for r in recordings],
    }
    if cast_reading:
        scene["speaker"] = part.route.speaker
        scene["attribution"] = " ".join(dict.fromkeys(c.text for c in part.contexts))[
            :400
        ]
    return scene


@dataclass(frozen=True)
class DirectionResult:
    directions: int
    gaps: int
    cues: int
    review: Review | None = None
    reference_review: Review | None = None


def _adjust(
    prior: PerformancePassage,
    value: str,
    focus: str,
    *,
    can_pause: bool,
    cued: str | None = None,
) -> PerformancePassage:
    answer = value.strip().upper()
    if (
        cued
        and focus != "pacing"
        and re.fullmatch("Q" if focus == "delivery" else "Q[0-4]", answer)
    ):
        prior = replace(prior, text=cued)
        answer = "A" + answer[1:]
    if answer.startswith(("C", "G")) and "?" not in prior.text:
        answer = "A" + answer[1:]
    if focus == "delivery":
        return replace(prior, direction=_suggestion(answer) or prior.direction)
    pattern = r"[A-PR-V][0-4]" if focus == "both" else r"[0-4]"
    if not re.fullmatch(pattern, answer):
        return prior
    direction = _suggestion(answer[:-1]) or prior.direction
    gap = (
        GAPS_MS.get(answer[-1], prior.gap_after_ms) if can_pause else prior.gap_after_ms
    )
    return replace(prior, direction=direction, gap_after_ms=gap)


def _recordings(
    root: Path,
    node: PlanNode,
    *,
    target: str,
    current_assembly: Path | None,
    reference: AudiobookManifest | None,
    reference_target: str,
) -> tuple[Recording, ...]:
    current = _recording(
        root,
        current_assembly
        or assembly_manifest_path(root, target=target, chapter_id=node.chapter_id),
        node,
        current=True,
    )
    if reference is None:
        if reference_target != "default":
            raise ValidationError("--reference-target requires --reference-manifest")
        return (current,)
    timeline = assembly_manifest_path(
        reference.root, target=reference_target, chapter_id=node.chapter_id
    )
    return _recording(reference.root, timeline, node), current


def _dialogue(part: SpeechChunk) -> bool:
    return part.route.speaker not in (None, "narrator")


def _rhythm(left: SpeechChunk, right: SpeechChunk) -> str:
    """Pick a neutral beat when a supposedly exceptional hold repeats."""
    dialogue = [
        _dialogue(p) or bool(DIALOGUE_QUOTE_PATTERN.search(p.text))
        for p in (left, right)
    ]
    if (
        all(dialogue)
        and len(left.text.split()) <= _SHORT_REPLY_WORDS
        and len(right.text.split()) <= _SHORT_REPLY_WORDS
    ):
        return "1"
    return "2" if any(dialogue) else "3"


def _decision(flags: tuple[str, ...], focus: str) -> str:
    gap = focus != "delivery" and {"short_gap", "long_gap"}.intersection(flags)
    acting = focus != "pacing" and pickup_choices(flags) != "A"
    if gap:
        return "both" if acting else "pacing"
    return "delivery" if acting else ""


def _pickup_answer(value: str, flags: tuple[str, ...], focus: str) -> str:
    """Constrain pickups to the requested decision and restore the script format."""
    decision = _decision(flags, focus)
    answer = value.strip().upper()
    if not answer or not decision:
        return ""
    if decision != "pacing" and answer[0] not in (*pickup_choices(flags), "Q"):
        return ""
    if focus == "both" and decision == "delivery":
        return answer + "0"
    if focus == "both" and decision == "pacing":
        return "A" + answer
    return answer


def _space_holds(
    parts: list[SpeechChunk], answers: dict[str, str], *, focus: str
) -> dict[str, str]:
    if focus == "delivery":
        return answers
    hold = re.compile(r"[A-V]4" if focus == "both" else "4")
    holds = {
        i
        for i, part in enumerate(parts[:-1])
        if hold.fullmatch(answers.get(part.id, "").strip().upper())
    }
    spaced = answers.copy()
    for i in sorted(holds):
        if i - 1 in holds or i + 1 in holds:
            part = parts[i]
            beat = _rhythm(part, parts[i + 1])
            spaced[part.id] = answers[part.id].strip()[:-1] + beat
    return spaced


def _scenes(
    parts: list[SpeechChunk],
    recordings: tuple[Recording, ...],
    *,
    chapter: str,
    previous: Mapping[tuple[str, str], PerformancePassage],
    protected: set[str],
    point_cues: bool,
    review: Review | None,
    only_flagged: bool,
    focus: str,
    settings: Mapping[str, Drama3Options],
) -> tuple[list[dict[str, object]], dict[str, str]]:
    candidates: dict[str, str] = {}
    passages = []
    cast_reading = any(_dialogue(p) for p in parts)
    for i, part in enumerate(parts):
        if part.id in protected or (
            only_flagged and review and not review.readings[part.id].selected
        ):
            continue
        scene = _scene(parts, i, recordings, cast_reading=cast_reading)
        current = previous.get((chapter, part.id), PerformancePassage(part.text))
        scene["direction"] = current.direction or settings[part.id].direction
        if review:
            reading = review.readings[part.id]
            if only_flagged:
                decision = _decision(reading.flags, focus)
                if not decision:
                    continue
                scene["decision"] = decision
            scene["pickup"] = only_flagged
            scene["flags"] = reading.flags
            scene["wpm"] = reading.words_per_minute
            scene["gap_ms"] = reading.gap_ms
        if point_cues and not _dialogue(part) and (cued := _point_cue(current.text)):
            scene["point_cue"] = "[laughs]" if "[laughs]" in cued else "[sighs]"
            candidates[part.id] = cued
        passages.append(scene)
    return passages, candidates


def _destination(manifest: AudiobookManifest, out: Path) -> Path:
    destination = safe_child(manifest.root, manifest.root / out)
    if (
        not destination.name.endswith(".tts.md")
        or destination.exists()
        or any(destination.is_relative_to(t.output_root) for t in manifest.targets)
    ):
        raise ValidationError("Select a new .tts.md path outside build outputs")
    return destination


@dataclass(frozen=True)
class _Performance:
    node: PlanNode
    parts: list[SpeechChunk]
    settings: dict[str, Drama3Options]
    previous: dict[tuple[str, str], PerformancePassage]


def _performance(
    manifest: AudiobookManifest, target: str, chapter: str, keep: tuple[str, ...]
) -> _Performance:
    prepared = prepare_build(manifest, target_name=target, chapter_selector=chapter)
    nodes = [n for n in prepared.nodes if n.stage is BuildStage.SYNTHESIZE]
    if len(nodes) != 1:
        raise ValidationError("Select exactly one chapter to direct")
    node = nodes[0]
    parts = [p for p in node.iter_parts() if isinstance(p, SpeechChunk)]
    if not parts:
        raise ValidationError("Select a Drama 3 chapter with speech")
    if set(keep).difference(p.id for p in parts):
        raise ValidationError("Unknown protected chunk in this chapter")
    settings = {}
    scripts: dict[Path, TtsMarkdown] = {}
    primary = manifest.profile(prepared.plan.profile)
    if primary.tts_markdown:
        scripts[primary.tts_markdown.path] = primary.tts_markdown
    for part in parts:
        profile = manifest.profile(part.route.profile or primary.name)
        if not isinstance(profile.options, Drama3Options):
            raise ValidationError("Select a Drama 3 chapter for direction")
        settings[part.id] = profile.options
        if edition := profile.tts_markdown:
            scripts[edition.path] = edition
    return _Performance(node, parts, settings, _merge_scripts(scripts))


def _merge_scripts(
    scripts: dict[Path, TtsMarkdown],
) -> dict[tuple[str, str], PerformancePassage]:
    previous: dict[tuple[str, str], PerformancePassage] = {}
    for script in scripts.values():
        for key, passage in script.passages.items():
            if previous.setdefault(key, passage) != passage:
                raise ValidationError(
                    "Conflicting passages in cast performance scripts"
                )
    return previous


def _review(
    manifest: AudiobookManifest,
    node: PlanNode,
    whisper: NativeWhisper | None,
    recording: Recording,
    protected: set[str],
) -> Review | None:
    if whisper is None:
        return None
    return review_chapter(
        manifest,
        node,
        whisper,
        audio=recording.path,
        spans=recording.spans,
        protected=protected,
    )


def direct_chapter(
    manifest: AudiobookManifest,
    reference: AudiobookManifest | None,
    director: LocalDirector | None,
    *,
    target: str,
    chapter: str,
    reference_target: str,
    current_assembly: Path | None,
    brief: str,
    keep: tuple[str, ...],
    out: Path | None,
    focus: str = "delivery",
    point_cues: bool = False,
    whisper: NativeWhisper | None = None,
    only_flagged: bool = False,
) -> DirectionResult:
    """Generate one new script, preserving existing cues and protected readings."""
    if (only_flagged or director is None) and whisper is None:
        raise ValidationError("Select --whisper-bin and --whisper-model for review")
    if (director is None) != (out is None):
        raise ValidationError("Direction requires a new .tts.md output")
    destination = _destination(manifest, out) if out else None
    performance = _performance(manifest, target, chapter, keep)
    node, parts = performance.node, performance.parts
    if focus not in {"delivery", "pacing", "both"}:
        raise ValidationError("Unknown direction focus")
    if point_cues and focus == "pacing":
        raise ValidationError("Point cues require delivery or both")
    recordings = _recordings(
        manifest.root,
        node,
        target=target,
        current_assembly=current_assembly,
        reference=reference,
        reference_target=reference_target,
    )
    previous = performance.previous
    protected = set(keep) | {
        cid
        for (anchor, cid), entry in previous.items()
        if anchor == node.chapter_id and entry.keep
    }
    protected.update(p.id for p in parts if p.repair)
    review = _review(manifest, node, whisper, recordings[-1], protected)
    if director is None or destination is None:
        baseline = (
            _review(manifest, node, whisper, recordings[0], protected)
            if reference
            else None
        )
        return DirectionResult(0, 0, 0, review, baseline)
    passages, candidates = _scenes(
        parts,
        recordings,
        chapter=node.chapter_id,
        previous=previous,
        protected=protected,
        point_cues=point_cues,
        review=review,
        only_flagged=only_flagged,
        focus=focus,
        settings=performance.settings,
    )
    answers = (
        director.suggest(
            {
                "brief": brief,
                "focus": focus,
                "recordings": [str(r.path) for r in recordings],
                "passages": passages,
            }
        )
        if passages
        else {}
    )
    if answers.keys() != {p["id"] for p in passages}:
        raise WorkerProtocolError("Director returned mismatched chapter passages")
    if only_flagged and review:
        answers = {
            cid: _pickup_answer(value, review.readings[cid].flags, focus)
            for cid, value in answers.items()
        }
    answers = _space_holds(
        parts,
        {
            cid: value
            for cid, value in answers.items()
            if cid in candidates or not value.strip().upper().startswith("Q")
        },
        focus=focus,
    )
    entries = {
        key: entry for key, entry in previous.items() if key[0] != node.chapter_id
    }
    joins = speech_joins(node)
    directions = gaps = cues = 0
    for part in parts:
        key = (node.chapter_id, part.id)
        prior = previous.get(key, PerformancePassage(part.text))
        adjusted = _adjust(
            prior,
            answers.get(part.id, ""),
            focus,
            can_pause=part.id in joins,
            cued=candidates.get(part.id),
        )
        entries[key] = adjusted
        directions += adjusted.direction != prior.direction
        gaps += adjusted.gap_after_ms != prior.gap_after_ms
        cues += adjusted.text != prior.text
    edition = TtsMarkdown(destination, entries)
    for part in parts:
        edition.render(
            node.chapter_id, part.id, part.text, drama=performance.settings[part.id]
        )
    edition.write()
    return DirectionResult(directions, gaps, cues, review)
