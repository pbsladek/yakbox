"""Turn local recognition and acoustic evidence into direction notes."""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from yakbox._files import safe_child
from yakbox.audiobook.manifest import AudiobookManifest
from yakbox.audiobook.planner import PlanNode, SpeechChunk
from yakbox.audiobook.stages import chapter_token_aliases
from yakbox.speech.alignment import lexical_tokens
from yakbox.speech.drama3_edges import edge_issue
from yakbox.speech.native_whisper import Clip, Differences, NativeWhisper
from yakbox.speech.pacing import speech_bounds

_MIN_WORDS = 10
_FAST = 195
_SLOW = 105
_SHORT_GAP = 240
_LONG_GAP = 1050


@dataclass(frozen=True)
class Reading:
    start_seconds: float
    differences: Differences
    words_per_minute: int | None
    gap_ms: int | None
    flags: tuple[str, ...]
    protected: bool

    @property
    def selected(self) -> bool:
        return bool(self.flags) and not self.protected


@dataclass(frozen=True)
class Review:
    readings: dict[str, Reading]
    cached: int

    @property
    def differences(self) -> int:
        return sum(r.differences.total for r in self.readings.values())

    def summary(self) -> dict[str, object]:
        return {
            "reviewed": len(self.readings),
            "cached": self.cached,
            "differences": self.differences,
            "selected": sum(r.selected for r in self.readings.values()),
            "passages": [
                {"id": cid, **asdict(r)}
                for cid, r in self.readings.items()
                if r.flags or r.differences.total
            ],
        }


def speech_joins(node: PlanNode) -> dict[str, str]:
    return {
        left.id: right.id
        for left, right in pairwise(node.iter_parts())
        if isinstance(left, SpeechChunk)
        and isinstance(right, SpeechChunk)
        and left.boundary in {"sentence", "paragraph"}
    }


def _flags(
    diff: Differences, tempo: int | None, gap: int | None, *, short_reply: bool = False
) -> tuple[str, ...]:
    issues = []
    if diff.missing:
        issues.append("possible_omission")
    if diff.extra:
        issues.append("possible_insertion")
    if diff.changed > 1:
        issues.append("multiple_substitutions")
    elif diff.changed and short_reply:
        issues.append("short_reply_substitution")
    if tempo is not None:
        if tempo > _FAST:
            issues.append("fast_reading")
        elif tempo < _SLOW:
            issues.append("slow_reading")
    if gap is not None and not _SHORT_GAP <= gap <= _LONG_GAP:
        issues.append("long_gap" if gap > _LONG_GAP else "short_gap")
    return tuple(issues)


def _tempo(clip: Clip, span: tuple[float, float] | None, language: str) -> int | None:
    words = len(lexical_tokens(clip.text))
    if not span or words < _MIN_WORDS or language.lower().partition("-")[0] != "en":
        return None
    return round(words * 60 / (span[1] - span[0]))


def review_chapter(
    manifest: AudiobookManifest,
    node: PlanNode,
    whisper: NativeWhisper,
    *,
    audio: Path,
    spans: dict[str, tuple[float, float]],
    protected: set[str],
) -> Review:
    parts = [p for p in node.iter_parts() if isinstance(p, SpeechChunk)]
    clips = [Clip(p.id, p.text, *spans[p.id]) for p in parts]
    language = manifest.book.language
    evidence = whisper.review(
        audio,
        clips,
        cache_root=(
            safe_child(
                manifest.root, manifest.whisper_qa.cache_directory / "native-review-v1"
            )
            if manifest.whisper_qa.cache_enabled
            else None
        ),
        language=language,
        aliases=chapter_token_aliases(manifest),
    )
    joins = speech_joins(node)
    with wave.open(str(audio)) as source:
        bounds = {c.id: speech_bounds(source, c.start, c.end) for c in clips}
        rate = source.getframerate()
        issues = {
            c.id: edge_issue(
                source, start=round(c.start * rate), end=round(c.end * rate)
            )
            for c in clips
        }
    readings = {}
    for clip, part in zip(clips, parts, strict=True):
        span = bounds[clip.id]
        following = bounds.get(joins.get(clip.id, ""))
        gap = round(1000 * (following[0] - span[1])) if span and following else None
        tempo = _tempo(clip, span, language)
        diff = evidence.differences[clip.id]
        readings[clip.id] = Reading(
            round(clip.start, 3),
            diff,
            tempo,
            gap,
            _flags(
                diff,
                tempo,
                gap,
                short_reply=part.route.speaker not in (None, "narrator")
                and len(lexical_tokens(clip.text))
                <= manifest.dialogue.short_utterance_words,
            )
            + ((issue,) if (issue := issues[clip.id]) else ()),
            clip.id in protected,
        )
    return Review(readings, evidence.cached)
