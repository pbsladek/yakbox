"""Resolve manuscript audio markers against the chapter's current speech plan."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path

from yakbox.audio.cast_levels import cast_level_trims
from yakbox.audio.cues import (
    MAX_AUDIO_CUES_PER_CHAPTER,
    AudioInsertion,
    PlacedCue,
    mix_chapter_cues,
)
from yakbox.audio.voice_mix import (
    NEUTRAL_VOICE_MIX,
    VoiceMix,
    VoiceSpan,
    render_voice_mix,
)
from yakbox.audiobook.manifest import AudiobookManifest, BuildTarget
from yakbox.audiobook.sources import AudioCueMarker, Chapter, SourceLocation
from yakbox.errors import ArtifactError, ValidationError


def chapter_cue_identity(
    manifest: AudiobookManifest, chapter: Chapter, sources: tuple[SourceLocation, ...]
) -> tuple[str, ...]:
    if len(chapter.audio_cues) > MAX_AUDIO_CUES_PER_CHAPTER:
        raise ValidationError(f"Too many audio cues in {chapter.id}")
    values = []
    for marker in chapter.audio_cues:
        cue = manifest.audio_cue(marker.name)
        values.append(
            json.dumps(
                (
                    cue.sha256,
                    cue.mode,
                    cue.gain_db,
                    cue.fade_in_ms,
                    cue.fade_out_ms,
                    _cue_boundary(marker, sources),
                )
            )
        )
    return ("chapter-audio-cues-v3", *values) if values else ()


@dataclass(frozen=True, slots=True)
class ChapterVoiceMix:
    controls: tuple[tuple[int, VoiceMix], ...]
    stereo: bool
    cast: tuple[str | None, ...] = ()

    @property
    def active(self) -> bool:
        return bool(self.controls or self.cast) or self.stereo

    def identity(self) -> tuple[str, ...]:
        if not self.active:
            return ()
        return (
            "chapter-voice-mix-v2",
            str(self.stereo),
            *(("cast-levels-v2", json.dumps(self.cast)) if self.cast else ()),
            *(
                json.dumps((index, asdict(mix)), sort_keys=True)
                for index, mix in self.controls
            ),
        )

    def spans(
        self, source: Path, endpoints: tuple[tuple[int, int], ...]
    ) -> tuple[VoiceSpan, ...]:
        controls = dict(self.controls)
        if self.cast:
            for index, trim in cast_level_trims(source, endpoints, self.cast).items():
                mix = controls.get(index, NEUTRAL_VOICE_MIX)
                controls[index] = replace(
                    mix, gain_db=max(-24.0, min(24.0, mix.gain_db + trim))
                )
        return tuple(
            VoiceSpan(*endpoints[i], mix) for i, mix in sorted(controls.items())
        )


def chapter_voice_mix(
    manifest: AudiobookManifest, target: BuildTarget, speakers: tuple[str | None, ...]
) -> ChapterVoiceMix:
    mixes = {
        role.name: role.mix
        for role in manifest.characters
        if (not target.single_voice or role.name == "narrator")
        and role.mix != NEUTRAL_VOICE_MIX
    }
    return ChapterVoiceMix(
        tuple(
            (index, mixes[speaker])
            for index, speaker in enumerate(speakers)
            if speaker in mixes
        ),
        stereo=any(mix.pan != 0 for mix in mixes.values()),
        cast=speakers
        if target.match_cast_levels
        and not target.single_voice
        and "narrator" in speakers
        and any(s not in (None, "narrator") for s in speakers)
        else (),
    )


@dataclass(frozen=True, slots=True)
class MixedChapter:
    path: Path
    insertions: tuple[AudioInsertion, ...] = ()


def mix_planned_chapter(
    manifest: AudiobookManifest,
    chapter: Chapter,
    source: Path,
    staging: Path,
    *,
    timeline: dict[str, object],
    fingerprint: str,
    sources: tuple[SourceLocation, ...],
    voice_mix: ChapterVoiceMix,
) -> MixedChapter:
    frames, endpoints = _timeline_frames(timeline, fingerprint, len(sources))
    if voice_mix.active:
        mixed_voices = staging / "voices.wav"
        spans = voice_mix.spans(source, endpoints)
        render_voice_mix(source, mixed_voices, spans, stereo=voice_mix.stereo)
        source = mixed_voices
    if not chapter.audio_cues:
        return MixedChapter(source)
    mixed_cues = staging / "mixed.wav"
    cues = tuple(
        PlacedCue(
            manifest.audio_cue(marker.name), frames[_cue_boundary(marker, sources)]
        )
        for marker in chapter.audio_cues
    )
    insertions = mix_chapter_cues(source, mixed_cues, cues, content_end=frames[-1])
    return MixedChapter(mixed_cues, insertions)


def _cue_boundary(marker: AudioCueMarker, sources: tuple[SourceLocation, ...]) -> int:
    return next(
        (
            index
            for index, source in enumerate(sources)
            if source.start_line > marker.source.start_line
        ),
        len(sources),
    )


def _timeline_frames(
    timeline: dict[str, object], fingerprint: str, expected_count: int
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    chunks, total = timeline.get("chunks"), timeline.get("total_frames")
    if (
        timeline.get("synthesis_fingerprint") != fingerprint
        or not isinstance(chunks, list)
        or not chunks
        or len(chunks) != expected_count
        or type(total) is not int
    ):
        raise ArtifactError(
            "Audio mixing requires the current chapter assembly timeline"
        )
    regions = tuple(_chunk_frames(chunk, total) for chunk in chunks)
    if any(left[1] > right[0] for left, right in pairwise(regions)):
        raise ArtifactError("Chapter assembly has invalid mix timing")
    return (*(start for start, _ in regions), regions[-1][1]), regions


def _chunk_frames(chunk: object, total: int) -> tuple[int, int]:
    if not isinstance(chunk, dict):
        raise ArtifactError("Chapter assembly has invalid mix timing")
    start, end = chunk.get("start_frame"), chunk.get("end_frame")
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= total:
        raise ArtifactError("Chapter assembly has invalid mix timing")
    return start, end
