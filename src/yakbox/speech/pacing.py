"""Resolve total speech gaps against the PCM already present in each take."""

from __future__ import annotations

import struct
import wave
from dataclasses import replace

from yakbox.errors import ArtifactError
from yakbox.speech.waves import WavJoinPart

_SAMPLE_WIDTH = 2
_PEAK_LIMIT = 384
_RMS_LIMIT = 96


def _quiet_edge(part: WavJoinPart, *, leading: bool) -> tuple[int, int] | None:
    """Count quiet 10 ms windows up to three seconds, requiring audible speech."""
    try:
        with wave.open(str(part.path), "rb") as source:
            if source.getnchannels() != 1 or source.getsampwidth() != _SAMPLE_WIDTH:
                return None
            rate = source.getframerate()
            width = max(1, rate // 100)
            count = min(source.getnframes() // width, 300)
            if not leading:
                source.setpos(source.getnframes() - width * count)
            data = source.readframes(width * count)
    except OSError, EOFError, wave.Error:
        raise ArtifactError("Cannot measure speech edges") from None
    if len(data) != 2 * width * count:
        raise ArtifactError("Truncated speech edge")
    quiet = _quiet_frames(data, width, count, leading=leading)
    return (rate, quiet) if quiet is not None else None


def _quiet_frames(data: bytes, width: int, count: int, *, leading: bool) -> int | None:
    window = struct.Struct(f"<{width}h")
    for index in range(count):
        offset = index if leading else count - index - 1
        samples = window.unpack_from(data, offset * window.size)
        # Require both low peak and low RMS. Stop at a breath or consonant.
        if (
            max(map(abs, samples)) >= _PEAK_LIMIT
            or sum(s * s for s in samples) >= _RMS_LIMIT**2 * width
        ):
            return index * width
    return None


def speech_bounds(
    source: wave.Wave_read, start: float, end: float
) -> tuple[float, float] | None:
    """Measure the audible span on the same grid as the gap editor."""
    rate = source.getframerate()
    width = max(1, rate // 100)
    first, last = round(start * rate), round(end * rate)
    count = min((last - first) // width, 300)
    edges = []
    for leading in (True, False):
        source.setpos(first if leading else last - count * width)
        data = source.readframes(count * width)
        if len(data) != _SAMPLE_WIDTH * width * count:
            raise ArtifactError("Truncated speech edge")
        quiet = _quiet_frames(data, width, count, leading=leading)
        if quiet is None:
            return None
        edges.append(quiet / rate)
    return start + edges[0], end - edges[1]


def _fit(
    left: WavJoinPart, right: WavJoinPart, milliseconds: int
) -> tuple[WavJoinPart, WavJoinPart]:
    tail = _quiet_edge(left, leading=False)
    head = _quiet_edge(right, leading=True)
    if tail is None or head is None or tail[0] != head[0]:
        return left, right
    rate, trailing = tail
    leading = head[1]
    needed = milliseconds * rate // 1000 - trailing - leading
    # Leave release and onset margins even if that exceeds the requested gap.
    cut_tail = min(max(0, -needed), max(0, trailing - rate * 150 // 1000))
    cut_head = min(max(0, -needed - cut_tail), max(0, leading - rate * 90 // 1000))
    return (
        replace(
            left,
            pause_after_ms=max(0, round(needed * 1000 / rate)),
            trim_end_frames=cut_tail,
        ),
        replace(right, trim_start_frames=cut_head),
    )


def pace_joins(
    parts: tuple[WavJoinPart, ...], gaps: tuple[int | None, ...]
) -> tuple[WavJoinPart, ...]:
    """Apply opt-in gap targets without modifying cached audio or explicit pauses."""
    resolved = list(parts)
    for i, (part, gap) in enumerate(zip(parts, gaps, strict=True)):
        if gap is None or part.explicit_pause or i + 1 == len(parts):
            continue
        if not parts[i + 1].explicit_pause:
            resolved[i], resolved[i + 1] = _fit(resolved[i], resolved[i + 1], gap)
    return tuple(resolved)
