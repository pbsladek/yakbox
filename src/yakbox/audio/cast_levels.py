"""Match dialogue to the recorded narrator without compressing individual words."""

from __future__ import annotations

import math
import wave
from collections import defaultdict
from operator import mul
from pathlib import Path
from statistics import median

from yakbox.audio.pcm import decode_pcm
from yakbox.errors import ArtifactError

_WINDOW_MS = 20
_MIN_ACTIVE_WINDOWS = 5
_GATE_DB = -45
_MAX_TRIM_DB = 10.0
_LINE_CORRECTION = 0.65
_NARRATOR_TOLERANCE_DB = 2.0
_MAX_NARRATOR_TRIM_DB = 3.5


def _active_level(reader: wave.Wave_read, start: int, end: int) -> float | None:
    """Measure the upper middle of active speech, excluding quiet edges."""
    if not 0 <= start < end <= reader.getnframes():
        raise ArtifactError("Invalid speech span for cast level matching")
    reader.setpos(start)
    width, channels = reader.getsampwidth(), reader.getnchannels()
    full_scale = 1 << (width * 8 - 1)
    window = max(1, reader.getframerate() * _WINDOW_MS // 1000)
    gate = full_scale**2 * 10 ** (_GATE_DB / 10)
    powers = []
    for _ in range((end - start) // window):
        data = reader.readframes(window)
        if len(data) != window * width * channels:
            raise ArtifactError("Incomplete speech span for cast level matching")
        samples = decode_pcm(data, width)
        power = sum(map(mul, samples, samples, strict=True)) / len(samples)
        if power >= gate:
            powers.append(power)
    if len(powers) < _MIN_ACTIVE_WINDOWS:
        return None
    powers.sort()
    return 10 * math.log10(powers[len(powers) * 3 // 5] / full_scale**2)


def cast_level_trims(
    source: Path,
    endpoints: tuple[tuple[int, int], ...],
    speakers: tuple[str | None, ...],
) -> dict[int, float]:
    """Use one gain per turn, retaining part of each actor's dynamic range."""
    if len(endpoints) != len(speakers):
        raise ArtifactError("Cast does not match the chapter timeline")
    levels: dict[str, dict[int, float]] = defaultdict(dict)
    try:
        with wave.open(str(source), "rb") as reader:
            for i, speaker in enumerate(speakers):
                if speaker and (db := _active_level(reader, *endpoints[i])) is not None:
                    levels[speaker][i] = db
    except (OSError, EOFError, wave.Error) as error:
        raise ArtifactError("Cannot measure cast levels in chapter WAV") from error
    narration = levels.pop("narrator", None)
    if not narration or not levels:
        return {}
    anchor = median(narration.values())
    trims: dict[int, float] = {}
    # Short narrative interjections can jump in level between dialogue turns.
    # Keep the narrator's normal variation and ease only the excess.
    for i, level in narration.items():
        excess = abs(anchor - level) - _NARRATOR_TOLERANCE_DB
        if excess > 0:
            correction = min(_MAX_NARRATOR_TRIM_DB, _LINE_CORRECTION * excess)
            trims[i] = round(math.copysign(correction, anchor - level), 2)
    for turns in levels.values():
        center = median(turns.values())
        for i, level in turns.items():
            gain = anchor - center + _LINE_CORRECTION * (center - level)
            trims[i] = round(max(-_MAX_TRIM_DB, min(_MAX_TRIM_DB, gain)), 2)
    return trims
