"""Detect abnormal edges of a Drama 3 take without cutting PCM."""

from __future__ import annotations

import struct
import wave
from functools import lru_cache
from operator import mul
from pathlib import Path

from yakbox.errors import ArtifactError
from yakbox.speech.pacing import speech_bounds

# Times are in 10 ms windows counted backwards from the end of the
# individual take. A quiet release after a short final word should not trigger a retry.
_LOOKBACK = 300
_MAX_BURST = 55
_END_ZONE = 6
_QUIET_GAP = 35
_CLICK_ZONE = 45
_CLICK_GAP = 45
_MIN_BODY = 3
_PCM16_WIDTH = 2
_ACTIVE_RMS = 260  # about -42 dBFS
_STRONG_RMS = 823  # about -32 dBFS
_CLICK_PEAK = 1305  # about -28 dBFS
_CLICK_CREST = 4
_QUIET_EDGE_SECONDS = 3


def _detached(window: struct.Struct, data: bytes) -> bool:
    """Require audible speech, a sustained gap, then a burst at the cutoff."""
    width = window.size // _PCM16_WIDTH
    # Work backwards. A very short spike can sit further in from the edge
    # than a voiced fragment that runs into the end of the waveform.
    first = last = None
    strong = click = False
    body = 0
    for i in range(len(data) // window.size):
        samples = window.unpack_from(data, len(data) - (i + 1) * window.size)
        power = sum(map(mul, samples, samples, strict=True)) // width
        if power < _ACTIVE_RMS**2:
            if first is None and i >= _CLICK_ZONE:
                return False
            continue
        if first is None:
            first = i
            peak = max(map(abs, samples))
            click = peak >= _CLICK_PEAK and peak**2 >= _CLICK_CREST**2 * power
        if last is not None and i - last > _QUIET_GAP:
            if not strong and not (click and last == first and i - last > _CLICK_GAP):
                return False
            body += 1
            if body >= _MIN_BODY:
                return True
            continue
        last = i
        if i >= _MAX_BURST:
            return False
        if i < _END_ZONE and power >= _STRONG_RMS**2:
            strong = True
    return False


def detached_ending(
    wav: wave.Wave_read, *, start: int = 0, end: int | None = None
) -> bool:
    """Check a mono PCM16 passage in isolation, including its final samples."""
    if wav.getnchannels() != 1 or wav.getsampwidth() != _PCM16_WIDTH:
        return False
    stop = wav.getnframes() if end is None else end
    width = max(1, round(wav.getframerate() / 100))
    count = min((stop - start) // width, _LOOKBACK)
    if count <= _QUIET_GAP + _MIN_BODY:
        return False
    wav.setpos(stop - count * width)
    data = wav.readframes(count * width)
    if len(data) != count * width * _PCM16_WIDTH:
        raise ArtifactError("Incomplete audio at the end of a Drama 3 take")
    return _detached(struct.Struct(f"<{width}h"), data)


def edge_issue(
    wav: wave.Wave_read, *, start: int = 0, end: int | None = None
) -> str | None:
    """Check for clipped extra sounds or a stall before or after the line."""
    if wav.getnchannels() != 1 or wav.getsampwidth() != _PCM16_WIDTH:
        return None
    stop = wav.getnframes() if end is None else end
    if detached_ending(wav, start=start, end=stop):
        return "detached_ending"
    rate = wav.getframerate()
    if (
        stop - start >= _QUIET_EDGE_SECONDS * rate
        and speech_bounds(wav, start / rate, stop / rate) is None
    ):
        return "excessive_edge_silence"
    return None


@lru_cache(maxsize=4096)
def cached_edge_issue(path: Path, _verified_sha256: str) -> str | None:
    """Reuse the result only for the same verified synthesis-cache bytes."""
    try:
        with wave.open(str(path)) as wav:
            return edge_issue(wav)
    except wave.Error, EOFError:
        raise ArtifactError("Invalid cached Drama 3 audio") from None
