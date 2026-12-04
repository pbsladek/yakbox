"""Frame-exact, bounded-memory extraction from PCM WAV recordings."""

from __future__ import annotations

import math
import wave
from pathlib import Path

from yakbox._files import atomic_output_path
from yakbox.audio.pcm import decode_pcm, encode_pcm
from yakbox.errors import ArtifactError, ValidationError

_COPY_FRAMES = 65_536
MAX_CLIP_FADE_MS = 30_000


def clip_wav(
    source: Path,
    destination: Path,
    *,
    start: float,
    end: float,
    overwrite: bool = False,
    fade_ms: int = 0,
) -> Path:
    """Copy the interval between the nearest sample frames into a fresh WAV."""
    if not all(map(math.isfinite, (start, end))) or not 0 <= start < end:
        raise ValidationError("Clip times must satisfy 0 <= start < end")
    if type(fade_ms) is not int or not 0 <= fade_ms <= MAX_CLIP_FADE_MS:
        raise ValidationError("Clip fade must be an integer from 0 to 30000 ms")
    destination = destination.resolve()
    if source.resolve() == destination:
        raise ValidationError("The clip output must differ from the source")
    if destination.suffix.casefold() != ".wav":
        raise ValidationError("The clip output must use the .wav extension")
    try:
        with wave.open(str(source), "rb") as reader:
            _write_clip(
                reader,
                destination,
                start=start,
                end=end,
                overwrite=overwrite,
                fade_ms=fade_ms,
            )
    except (wave.Error, EOFError) as error:
        raise ArtifactError("Clip input must be a readable PCM WAV") from error
    return destination


def _write_clip(
    reader: wave.Wave_read,
    destination: Path,
    *,
    start: float,
    end: float,
    overwrite: bool,
    fade_ms: int,
) -> None:
    rate = reader.getframerate()
    if end > reader.getnframes() / rate:
        raise ValidationError("Clip end exceeds the recording duration")
    start_frame, end_frame = round(start * rate), round(end * rate)
    length = end_frame - start_frame
    if length <= 0:
        raise ValidationError("The clip must contain at least one sample frame")
    reader.setpos(start_frame)
    fade = min(fade_ms * rate // 1_000, length // 2)
    with (
        atomic_output_path(destination, overwrite=overwrite) as temporary,
        wave.open(str(temporary), "wb") as writer,
    ):
        writer.setparams(reader.getparams())
        writer.setnframes(length)
        _copy_clip_frames(reader, writer, length, fade)


def _copy_clip_frames(
    reader: wave.Wave_read, writer: wave.Wave_write, length: int, fade: int
) -> None:
    channels, width = reader.getnchannels(), reader.getsampwidth()
    for offset in range(0, length, _COPY_FRAMES):
        count = min(length - offset, _COPY_FRAMES)
        frames = reader.readframes(count)
        if len(frames) != count * channels * width:
            raise ArtifactError("WAV recording ended before the requested clip end")
        if fade and (offset < fade or offset + count > length - fade):
            frames = _fade_clip_block(
                frames, offset, length, fade, layout=(channels, width)
            )
        writer.writeframesraw(frames)


def _fade_clip_block(
    frames: bytes, offset: int, length: int, fade: int, *, layout: tuple[int, int]
) -> bytes:
    channels, width = layout
    samples = decode_pcm(frames, width)
    stop = offset + len(samples) // channels
    intervals = (
        range(offset, min(fade, stop)),
        range(max(offset, length - fade), stop),
    )
    for interval in intervals:
        for frame in interval:
            gain = min(frame, length - 1 - frame) / max(1, fade - 1)
            start = (frame - offset) * channels
            for channel in range(start, start + channels):
                samples[channel] = round(samples[channel] * gain)
    return encode_pcm(samples, width)
