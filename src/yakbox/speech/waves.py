"""PCM WAV assembly primitives shared by speech entry points."""

from __future__ import annotations

import wave
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from yakbox._files import atomic_output_path
from yakbox.errors import ArtifactError

_BOUNDARY_PAUSE_MS = {
    "paragraph": 250,
    "sentence": 100,
    "clause": 40,
    "word": 0,
    "hard": 0,
    "end": 0,
    "explicit_pause": 0,
}
_JOIN_FADE_MS = 5
_COPY_FRAMES = 64 * 1024


@dataclass(frozen=True, slots=True)
class WavJoinPart:
    path: Path
    boundary: str = "end"
    explicit_pause: bool = False
    pause_after_ms: int | None = None
    trim_start_frames: int = 0
    trim_end_frames: int = 0

    def kept_frames(self, total: int) -> int:
        remaining = total - self.trim_start_frames - self.trim_end_frames
        if min(self.trim_start_frames, self.trim_end_frames) < 0 or remaining < min(
            1, total
        ):
            raise ArtifactError("Invalid WAV edge trim")
        return remaining


@dataclass(frozen=True, slots=True)
class WavJoinBoundary:
    """Exact start of one part in an assembled WAV timeline."""

    part_index: int
    previous_end_seconds: float
    at_seconds: float
    boundary: str
    inserted_pause_ms: int
    adjacent_to_explicit_pause: bool


@dataclass(frozen=True, slots=True)
class WavPartTiming:
    sample_rate: int
    start_frame: int
    end_frame: int
    pause_after_frames: int


def wav_part_timings(
    parts: tuple[WavJoinPart, ...], *, lead_ms: int = 0
) -> Generator[WavPartTiming]:
    """Read each compatible part once and count frames exactly as the writer does."""
    if not parts:
        raise ArtifactError("Synthesis produced no chunks")
    params: tuple[int, int, int] | None = None
    start = 0
    for index, part in enumerate(parts):
        with _open_part(part.path, params) as (source, params):
            rate = params[2]
            if index == 0:
                start = _pause_frames(rate, lead_ms)
            frames = source.getnframes()
            final_frames = min(1, frames)
            source.setpos(frames - final_frames)
            _read_frames(source, final_frames, final=True)
        end = start + part.kept_frames(frames)
        pause = _pause_frames(rate, _boundary_pause(index, parts))
        yield WavPartTiming(rate, start, end, pause)
        start = end + pause


def wav_join_boundaries(
    parts: tuple[WavJoinPart, ...], *, lead_ms: int = 0
) -> tuple[WavJoinBoundary, ...]:
    """Calculate every physical part transition using source frame counts."""
    return tuple(
        WavJoinBoundary(
            part_index=index + 1,
            previous_end_seconds=timing.end_frame / timing.sample_rate,
            at_seconds=(timing.end_frame + timing.pause_after_frames)
            / timing.sample_rate,
            boundary=parts[index].boundary,
            inserted_pause_ms=_boundary_pause(index, parts),
            adjacent_to_explicit_pause=parts[index].explicit_pause
            or parts[index + 1].explicit_pause,
        )
        for index, timing in enumerate(wav_part_timings(parts, lead_ms=lead_ms))
        if index + 1 < len(parts)
    )


def concatenate_wavs(
    parts: tuple[WavJoinPart, ...],
    destination: Path,
    *,
    overwrite: bool = False,
    lead_ms: int = 0,
    tail_ms: int = 0,
) -> None:
    """Join compatible PCM WAVs with stable semantic pauses and edge fades."""

    if not parts:
        raise ArtifactError("Synthesis produced no chunks")
    with (
        atomic_output_path(destination, overwrite=overwrite) as temporary,
        _open_part(parts[0].path, None) as (source, params),
        wave.open(str(temporary), "wb") as writer,
    ):
        writer.setnchannels(params[0])
        writer.setsampwidth(params[1])
        writer.setframerate(params[2])
        _write_pause(writer, lead_ms)
        _append_part(writer, source, 0, parts)
        for index, part in enumerate(parts[1:], 1):
            with _open_part(part.path, params) as (following, _):
                _append_part(writer, following, index, parts)
        _write_pause(writer, tail_ms)


def write_silence(
    path: Path,
    milliseconds: int,
    *,
    sample_rate: int,
    channels: int = 1,
    sample_width: int = 2,
) -> None:
    if (
        milliseconds < 0
        or sample_rate < 1
        or channels < 1
        or sample_width not in {1, 2, 3, 4}
    ):
        raise ArtifactError("Invalid PCM WAV silence duration or format")
    remaining = _pause_frames(sample_rate, milliseconds)
    with (
        atomic_output_path(path, overwrite=True) as temporary,
        wave.open(str(temporary), "wb") as writer,
    ):
        writer.setnchannels(channels)
        writer.setsampwidth(sample_width)
        writer.setframerate(sample_rate)
        silence = _silence_bytes(
            min(_COPY_FRAMES, remaining),
            channels=channels,
            sample_width=sample_width,
        )
        frame_size = channels * sample_width
        while remaining:
            frames = min(remaining, len(silence) // frame_size)
            writer.writeframesraw(silence[: frames * frame_size])
            remaining -= frames


def _pause_frames(rate: int, milliseconds: int) -> int:
    return rate * milliseconds // 1_000


@contextmanager
def _open_part(
    path: Path, expected: tuple[int, int, int] | None
) -> Generator[tuple[wave.Wave_read, tuple[int, int, int]]]:
    try:
        with wave.open(str(path), "rb") as source:
            params = (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
            )
            if params[2] < 1 or params[1] not in {1, 2, 3, 4}:
                raise ArtifactError(f"Unsupported PCM WAV format: {path}")
            if expected is not None and expected != params:
                raise ArtifactError("Synthesized chunks have incompatible WAV formats")
            yield source, params
    except (OSError, EOFError, wave.Error) as error:
        raise ArtifactError(f"Cannot process PCM WAV part: {path}") from error


def _read_frames(source: wave.Wave_read, count: int, *, final: bool = False) -> bytes:
    data = source.readframes(count + final)
    if len(data) != count * source.getnchannels() * source.getsampwidth():
        raise ArtifactError("Synthesized WAV part has truncated frames")
    return data


def _append_part(
    writer: wave.Wave_write,
    source: wave.Wave_read,
    index: int,
    parts: tuple[WavJoinPart, ...],
) -> None:
    explicit_pause = parts[index].explicit_pause
    _copy_part(
        source,
        writer,
        part=parts[index],
        fade_in=not explicit_pause and index > 0,
        fade_out=not explicit_pause and index < len(parts) - 1,
    )
    _write_pause(writer, _boundary_pause(index, parts))


def _write_pause(writer: wave.Wave_write, milliseconds: int) -> None:
    remaining = _pause_frames(writer.getframerate(), milliseconds)
    while remaining > 0:
        count = min(remaining, _COPY_FRAMES)
        writer.writeframesraw(
            _silence_bytes(
                count,
                channels=writer.getnchannels(),
                sample_width=writer.getsampwidth(),
            )
        )
        remaining -= count


def _boundary_pause(index: int, parts: tuple[WavJoinPart, ...]) -> int:
    if index >= len(parts) - 1:
        return 0
    if parts[index].explicit_pause or parts[index + 1].explicit_pause:
        return 0
    part = parts[index]
    if part.pause_after_ms is not None:
        return part.pause_after_ms
    return boundary_pause_milliseconds(part.boundary)


def boundary_pause_milliseconds(boundary: str) -> int:
    """Return Yakbox's inserted silence for one semantic chunk boundary."""

    return _BOUNDARY_PAUSE_MS.get(boundary, 0)


def _copy_part(
    source: wave.Wave_read,
    writer: wave.Wave_write,
    *,
    part: WavJoinPart,
    fade_in: bool,
    fade_out: bool,
) -> None:
    total = part.kept_frames(source.getnframes())
    if part.trim_start_frames:
        source.setpos(part.trim_start_frames)
    fade = min(_pause_frames(source.getframerate(), _JOIN_FADE_MS), total // 2)
    leading = fade if fade_in else 0
    trailing = fade if fade_out else 0
    if leading:
        writer.writeframesraw(_read_faded_edge(source, leading, fade_in=True))
    remaining = total - leading - trailing
    while remaining:
        count = min(remaining, _COPY_FRAMES)
        writer.writeframesraw(_read_frames(source, count))
        remaining -= count
    if trailing:
        writer.writeframesraw(_read_faded_edge(source, trailing, fade_in=False))
    if part.trim_end_frames:
        source.setpos(source.getnframes() - 1)
        _read_frames(source, 1, final=True)
    else:
        _read_frames(source, 0, final=True)


def _read_faded_edge(
    source: wave.Wave_read, fade_frames: int, *, fade_in: bool
) -> bytearray:
    output = bytearray(_read_frames(source, fade_frames))
    channels, sample_width = source.getnchannels(), source.getsampwidth()
    frame_size = channels * sample_width
    for frame_offset in range(fade_frames):
        scale = _fade_scale(frame_offset, fade_frames, fade_in)
        frame_start = frame_offset * frame_size
        for channel in range(channels):
            start = frame_start + channel * sample_width
            _scale_pcm_sample(output, start, sample_width, scale)
    return output


def _fade_scale(frame: int, total: int, fade_in: bool) -> float:
    if fade_in:
        return (frame + 1) / total
    return (total - frame - 1) / total


def _scale_pcm_sample(
    output: bytearray, start: int, sample_width: int, scale: float
) -> None:
    stop = start + sample_width
    if sample_width == 1:
        centered = output[start] - 128
        output[start] = max(0, min(255, round(centered * scale) + 128))
        return
    sample = int.from_bytes(output[start:stop], "little", signed=True)
    output[start:stop] = round(sample * scale).to_bytes(
        sample_width, "little", signed=True
    )


def _silence_bytes(frames: int, *, channels: int, sample_width: int) -> bytes:
    sample = b"\x80" if sample_width == 1 else b"\0" * sample_width
    return sample * frames * channels
