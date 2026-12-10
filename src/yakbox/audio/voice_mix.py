"""Apply per-role settings to the speech spans in an assembled chapter."""

from __future__ import annotations

import math
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from yakbox._files import atomic_output_path
from yakbox.audio.pcm import decode_pcm, encode_pcm
from yakbox.errors import ArtifactError, ValidationError

_MAX_GAIN_DB = 24.0
_MAX_EQ_DB = 12.0
_BASS_HZ = 220
_TREBLE_HZ = 3_500
_BLOCK_FRAMES = 16_384
_STEREO_CHANNELS = 2


@dataclass(frozen=True, slots=True)
class VoiceMix:
    gain_db: float = 0.0
    bass_db: float = 0.0
    treble_db: float = 0.0
    pan: float = 0.0

    def __post_init__(self) -> None:
        for name, value, limit in (
            ("gain_db", self.gain_db, _MAX_GAIN_DB),
            ("bass_db", self.bass_db, _MAX_EQ_DB),
            ("treble_db", self.treble_db, _MAX_EQ_DB),
            ("pan", self.pan, 1.0),
        ):
            if not -limit <= value <= limit:
                raise ValidationError(
                    f"Voice mix {name} must be between {-limit:g} and {limit:g}"
                )


NEUTRAL_VOICE_MIX = VoiceMix()


@dataclass(frozen=True, slots=True)
class VoiceSpan:
    start_frame: int
    end_frame: int
    mix: VoiceMix


@dataclass(slots=True)
class _ShelvingFilter:
    low_alpha: float
    high_alpha: float
    low_boost: float
    high_boost: float
    gain: float
    low_history: float = 0.0
    high_history: float = 0.0

    @classmethod
    def from_mix(cls, mix: VoiceMix, rate: int) -> _ShelvingFilter:
        return cls(
            _shelf_coefficient(_BASS_HZ, rate),
            _shelf_coefficient(_TREBLE_HZ, rate),
            _linear_gain(mix.bass_db) - 1,
            _linear_gain(mix.treble_db) - 1,
            _linear_gain(mix.gain_db),
        )

    def process(self, sample: float) -> float:
        low_step = self.low_alpha * (sample - self.low_history)
        high_step = self.high_alpha * (sample - self.high_history)
        low = self.low_history + low_step
        high = self.high_history + high_step
        self.low_history = low + low_step
        self.high_history = high + high_step
        return self.gain * (
            sample + self.low_boost * low + self.high_boost * (sample - high)
        )


def _shelf_coefficient(frequency: int, rate: int) -> float:
    warped = math.tan(math.pi * min(frequency, rate / 3) / rate)
    return warped / (1 + warped)


def _linear_gain(db: float) -> float:
    return math.pow(10, db / 20)


def render_voice_mix(
    source: Path, destination: Path, spans: tuple[VoiceSpan, ...], *, stereo: bool
) -> None:
    """Transform speech spans without moving frames or loading a whole chapter."""
    try:
        with (
            wave.open(str(source), "rb") as reader,
            atomic_output_path(destination) as staged,
            wave.open(str(staged), "wb") as writer,
        ):
            channels = reader.getnchannels()
            if channels not in {1, 2}:
                raise ArtifactError(
                    "Voice mixing requires mono or stereo chapter audio"
                )
            writer.setnchannels(2 if stereo else channels)
            writer.setsampwidth(3 if stereo else reader.getsampwidth())
            writer.setframerate(reader.getframerate())
            writer.setnframes(reader.getnframes())
            _render_timeline(reader, writer, spans)
    except (wave.Error, EOFError) as error:
        raise ArtifactError(
            "Unable to read PCM chapter audio for voice mixing"
        ) from error


def _render_timeline(
    reader: wave.Wave_read, writer: wave.Wave_write, spans: tuple[VoiceSpan, ...]
) -> None:
    channels = writer.getnchannels()
    scale = 2.0 ** (8 * (writer.getsampwidth() - reader.getsampwidth()))
    limit = (1 << (8 * writer.getsampwidth() - 1)) - 1
    peak = _mix_peak(reader, spans, channels)
    if peak * scale > limit:
        scale = limit / peak
    position = 0
    for span in spans:
        _write_region(
            reader, writer, span.start_frame - position, NEUTRAL_VOICE_MIX, scale
        )
        _write_region(
            reader, writer, span.end_frame - span.start_frame, span.mix, scale
        )
        position = span.end_frame
    _write_region(
        reader, writer, reader.getnframes() - position, NEUTRAL_VOICE_MIX, scale
    )


def _mix_peak(
    reader: wave.Wave_read, spans: tuple[VoiceSpan, ...], channels: int
) -> float:
    peak = 0.0
    position = 0
    for span in spans:
        if not position <= span.start_frame < span.end_frame <= reader.getnframes():
            raise ArtifactError("Voice mix has invalid chapter frame positions")
        position = span.end_frame
        if span.mix.gain_db <= 0 and span.mix.bass_db == span.mix.treble_db == 0:
            continue
        reader.setpos(span.start_frame)
        for block in _mixed_blocks(
            reader, span.end_frame - span.start_frame, span.mix, channels
        ):
            peak = max(peak, max(map(abs, block), default=0.0))
    reader.rewind()
    return peak


def _write_region(
    reader: wave.Wave_read,
    writer: wave.Wave_write,
    frames: int,
    mix: VoiceMix,
    scale: float,
) -> None:
    channels = writer.getnchannels()
    width = writer.getsampwidth()
    if (
        mix == NEUTRAL_VOICE_MIX
        and channels == reader.getnchannels()
        and scale == 1
        and width == reader.getsampwidth()
    ):
        for block in _pcm_blocks(reader, frames):
            writer.writeframesraw(block)
        return
    for block in _mixed_blocks(reader, frames, mix, channels):
        writer.writeframesraw(
            encode_pcm([round(sample * scale) for sample in block], width)
        )


def _pcm_blocks(reader: wave.Wave_read, frames: int) -> Iterator[bytes]:
    frame_width = reader.getnchannels() * reader.getsampwidth()
    for offset in range(0, frames, _BLOCK_FRAMES):
        count = min(frames - offset, _BLOCK_FRAMES)
        block = reader.readframes(count)
        if len(block) != count * frame_width:
            raise ArtifactError("Chapter WAV ended before the voice mix did")
        yield block


def _mixed_blocks(
    reader: wave.Wave_read, frames: int, mix: VoiceMix, channels: int
) -> Iterator[list[float]]:
    expand_mono = reader.getnchannels() == 1 and channels == _STEREO_CHANNELS
    filters = tuple(
        _ShelvingFilter.from_mix(mix, reader.getframerate()) for _ in range(channels)
    )
    angle = (mix.pan + 1) * math.pi / 4
    pans = (math.cos(angle), math.sin(angle))
    balance = tuple(min(1.0, pan * math.sqrt(2)) for pan in pans)
    for payload in _pcm_blocks(reader, frames):
        samples = decode_pcm(payload, reader.getsampwidth())
        if expand_mono:
            yield [
                channel_filter.process(sample) * pan
                for sample in samples
                for channel_filter, pan in zip(filters, pans, strict=True)
            ]
        else:
            yield [
                filters[index % channels].process(sample) * balance[index % channels]
                for index, sample in enumerate(samples)
            ]
