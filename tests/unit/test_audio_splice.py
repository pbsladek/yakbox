from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from yakbox.audio.crop import inspect_signal_quality, wav_duration_seconds
from yakbox.audio.splice import FrameReplacement, splice_wav_region, splice_wav_regions
from yakbox.errors import ArtifactError


def test_adaptive_splice_matches_level_and_uses_overlaps(tmp_path: Path) -> None:
    original = tmp_path / "original.wav"
    replacement = tmp_path / "replacement.wav"
    output = tmp_path / "spliced.wav"
    _write_sections(original, ((220, 5_000, 0.5), (260, 5_000, 0.5), (220, 5_000, 0.5)))
    _write_sections(replacement, ((440, 14_000, 0.5),))

    evidence = splice_wav_region(
        original,
        replacement,
        output,
        start_seconds=0.5,
        end_seconds=1.0,
    )

    assert evidence.gain_db < 0
    assert evidence.leading_crossfade_ms >= 3
    assert evidence.trailing_crossfade_ms >= 3
    assert wav_duration_seconds(output) == pytest.approx(1.5, abs=0.04)
    signal = inspect_signal_quality(output)
    assert signal.clipped_sample_ratio == 0


def _write_sections(
    path: Path,
    sections: tuple[tuple[int, int, float], ...],
    sample_rate: int = 24_000,
) -> None:
    samples = tuple(
        round(amplitude * math.sin(2 * math.pi * frequency * index / sample_rate))
        for frequency, amplitude, seconds in sections
        for index in range(round(sample_rate * seconds))
    )
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(struct.pack(f"<{len(samples)}h", *samples))


@pytest.mark.parametrize("missing", [None, 1, 4])
def test_splice_preserves_output_when_replacement_pcm_is_incomplete(
    tmp_path: Path, missing: int | None
) -> None:
    source, insert, output = (
        tmp_path / name for name in ("base.wav", "part.wav", "out.wav")
    )
    _write_sections(source, ((220, 1000, 1.0),))
    _write_sections(insert, () if missing is None else ((220, 1000, 0.1),))
    if missing is not None:
        insert.write_bytes(insert.read_bytes()[:-missing])
    output.write_bytes(b"existing")
    with pytest.raises(ArtifactError, match=r"empty|truncated"):
        splice_wav_region(
            source, insert, output, start_seconds=0.1, end_seconds=0.3, overwrite=True
        )
    assert output.read_bytes() == b"existing"


def test_full_replacement_preserves_level_and_spectrum(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    insert = tmp_path / "replacement.wav"
    _write_sections(source, ((220, 5000, 0.5),))
    _write_sections(insert, ((660, 5000, 0.5),))
    result = splice_wav_region(
        source, insert, tmp_path / "out.wav", start_seconds=0, end_seconds=0.5
    )
    assert result.gain_db == 0
    assert result.spectral_smoothing == 0


def test_adjacent_repairs_report_the_crossfades_in_the_written_wav(
    tmp_path: Path,
) -> None:
    source, insert, output = (
        tmp_path / name for name in ("base.wav", "patch.wav", "out.wav")
    )
    _write_sections(source, ((220, 5000, 1.0),))
    _write_sections(insert, ((440, 3500, 0.2),))
    evidence = splice_wav_regions(
        source,
        (
            FrameReplacement("a", 4000, 8000, insert),
            FrameReplacement("b", 8000, 12000, insert),
        ),
        output,
    )
    assert evidence[0].trailing_crossfade_ms == 0
    assert evidence[1].leading_crossfade_ms > 0
    expected_frames = 24000 - 8000
    for measured in evidence:
        expected_frames += round(measured.output_duration_seconds * 24000)
        expected_frames -= round(measured.leading_crossfade_ms * 24)
        expected_frames -= round(measured.trailing_crossfade_ms * 24)
    with wave.open(str(output)) as audio:
        assert audio.getnframes() == expected_frames
