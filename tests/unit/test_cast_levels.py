"""Exercise measured cast balancing on real, deterministic PCM."""

import math
import wave
from pathlib import Path

import pytest

from yakbox.audio.cast_levels import cast_level_trims
from yakbox.audio.pcm import decode_pcm, encode_pcm
from yakbox.audio.voice_mix import VoiceMix, render_voice_mix
from yakbox.audiobook.chapter_cues import ChapterVoiceMix
from yakbox.errors import ArtifactError


def _book(path: Path, volumes: list[int]) -> tuple[tuple[int, int], ...]:
    rate = 8000
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        for amplitude in volumes:
            samples = [
                round(amplitude * math.sin(i * math.pi / 8)) for i in range(rate // 2)
            ]
            out.writeframes(encode_pcm(samples, 2))
            out.writeframes(bytes(rate))
    return tuple((i * rate, (i + 1) * rate) for i in range(len(volumes)))


def test_match_keeps_timing_narration_silence_and_some_dynamics(tmp_path: Path) -> None:
    source, dest = tmp_path / "book.wav", tmp_path / "output.wav"
    spans = _book(source, [4000, 2000, 1000, 8000, 0, 10])
    roles = ("narrator", "a", "a", "b", None, "b")
    trims = cast_level_trims(source, spans, roles)
    assert set(trims) == {1, 2, 3}
    assert trims[3] == pytest.approx(-6.02)
    mix = ChapterVoiceMix(((3, VoiceMix(gain_db=-1, treble_db=1)),), False, roles)
    measured = mix.spans(source, spans)
    assert measured[2].mix == VoiceMix(gain_db=-7.02, treble_db=1)
    render_voice_mix(source, dest, measured, stereo=False)
    with wave.open(str(dest), "rb") as reader:
        assert reader.getnframes() == spans[-1][1]
        samples = decode_pcm(reader.readframes(reader.getnframes()), 2)
    peaks = [max(samples[a:b]) for a, b in spans]
    assert peaks[0] == 4000
    assert 1 < peaks[1] / peaks[2] < 1.5
    assert peaks[4:] == [0, 10]
    assert all(not any(samples[a + 4100 : b]) for a, b in spans)


def test_narrator_outliers_are_eased_only_in_an_audible_cast(tmp_path: Path) -> None:
    source = tmp_path / "scene.wav"
    spans = _book(source, [1000, 2000, 3700, 4000, 4500, 8000, 16000, 4000, 0])
    roles = ("narrator",) * 7
    trims = cast_level_trims(source, spans, (*roles, "a", None))
    assert trims == {0: 3.5, 1: 2.61, 5: -2.61, 6: -3.5, 7: 0.0}
    assert cast_level_trims(source, spans, (*roles, "narrator", "a")) == {}


def test_matching_limits_extreme_gains_and_requires_audible_narration(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.wav"
    spans = _book(source, [4000, 350, 20000, 0])
    assert cast_level_trims(source, spans, ("narrator", "a", "b", None)) == {
        1: 10.0,
        2: -10.0,
    }
    assert cast_level_trims(source, spans, ("a", "b", "a", "narrator")) == {}
    with pytest.raises(ArtifactError, match="timeline"):
        cast_level_trims(source, spans, ("narrator",))
    with pytest.raises(ArtifactError, match="Invalid speech"):
        cast_level_trims(source, ((0, 100000),), ("narrator",))
    with pytest.raises(ArtifactError, match="Cannot measure"):
        cast_level_trims(tmp_path / "missing", spans, (None,) * 4)
