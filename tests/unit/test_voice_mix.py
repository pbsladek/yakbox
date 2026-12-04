from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from yakbox.audio.pcm import decode_pcm, encode_pcm
from yakbox.audio.voice_mix import VoiceMix, VoiceSpan, render_voice_mix


@pytest.mark.parametrize(
    ("mix", "frequency", "expected_gain"),
    [
        (VoiceMix(gain_db=-6), 220, 0.50),
        (VoiceMix(bass_db=6), 40, 1.96),
        (VoiceMix(treble_db=6), 6_000, 1.85),
    ],
)
def test_mix_controls_change_amplitude_without_changing_frame_count(
    tmp_path: Path, mix: VoiceMix, frequency: int, expected_gain: float
) -> None:
    sample_rate = 32_000
    source, destination = tmp_path / "input.wav", tmp_path / "master.wav"
    original = [
        round(1000 * math.sin(2 * math.pi * frequency * frame / sample_rate))
        for frame in range(sample_rate)
    ]
    with wave.open(str(source), "wb") as writer:
        writer.setparams((1, 2, sample_rate, sample_rate, "NONE", ""))
        writer.writeframes(struct.pack(f"<{sample_rate}h", *original))
    render_voice_mix(
        source, destination, (VoiceSpan(0, sample_rate, mix),), stereo=False
    )
    with wave.open(str(destination), "rb") as reader:
        assert reader.getnframes() == sample_rate
        samples = decode_pcm(reader.readframes(sample_rate), 2)
    output_rms = math.sqrt(
        sum(value**2 for value in samples[2000:]) / (sample_rate - 2000)
    )
    input_rms = math.sqrt(
        sum(value**2 for value in original[2000:]) / (sample_rate - 2000)
    )
    assert output_rms / input_rms == pytest.approx(expected_gain, rel=0.1)


def test_boost_uses_headroom_without_flattening_peaks(tmp_path: Path) -> None:
    rate = 16_000
    source, destination = tmp_path / "input.wav", tmp_path / "mixed.wav"
    original = [
        round(23_000 * math.sin(2 * math.pi * frame / 16)) for frame in range(rate)
    ]
    with wave.open(str(source), "wb") as writer:
        writer.setparams((1, 2, rate, rate, "NONE", ""))
        writer.writeframes(encode_pcm(original, 2))
    render_voice_mix(
        source,
        destination,
        (VoiceSpan(0, rate // 2, VoiceMix(gain_db=6)),),
        stereo=False,
    )
    with wave.open(str(destination), "rb") as reader:
        audio = decode_pcm(reader.readframes(rate), 2)
    assert max(audio[: rate // 2]) == max(audio) == 32767
    assert max(audio[: rate // 2]) / max(audio[rate // 2 :]) == pytest.approx(
        10 ** (6 / 20), rel=0.001
    )
    for index in range(rate // 2):
        assert audio[index] == pytest.approx(original[index] * 32767 / 23000, abs=1)
