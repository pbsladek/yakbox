from __future__ import annotations

import struct
import wave
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from yakbox import local_torch_audio
from yakbox.errors import ArtifactError
from yakbox.local_torch_audio import TorchAudioWriter


def test_torch_writer_serializes_channel_first_output_as_pcm16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_torch_audio, "_BLOCK_SAMPLES", 4)
    tensor = MagicMock()
    detached = tensor.detach.return_value
    detached.ndim = 2
    detached.shape = (2, 3)
    block = detached.narrow.return_value
    samples = block.cpu.return_value.float.return_value.numpy.return_value
    scaled = samples.T.__mul__.return_value
    rounded = scaled.round.return_value
    bounded = rounded.clip.return_value
    frames = (-32768, 16384, 0, -16384, 32767, 0)
    encoded = struct.pack("<6h", *frames)
    bounded.astype.return_value.tobytes.side_effect = [encoded[:8], encoded[8:]]
    path = tmp_path / "model.wav"

    TorchAudioWriter().save(str(path), tensor, 24_000)

    assert detached.narrow.call_args_list == [call(-1, 0, 2), call(-1, 2, 1)]
    assert samples.T.__mul__.call_args_list == [call(32_768)] * 2
    assert rounded.clip.call_args_list == [call(-32_768, 32_767)] * 2
    assert bounded.astype.call_args_list == [call("<i2")] * 2
    with wave.open(str(path), "rb") as reader:
        assert (
            reader.getnchannels(),
            reader.getsampwidth(),
            reader.getframerate(),
        ) == (
            2,
            2,
            24_000,
        )
        assert struct.unpack("<6h", reader.readframes(3)) == frames


def test_torch_writer_refuses_empty_audio_before_opening_file(tmp_path: Path) -> None:
    tensor = MagicMock()
    detached = tensor.detach.return_value
    detached.ndim = 2
    detached.shape = (1, 0)
    path = tmp_path / "empty.wav"

    with pytest.raises(ArtifactError, match="invalid waveform"):
        TorchAudioWriter().save(str(path), tensor, 24_000)
    assert not path.exists()
