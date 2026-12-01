"""Write a PyTorch model's channel-first samples as portable PCM WAV."""

from __future__ import annotations

import wave
from typing import Protocol, Self, cast

from yakbox.errors import ArtifactError

_BLOCK_SAMPLES = 65_536
_PCM16_SCALE = 32_768
_CHANNEL_FIRST_DIMENSIONS = 2


class _Samples(Protocol):
    @property
    def T(self) -> Self: ...

    def __mul__(self, scale: int) -> Self: ...
    def round(self) -> Self: ...
    def clip(self, minimum: int, maximum: int) -> Self: ...
    def astype(self, dtype: str) -> Self: ...
    def tobytes(self) -> bytes: ...


class _Tensor(Protocol):
    ndim: int
    shape: tuple[int, ...]

    def narrow(self, dimension: int, start: int, length: int) -> Self: ...
    def detach(self) -> Self: ...
    def cpu(self) -> Self: ...
    def float(self) -> Self: ...
    def numpy(self) -> _Samples: ...


class TorchAudioWriter:
    """Encode model output without a TorchCodec or shared FFmpeg dependency."""

    def save(self, path: str, waveform: object, sample_rate: int) -> None:
        """Save normalized mono or channel-first audio as interleaved PCM16."""
        tensor = cast(_Tensor, waveform).detach()
        if (
            tensor.ndim not in {1, _CHANNEL_FIRST_DIMENSIONS}
            or 0 in tensor.shape
            or sample_rate < 1
        ):
            raise ArtifactError("Local Chatterbox produced an invalid waveform")
        channels = tensor.shape[0] if tensor.ndim == _CHANNEL_FIRST_DIMENSIONS else 1
        block_frames = max(1, _BLOCK_SAMPLES // channels)
        frames = tensor.shape[-1]
        with wave.open(path, "wb") as writer:
            writer.setnchannels(channels)
            writer.setsampwidth(2)
            writer.setframerate(sample_rate)
            for start in range(0, frames, block_frames):
                block = tensor.narrow(-1, start, min(block_frames, frames - start))
                samples = block.cpu().float().numpy()
                pcm = (
                    (samples.T * _PCM16_SCALE)
                    .round()
                    .clip(-_PCM16_SCALE, _PCM16_SCALE - 1)
                    .astype("<i2")
                )
                writer.writeframesraw(pcm.tobytes())
