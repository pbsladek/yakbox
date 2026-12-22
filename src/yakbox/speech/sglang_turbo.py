"""Local Chatterbox Turbo synthesis via SGLang-Omni's native speech API."""

from __future__ import annotations

import base64
import io
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from yakbox._files import atomic_write_bytes, sha256_bytes
from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError
from yakbox.speech._turbo_contract import CHUNK_CHARACTERS, MODEL_NAME
from yakbox.speech.capabilities import BackendCapabilities
from yakbox.speech.models import AudioFormat, SpeechArtifact, SpeechSynthesisRequest

_SAMPLE_RATE = 24_000
_SAMPLE_WIDTH = 2
# Leave room for JSON fields after base64 encoding in the server's 16 MiB body.
_MAX_REFERENCE_BYTES = (16 * 1024 * 1024 - 2048) * 3 // 4


def _duration(audio: bytes, *, reference: bool = False) -> float:
    try:
        with wave.open(io.BytesIO(audio)) as reader:
            frames = int(reader.getnframes())
            channels = reader.getnchannels()
            rate = int(reader.getframerate())
            width = reader.getsampwidth()
            if reference:
                if channels not in (1, 2) or not 5 * rate < frames <= 60 * rate:
                    raise ValidationError(
                        "Reference WAV must be mono or stereo and longer than "
                        "5 seconds through at most 60 seconds"
                    )
            elif (channels, rate, width) != (1, _SAMPLE_RATE, _SAMPLE_WIDTH):
                raise ArtifactError("Expected mono 24 kHz PCM16 WAV")
            if frames < 1 or rate < 1:
                raise ArtifactError("Empty or invalid WAV")
            reader.setpos(frames - 1)
            if len(reader.readframes(1)) != channels * width:
                raise ArtifactError("Incomplete WAV")
            return frames / rate
    except EOFError, wave.Error, OSError, OverflowError:
        raise ArtifactError("Invalid Chatterbox Turbo WAV") from None


def _reference(path: Path) -> dict[str, str]:
    try:
        with path.open("rb") as stream:
            audio = stream.read(_MAX_REFERENCE_BYTES + 1)
    except OSError:
        raise ArtifactError("Cannot read Chatterbox Turbo reference WAV") from None
    if len(audio) > _MAX_REFERENCE_BYTES:
        raise ValidationError("Reference exceeds the server request size limit")
    _duration(audio, reference=True)
    return {"data": base64.b64encode(audio).decode("ascii")}


class SGLangTurboService:
    capabilities = BackendCapabilities(
        name="chatterbox-turbo-sglang",
        synthesis=True,
        transformation=False,
        streaming=False,
        hosted=False,
        output_formats=("wav",),
        supports_reference_voice=True,
    )

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        if len(request.text) > CHUNK_CHARACTERS:
            raise ValidationError("Chatterbox Turbo input exceeds 120 characters")
        if request.output_format != AudioFormat.WAV or request.sample_rate not in (
            None,
            _SAMPLE_RATE,
        ):
            raise ValidationError("Chatterbox Turbo produces 24 kHz WAV")
        payload: dict[str, object] = {
            "input": request.text,
            "model": MODEL_NAME,
            "response_format": "wav",
            "seed": 42,
        }
        if request.reference_audio:
            payload["references"] = [_reference(request.reference_audio)]
        try:
            response = await self.client.post(
                "http://127.0.0.1:18764/v1/audio/speech", json=payload
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise BackendUnavailableError(
                f"Chatterbox Turbo returned HTTP {error.response.status_code}"
            ) from None
        except httpx.RequestError:
            raise BackendUnavailableError(
                "Cannot reach the local Chatterbox Turbo server or synthesis timed out"
            ) from None
        if response.headers.get("X-Finish-Reason") != "stop":
            raise ArtifactError("Chatterbox Turbo synthesis did not finish normally")
        if response.headers.get("Content-Type") != "audio/wav":
            raise ArtifactError("Expected Chatterbox Turbo WAV response")
        audio = response.content
        duration = _duration(audio)
        atomic_write_bytes(destination, audio, overwrite=overwrite)
        return SpeechArtifact(
            path=destination.resolve(),
            backend="chatterbox-turbo-sglang",
            voice=request.voice,
            output_format=AudioFormat.WAV,
            bytes_written=len(audio),
            sha256=sha256_bytes(audio),
            duration_seconds=duration,
            sample_rate=_SAMPLE_RATE,
        )


@asynccontextmanager
async def open_sglang_turbo() -> AsyncGenerator[SGLangTurboService]:
    async with httpx.AsyncClient(trust_env=False, timeout=610.0) as client:
        yield SGLangTurboService(client)
