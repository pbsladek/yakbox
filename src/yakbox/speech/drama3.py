"""Local Fish Audio Drama 3 synthesis via SGLang-Omni's native speech API."""

from __future__ import annotations

import base64
import io
import wave
from collections import OrderedDict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from yakbox._files import atomic_write_bytes, sha256_bytes, sha256_file
from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError
from yakbox.speech.capabilities import BackendCapabilities
from yakbox.speech.drama3_edges import edge_issue
from yakbox.speech.models import AudioFormat, SpeechArtifact, SpeechSynthesisRequest

_SAMPLE_RATE = 44_100
_SAMPLE_WIDTH = 2
_MAX_REFERENCE_SECONDS = 30
_MAX_REFERENCE_BYTES = _SAMPLE_RATE * _MAX_REFERENCE_SECONDS * 2 + 65536
_REFERENCE_CACHE_SIZE = 12


class _InvalidEdge(ArtifactError):
    """A generated take contains an acoustic defect at its boundary."""


def _duration(audio: bytes, *, generated: bool = False) -> float:
    try:
        with wave.open(io.BytesIO(audio)) as reader:
            frames = int(reader.getnframes())
            if (
                reader.getnchannels() != 1
                or reader.getsampwidth() != _SAMPLE_WIDTH
                or reader.getframerate() != _SAMPLE_RATE
                or frames < 1
            ):
                raise ArtifactError("Drama 3 requires nonempty mono 44.1 kHz PCM16 WAV")
            reader.setpos(frames - 1)
            if len(reader.readframes(1)) != _SAMPLE_WIDTH:
                raise ArtifactError("Drama 3 WAV contains incomplete audio")
            if generated and (issue := edge_issue(reader)):
                raise _InvalidEdge(
                    f"Drama 3 returned {issue.replace('_', ' ')} after a retry. "
                    "Review the phrase or adjust its direction."
                )
            return frames / _SAMPLE_RATE
    except EOFError, wave.Error, OSError, OverflowError:
        raise ArtifactError("Drama 3 received an invalid WAV") from None


def _encoded_reference(path: Path, digest: str) -> str:
    try:
        with path.open("rb") as stream:
            audio = stream.read(_MAX_REFERENCE_BYTES + 1)
    except OSError:
        raise ArtifactError("Cannot read Drama 3 reference WAV") from None
    if len(audio) > _MAX_REFERENCE_BYTES or _duration(audio) > _MAX_REFERENCE_SECONDS:
        raise ValidationError("Drama 3 reference audio must fit within 30 seconds")
    if sha256_bytes(audio) != digest:
        raise ArtifactError("Drama 3 reference WAV changed during synthesis")
    return base64.b64encode(audio).decode("ascii")


class Drama3Service:
    capabilities = BackendCapabilities(
        name="drama3",
        synthesis=True,
        transformation=False,
        streaming=False,
        hosted=False,
        output_formats=("wav",),
        supports_reference_voice=True,
    )

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self._references: OrderedDict[str, str] = OrderedDict()

    def _reference(self, path: Path, transcript: str) -> dict[str, str]:
        try:
            if path.stat().st_size > _MAX_REFERENCE_BYTES:
                raise ValidationError(
                    "Drama 3 reference audio must fit within 30 seconds"
                )
            digest = sha256_file(path)
        except OSError:
            raise ArtifactError("Cannot read Drama 3 reference WAV") from None
        if digest not in self._references:
            self._references[digest] = _encoded_reference(path, digest)
            if len(self._references) > _REFERENCE_CACHE_SIZE:
                self._references.popitem(last=False)
        self._references.move_to_end(digest)
        return {"data": self._references[digest], "text": transcript}

    async def _request(self, port: int, payload: dict[str, object]) -> bytes:
        try:
            response = await self.client.post(
                f"http://127.0.0.1:{port}/v1/audio/speech", json=payload
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise BackendUnavailableError(
                f"Local Drama 3 server returned HTTP {error.response.status_code}"
            ) from None
        except httpx.RequestError:
            raise BackendUnavailableError(
                "Cannot reach the local Drama 3 server or synthesis timed out"
            ) from None
        if response.headers.get("X-Finish-Reason", "stop") != "stop":
            raise ArtifactError("Drama 3 stopped early. Try a shorter passage.")
        return response.content

    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        options = request.drama3
        if options is None:
            raise ValidationError("Drama 3 requires a profile with a served model name")
        if request.output_format != AudioFormat.WAV or request.sample_rate not in (
            None,
            _SAMPLE_RATE,
        ):
            raise ValidationError("Drama 3 produces 44.1 kHz WAV")
        text = (
            f"[{options.direction}] {request.text}"
            if options.direction
            else request.text
        )
        if len(request.text) > options.text_limit:
            raise ValidationError(
                "Drama 3 input including direction exceeds 4096 characters"
            )
        payload: dict[str, object] = {
            "input": text,
            "model": options.model_name,
            "response_format": "wav",
        }
        for key in ("temperature", "top_p", "top_k"):
            if (setting := getattr(options, key)) is not None:
                payload[key] = setting
        if bool(request.reference_audio) != bool(options.reference_text.strip()):
            raise ValidationError(
                "Drama 3 requires reference audio and its transcript together"
            )
        if request.reference_audio:
            payload["references"] = [
                self._reference(request.reference_audio, options.reference_text)
            ]
        audio = await self._request(options.port, payload)
        try:
            duration = _duration(audio, generated=True)
        except _InvalidEdge:
            # A short final word can resemble a cutoff. Never strip it automatically.
            audio = await self._request(options.port, payload)
            duration = _duration(audio, generated=True)
        atomic_write_bytes(destination, audio, overwrite=overwrite)
        return SpeechArtifact(
            path=destination.resolve(),
            backend="drama3",
            voice=request.voice,
            output_format=AudioFormat.WAV,
            bytes_written=len(audio),
            sha256=sha256_bytes(audio),
            duration_seconds=duration,
            sample_rate=_SAMPLE_RATE,
        )


@asynccontextmanager
async def open_drama3() -> AsyncGenerator[Drama3Service]:
    async with httpx.AsyncClient(trust_env=False, timeout=610.0) as client:
        yield Drama3Service(client)
