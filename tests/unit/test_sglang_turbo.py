import base64
import io
import json
import wave
from pathlib import Path

import httpx
import pytest

from yakbox.errors import ArtifactError, ValidationError
from yakbox.speech.models import SpeechSynthesisRequest
from yakbox.speech.sglang_turbo import SGLangTurboService


def _wav(frames: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", ""))
        writer.writeframes(bytes(2 * frames))
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_conditioned_request(tmp_path: Path) -> None:
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_wav(120001))
    audio = _wav(240)

    def serve(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:18764/v1/audio/speech"
        assert json.loads(request.content) == {
            "input": "a" * 120,
            "model": "turbo-b2d0a13a-sgl-75fb48d6",
            "seed": 42,
            "response_format": "wav",
            "references": [{"data": base64.b64encode(ref.read_bytes()).decode()}],
        }
        return httpx.Response(
            200,
            content=audio,
            headers={
                "Content-Type": "audio/wav",
                "X-Finish-Reason": "stop",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        result = await SGLangTurboService(client).synthesize_to_file(
            SpeechSynthesisRequest("a" * 120, "reader", reference_audio=ref),
            tmp_path / "output.wav",
        )
    assert result.path.read_bytes() == audio
    assert result.duration_seconds == 0.01
    assert result.backend == "chatterbox-turbo-sglang"


@pytest.mark.asyncio
async def test_invalid_requests_and_responses_preserve_output(tmp_path: Path) -> None:
    output = tmp_path / "output.wav"
    output.write_bytes(_wav(120000))
    request = SpeechSynthesisRequest("Hello.", "reader")
    for reason, body in (("length", _wav(10)), ("stop", _wav(10)[:-1])):
        response = httpx.Response(
            200,
            content=body,
            headers={
                "Content-Type": "audio/wav",
                "X-Finish-Reason": reason,
            },
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _, response=response: response)
        ) as client:
            service = SGLangTurboService(client)
            with pytest.raises(ArtifactError):
                await service.synthesize_to_file(request, output, overwrite=True)
            for invalid in (
                SpeechSynthesisRequest("a" * 121, "reader"),
                SpeechSynthesisRequest("Hello.", "reader", reference_audio=output),
            ):
                with pytest.raises(ValidationError):
                    await service.synthesize_to_file(invalid, output, overwrite=True)
    assert output.read_bytes() == _wav(120000)
