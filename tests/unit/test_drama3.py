import base64
import io
import json
import wave
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError
from yakbox.speech import drama3
from yakbox.speech.drama3 import Drama3Service
from yakbox.speech.fingerprints import speech_request_fingerprint
from yakbox.speech.models import AudioFormat, Drama3Options, SpeechSynthesisRequest


def _wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 44100, 0, "NONE", ""))
        audio.writeframes(bytes(256))
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_drama3_conditions_and_commits_wav(tmp_path: Path) -> None:
    audio = _wav()
    reference = tmp_path / "voice.wav"
    reference.write_bytes(audio)
    options = Drama3Options("pinned", direction="softly", reference_text="Hello.")
    request = SpeechSynthesisRequest(
        "Welcome.", "narrator", "drama3", reference_audio=reference, drama3=options
    )

    def serve(http: httpx.Request) -> httpx.Response:
        assert str(http.url) == "http://127.0.0.1:8000/v1/audio/speech"
        payload = json.loads(http.content)
        assert payload == {
            "input": "[softly] Welcome.",
            "model": "pinned",
            "response_format": "wav",
            "references": [
                {"data": base64.b64encode(audio).decode(), "text": "Hello."}
            ],
        }
        return httpx.Response(200, content=audio)

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        artifact = await Drama3Service(client).synthesize_to_file(
            request, tmp_path / "out.wav"
        )
    assert artifact.path.read_bytes() == audio
    for changed in (
        replace(options, model_name="other"),
        replace(options, direction="brightly"),
        replace(options, reference_text="Good morning."),
    ):
        assert speech_request_fingerprint(request) != speech_request_fingerprint(
            replace(request, drama3=changed)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 503])
async def test_drama3_preserves_output_on_failure(tmp_path: Path, status: int) -> None:
    output = tmp_path / "chapter.wav"
    output.write_bytes(b"original")
    request = SpeechSynthesisRequest(
        "Private manuscript.", "narrator", "drama3", drama3=Drama3Options("pinned")
    )
    transport = httpx.MockTransport(
        lambda _: httpx.Response(status, content=b"Private manuscript.")
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises((ArtifactError, BackendUnavailableError)) as failure:
            await Drama3Service(client).synthesize_to_file(
                request, output, overwrite=True
            )
    assert "Private manuscript" not in str(failure.value)
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize(
    "options",
    [
        Drama3Options("pinned"),
        Drama3Options("pinned", port=1, temperature=0.7, top_p=0.85, top_k=20),
    ],
)
def test_sampling_and_connection_identity(options: Drama3Options) -> None:
    request = SpeechSynthesisRequest("Hello.", "narrator", "drama3", drama3=options)
    identity = speech_request_fingerprint(request)
    assert (
        speech_request_fingerprint(
            replace(request, drama3=replace(options, port=65535))
        )
        == identity
    )
    assert (
        speech_request_fingerprint(replace(request, drama3=replace(options, top_k=10)))
        != identity
    )


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("port", 65536),
        ("port", 0),
        ("model_name", " "),
        ("reference_text", "x" * 1025),
        ("direction", "too [many] tags"),
        ("direction", "x" * 257),
        ("temperature", float("nan")),
        ("temperature", 0),
        ("top_p", 1.01),
        ("top_k", 0),
    ],
)
def test_invalid_synthesis_controls(field: str, bad_value: object) -> None:
    with pytest.raises(ValidationError):
        replace(Drama3Options("pinned"), **{field: bad_value})


@pytest.mark.asyncio
async def test_drama3_connection_failure_is_actionable(tmp_path: Path) -> None:
    def unavailable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    request = SpeechSynthesisRequest(
        "Hello.", "narrator", "drama3", drama3=Drama3Options("pinned")
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(unavailable)) as client:
        with pytest.raises(BackendUnavailableError, match="local Drama 3 server"):
            await Drama3Service(client).synthesize_to_file(
                request, tmp_path / "out.wav"
            )


@pytest.mark.asyncio
async def test_drama3_rejects_invalid_audio_and_requests(tmp_path: Path) -> None:
    options = Drama3Options("pinned")
    request = SpeechSynthesisRequest("Hello.", "narrator", "drama3", drama3=options)
    output = tmp_path / "out.wav"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200))
    ) as client:
        service = Drama3Service(client)
        for invalid in (
            replace(request, drama3=None),
            replace(request, output_format=AudioFormat.MP3),
            replace(request, text="a" * 4097),
            replace(request, reference_audio=output),
        ):
            with pytest.raises(ValidationError):
                await service.synthesize_to_file(invalid, output)
        ref = tmp_path / "ref.wav"
        conditioned = replace(
            request,
            reference_audio=ref,
            drama3=replace(options, reference_text="Hello."),
        )
        with pytest.raises(ArtifactError, match="Cannot read"):
            await service.synthesize_to_file(conditioned, output)
        ref.write_bytes(_wav()[:-20])
        with pytest.raises(ArtifactError, match="incomplete"):
            await service.synthesize_to_file(conditioned, output)
        ref.write_bytes(bytes(3_000_000))
        with pytest.raises(ValidationError, match="30 seconds"):
            await service.synthesize_to_file(conditioned, output)
        with wave.open(str(ref), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(256))
        with pytest.raises(ArtifactError, match=r"44.1 kHz"):
            await service.synthesize_to_file(conditioned, output)
    assert not output.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["length", "cancelled", "unknown", ""])
async def test_even_a_valid_wav_cannot_publish_a_cutoff_take(
    tmp_path: Path, reason: str
) -> None:
    output = tmp_path / "keep.wav"
    output.write_bytes(b"approved")
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200, headers={"X-Finish-Reason": reason}, content=_wav()
        )
    )
    request = SpeechSynthesisRequest(
        "Hello.", "narrator", "drama3", drama3=Drama3Options("pinned")
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(ArtifactError, match="stopped early"):
            await Drama3Service(client).synthesize_to_file(
                request, output, overwrite=True
            )
    assert output.read_bytes() == b"approved"


@pytest.mark.asyncio
async def test_drama3_reuses_only_the_same_reference_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voice = tmp_path / "ref.wav"
    voice.write_bytes(_wav())
    sent = []
    original = base64.b64encode
    encoded = []

    def encode(raw: bytes) -> bytes:
        encoded.append(raw)
        return original(raw)

    def serve(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["references"][0])
        return httpx.Response(200, headers={"X-Finish-Reason": "stop"}, content=_wav())

    monkeypatch.setattr(base64, "b64encode", encode)
    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        service = Drama3Service(client)
        for i, text in enumerate(["First", "Revised", "New"]):
            if text == "New":
                voice.write_bytes(_wav()[:-1] + b"x")
            request = SpeechSynthesisRequest(
                "Hello.",
                "narrator",
                "drama3",
                reference_audio=voice,
                drama3=Drama3Options("pinned", reference_text=text),
            )
            await service.synthesize_to_file(request, tmp_path / f"{i}.wav")
    assert encoded == [_wav(), voice.read_bytes()]
    assert sent[0]["data"] == sent[1]["data"] != sent[2]["data"]
    assert [item["text"] for item in sent] == ["First", "Revised", "New"]


@pytest.mark.asyncio
async def test_alternating_cast_reuses_references_and_bounds_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drama3, "_REFERENCE_CACHE_SIZE", 2)
    voices = [tmp_path / f"{i}.wav" for i in range(3)]
    for i, voice in enumerate(voices):
        voice.write_bytes(_wav()[:-1] + bytes([i]))
    calls = []
    original = drama3._encoded_reference

    def encode(path: Path, digest: str) -> str:
        calls.append(path)
        return original(path, digest)

    monkeypatch.setattr(drama3, "_encoded_reference", encode)
    async with httpx.AsyncClient() as client:
        service = Drama3Service(client)
        for i in [0, 1, 0, 2, 0, 1]:
            result = service._reference(voices[i], str(i))
            assert result["text"] == str(i)
            assert base64.b64decode(result["data"]) == voices[i].read_bytes()
    assert calls == [voices[i] for i in [0, 1, 2, 1]]
