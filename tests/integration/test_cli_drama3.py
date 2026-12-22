import io
import json
import wave
from pathlib import Path

import httpx
import respx
from tests.support.cli import invoke_json


def test_drama3_single_narrator_plan_is_offline() -> None:
    manifest = Path(__file__).parents[2] / "examples/tiny-book/yakbox.drama3.toml"
    plan = invoke_json("plan", "--manifest", str(manifest), "--chapter", "1")
    assert plan["profile"] == "drama3"
    assert len({node["chapter_id"] for node in plan["nodes"]}) == 1


def test_opt_in_profile_sends_local_speech_and_emits_audio(
    book_workspace: Path, tmp_path: Path
) -> None:
    path = book_workspace / "yakbox.toml"
    with path.open("a") as stream:
        stream.write(
            '\n[profiles.fish]\nbackend="drama3"\nmodel_name="test-revision"\n'
            'direction="softly"\ntemperature=0.8\ntop_k=20\ntop_p=0.9\n'
        )
    output = tmp_path / "fish.wav"
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(bytes(256))
    with respx.mock() as router:
        route = router.post("http://127.0.0.1:8000/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=buffer.getvalue())
        )
        invoke_json(
            "audio",
            "speak",
            "Hello.",
            "--manifest",
            str(path),
            "--profile",
            "fish",
            "--out",
            str(output),
        )
    assert json.loads(route.calls.last.request.content) == {
        "input": "[softly] Hello.",
        "model": "test-revision",
        "response_format": "wav",
        "temperature": 0.8,
        "top_k": 20,
        "top_p": 0.9,
    }
    assert output.read_bytes() == buffer.getvalue()


def test_turbo_example_plans_and_renders_through_loopback(tmp_path: Path) -> None:
    manifest = Path(__file__).parents[2] / "examples/tiny-book/yakbox.sglang-turbo.toml"
    profile = "chatterbox-turbo-sglang"
    plan = invoke_json("plan", "--manifest", str(manifest), "--chapter", "1")
    assert plan["profile"] == profile
    output = tmp_path / "turbo.wav"
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(bytes(256))
    with respx.mock() as router:
        route = router.post("http://127.0.0.1:18764/v1/audio/speech").mock(
            return_value=httpx.Response(
                200,
                headers={"X-Finish-Reason": "stop", "Content-Type": "audio/wav"},
                content=buffer.getvalue(),
            )
        )
        invoke_json(
            "audio",
            "speak",
            "Hello.",
            "--manifest",
            str(manifest),
            "--profile",
            profile,
            "--out",
            str(output),
        )
    assert json.loads(route.calls.last.request.content)["input"] == "Hello."
    assert output.read_bytes() == buffer.getvalue()


def test_speak_retries_detached_ending_without_exposing_partial_output(
    book_workspace: Path, tmp_path: Path
) -> None:
    path = book_workspace / "yakbox.toml"
    with path.open("a") as stream:
        stream.write('\n[profiles.fish]\nbackend="drama3"\nmodel_name="local"\n')
    output = tmp_path / "take.wav"
    body = b"\0\x20" * 44100 + bytes(44100)
    replies = []
    for pcm in (body + b"\0\x10" * 4410, body):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(pcm)
        replies.append(
            httpx.Response(
                200, content=buffer.getvalue(), headers={"X-Finish-Reason": "stop"}
            )
        )
    with respx.mock() as router:
        route = router.post("http://127.0.0.1:8000/v1/audio/speech").mock(
            side_effect=replies
        )
        invoke_json(
            "audio",
            "speak",
            "Hello.",
            "--manifest",
            str(path),
            "--profile",
            "fish",
            "--out",
            str(output),
        )
    assert route.call_count == 2
    assert output.read_bytes() == replies[-1].content
