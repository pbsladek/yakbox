"""No model download, subprocess inference or manuscript logging in unit tests."""

import json
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from yakbox.errors import ArtifactError, BackendUnavailableError, WorkerProtocolError
from yakbox.speech import native_whisper as native
from yakbox.speech.native_whisper import Clip, Differences, NativeWhisper
from yakbox.speech.pacing import speech_bounds


def _audio(path: Path, *, rate: int = 16000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", ""))
        # Two seconds including 100 ms of leading and 200 ms of trailing silence.
        wav.writeframes(
            bytes(rate // 5) + b"\x10\x10" * (17 * rate // 10) + bytes(rate * 2 // 5)
        )


@pytest.fixture
def whisper(tmp_path: Path) -> NativeWhisper:
    binary = tmp_path / "whisper_transcribe"
    binary.write_bytes(b"executable")
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights.safetensors").write_bytes(b"weights")
    return NativeWhisper(binary, model)


def test_per_clip_cache_tracks_actual_audio_and_all_review_inputs(
    tmp_path: Path, whisper: NativeWhisper, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "raw.wav"
    _audio(audio)
    clips = [Clip("a", "Quiet night", 0, 1), Clip("b", "Dear Mara", 1, 2)]
    calls = []

    def run(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert timeout > 0
        assert command[:4] == [
            str(whisper.binary),
            "--model-path",
            str(whisper.model),
            "--language",
        ]
        for name in command[5:]:
            with wave.open(name) as reader:
                assert reader.getframerate() == reader.getnframes() == 16000
                assert reader.getnchannels() == 1 and reader.getsampwidth() == 2
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="\n".join(
                json.dumps(
                    {"file": name, "text": "Dear Marah", "finish_reason": "stop"}
                )
                for name in command[5:]
            ),
        )

    cache = tmp_path / "review"
    aliases = {"mara": ("marah",)}
    monkeypatch.setattr(native, "run_command", run)

    def review(language: str = "en-GB") -> native.Evidence:
        return whisper.review(
            audio, clips, cache_root=cache, language=language, aliases=aliases
        )

    result = review()
    assert result.cached == 0
    assert result.differences == {"a": Differences(0, 0, 2), "b": Differences(0, 0, 0)}
    assert review().cached == 2
    assert len(calls) == 1 and calls[0][4] == "en"
    assert not any(Path(name).exists() for name in calls[0][5:])
    assert all("Dear" not in f.read_text() for f in cache.iterdir())
    next(cache.iterdir()).write_text('{"changed":true}')
    assert review().cached == 1
    clips[0] = replace(clips[0], text="Dear Mara")
    assert review().cached == 1
    with audio.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    assert review().cached == 1
    assert review("fr").cached == 0
    aliases.clear()
    assert review().cached == 0
    whisper.binary.write_bytes(b"version2")
    assert review().cached == 0
    (whisper.model / "weights.safetensors").write_bytes(b"revision2")
    assert review().cached == 0


@pytest.mark.parametrize(
    "failure", ["missing", "truncated", "wrong_file", "bad_json", "exit", "timeout"]
)
def test_worker_faults_redact_transcript_and_leave_no_evidence(
    tmp_path: Path,
    whisper: NativeWhisper,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    audio = tmp_path / "chapter.wav"
    _audio(audio)

    def run(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        if failure == "timeout":
            raise subprocess.TimeoutExpired("secret", timeout)
        line = json.dumps(
            {
                "file": "wrong" if failure == "wrong_file" else command[-1],
                "text": "secret",
                "finish_reason": "length" if failure == "truncated" else "stop",
            }
        )
        output = {"missing": "", "bad_json": "secret"}.get(failure, line)
        return subprocess.CompletedProcess(
            command, int(failure == "exit"), stdout=output, stderr="secret"
        )

    monkeypatch.setattr(native, "run_command", run)
    with pytest.raises((WorkerProtocolError, BackendUnavailableError)) as error:
        whisper.review(
            audio,
            [Clip("a", "secret", 0, 1)],
            cache_root=tmp_path / "review",
            language="en",
            aliases={},
        )
    assert "secret" not in str(error.value)
    assert not (tmp_path / "review").exists()


def test_measure_speech_and_resample_isolated_clips(
    tmp_path: Path, whisper: NativeWhisper, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "chapter.wav"
    _audio(audio, rate=44100)
    with wave.open(str(audio)) as source:
        assert speech_bounds(source, 0, 2) == pytest.approx((0.1, 1.8))
        assert speech_bounds(source, 0, 0.09) is None

    def batch(_self: NativeWhisper, paths: list[Path], _language: str) -> list[str]:
        with wave.open(str(paths[0])) as source:
            assert source.getframerate() == 16000
            assert source.getnframes() == 32000
        return ["He ran"]

    monkeypatch.setattr(NativeWhisper, "_batch", batch)
    clip = Clip("a", "He ran away", 0, 2)
    for _ in range(2):
        evidence = whisper.review(
            audio, [clip], cache_root=None, language="en", aliases={}
        )
        assert evidence.cached == 0
        assert evidence.differences["a"] == Differences(1, 0, 0)
    with pytest.raises(ArtifactError, match="span"):
        whisper.review(
            audio, [replace(clip, end=5)], cache_root=None, language="en", aliases={}
        )
    _audio(audio, channels=2)
    with pytest.raises(ArtifactError, match="mono"):
        whisper.review(audio, [clip], cache_root=None, language="en", aliases={})


def test_typography_and_approved_spellings_are_not_extra_words() -> None:
    assert (
        native._compare(
            "Mara's well-lit room",
            "Marah\N{RIGHT SINGLE QUOTATION MARK}s well lit room",
            {"mara": ("marah",)},
        ).total
        == 0
    )
    assert native._compare("He went home", "He went went home", {}) == Differences(
        0, 1, 0
    )
