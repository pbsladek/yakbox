from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import pytest

import yakbox.audio.assemble as assembly
import yakbox.audio.inspect as inspection
import yakbox.audio.master as mastering
from yakbox.audio.crop import (
    crop_aligned_wav,
    detect_speech_regions,
    inspect_signal_quality,
    inspect_speech_islands,
)
from yakbox.audio.splice import FrameReplacement, splice_wav_regions
from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError


@pytest.fixture
def silent_clip(tmp_path: Path) -> Path:
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", ""))
        writer.writeframes(bytes(800))
    return source


@pytest.mark.parametrize(
    ("operation", "issue"),
    [
        ("channels", "channels"),
        ("precision", "bit depth"),
        ("peak", "true_peak"),
        ("speed", "Playback speed"),
        ("quality", "MP3 quality"),
        ("track", "total track count"),
    ],
)
def test_invalid_encoding_options_leave_destination_intact(
    silent_clip: Path, operation: str, issue: str
) -> None:
    dest = silent_clip.with_name("distribution")
    dest.write_bytes(b"previous")
    with pytest.raises(ValidationError, match=issue):
        match operation:
            case "channels":
                mastering.master_wav(silent_clip, dest, channels=3)
            case "precision":
                mastering.master_wav(silent_clip, dest, bit_depth=8)
            case "peak":
                mastering.master_wav(silent_clip, dest, true_peak_dbfs=1)
            case "speed":
                mastering.retime_wav(silent_clip, dest, float("nan"))
            case "quality":
                mastering.encode_mp3(silent_clip, dest, quality=10)
            case _:
                mastering.encode_mp3(silent_clip, dest, track=3, track_total=2)
    assert dest.read_bytes() == b"previous"


def test_retiming_silence_keeps_requested_number_of_frames(silent_clip: Path) -> None:
    destination = silent_clip.with_name("fast.wav")
    mastering.retime_wav(silent_clip, destination, 2)
    with wave.open(str(destination), "rb") as audio:
        assert audio.getnframes() == 200
        assert not any(audio.readframes(200))


def test_damaged_wav_is_rejected_before_encoding(silent_clip: Path) -> None:
    destination = silent_clip.with_name("new.wav")
    silent_clip.write_bytes(silent_clip.read_bytes()[:-2])
    with pytest.raises(ArtifactError, match="declared frame count"):
        mastering.retime_wav(silent_clip, destination, 2)
    silent_clip.write_bytes(b"bad")
    with pytest.raises(ArtifactError, match="readable PCM"):
        mastering.retime_wav(silent_clip, destination, 1)
    with pytest.raises(ArtifactError, match="integer PCM"):
        mastering.encode_flac(silent_clip, destination)
    assert not destination.exists()


def test_flac_rejects_pcm_that_would_lose_precision(silent_clip: Path) -> None:
    with wave.open(str(silent_clip), "wb") as writer:
        writer.setparams((1, 4, 8000, 0, "NONE", ""))
        writer.writeframes(bytes(4))
    destination = silent_clip.with_suffix(".flac")
    with pytest.raises(ArtifactError, match="24 bits"):
        mastering.encode_flac(silent_clip, destination)
    assert not destination.exists()


@pytest.mark.parametrize("operation", ["master", "assembly", "probe", "quality"])
@pytest.mark.parametrize("failure", ["timeout", "missing", "nonzero"])
def test_media_failures_are_reported_without_publishing_partial_audio(
    silent_clip: Path, monkeypatch: pytest.MonkeyPatch, operation: str, failure: str
) -> None:
    dest = silent_clip.with_name("output.m4b" if operation == "assembly" else "out.wav")
    dest.write_bytes(b"old master")
    original = inspection.run_command

    def failed(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if operation == "quality" and command[0] == "ffprobe":
            return original(command, timeout=10)
        if operation in {"assembly", "master"}:
            Path(command[-1]).write_bytes(b"partial encoded output")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 1)
        if failure == "missing":
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 1, "", "codec failed")

    module = {"master": mastering, "assembly": assembly}.get(operation, inspection)
    monkeypatch.setattr(module, "run_command", failed)
    message = {
        "timeout": "timed out",
        "missing": "Cannot start",
        "nonzero": "codec failed",
    }
    with pytest.raises(ArtifactError, match=message[failure]):
        match operation:
            case "master":
                mastering.master_wav(silent_clip, dest, overwrite=True)
            case "assembly":
                assembly.assemble_m4b(
                    (silent_clip,), dest, title="Book", overwrite=True
                )
            case "quality":
                inspection.inspect_audio(
                    silent_clip, quality=inspection.AudioQualityPolicy()
                )
            case _:
                inspection.inspect_audio(silent_clip)
    assert dest.read_bytes() == b"old master"
    assert set(dest.parent.iterdir()) == {dest, silent_clip}


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("not JSON", "Invalid FFprobe response"),
        ("[]", "Invalid FFprobe response"),
        (
            json.dumps(
                {
                    "streams": [{"sample_rate": 8000, "channels": 1}],
                    "format": {"duration": "nan"},
                }
            ),
            "non-finite duration",
        ),
        (
            json.dumps(
                {
                    "streams": [{"sample_rate": 8000, "channels": 1}],
                    "format": {"duration": 1, "bit_rate": "unknown"},
                }
            ),
            "invalid integer",
        ),
    ],
)
def test_probe_rejects_invalid_tool_output(
    silent_clip: Path, monkeypatch: pytest.MonkeyPatch, response: str, message: str
) -> None:
    monkeypatch.setattr(
        inspection,
        "run_command",
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, response, ""),
    )
    with pytest.raises(ArtifactError, match=message):
        inspection.inspect_audio(silent_clip)


def test_probe_reports_all_invalid_media_properties(
    silent_clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = {
        "streams": [{"sample_rate": 0, "channels": 5}],
        "format": {"duration": "0", "size": 1},
    }
    monkeypatch.setattr(
        inspection,
        "run_command",
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, json.dumps(data), ""),
    )
    result = inspection.inspect_audio(silent_clip)
    assert not result.valid
    assert result.issues == (
        "duration is not positive",
        "container format is missing",
        "audio codec is missing",
        "sample rate is not positive",
        "unexpected channel count: 5",
        "reported size differs from the audio file",
    )


def test_tool_discovery_identifies_missing_audio_dependency(
    silent_clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inspection.shutil, "which", lambda _: None)
    with pytest.raises(BackendUnavailableError, match="FFprobe"):
        inspection.inspect_audio(silent_clip)
    dest = silent_clip.with_name("out")
    with pytest.raises(BackendUnavailableError, match="FFmpeg"):
        mastering.master_wav(silent_clip, dest)
    with pytest.raises(BackendUnavailableError, match="FFmpeg"):
        assembly.assemble_m4b((silent_clip,), dest, title="Book")


def test_assembly_refuses_incomplete_or_ambiguous_inputs(silent_clip: Path) -> None:
    dest = silent_clip.with_name("release.m4b")
    missing = silent_clip.with_name("absent")
    for chapters, message in [
        ((), "At least one chapter"),
        ((missing,), "Missing chapter"),
        ((silent_clip, silent_clip), "duplicates"),
    ]:
        with pytest.raises(ArtifactError, match=message):
            assembly.assemble_m4b(chapters, dest, title="Book")
    with pytest.raises(ArtifactError, match="chapter_titles"):
        assembly.assemble_m4b((silent_clip,), dest, title="Book", chapter_titles=())
    with pytest.raises(ArtifactError, match="cover"):
        assembly.assemble_m4b((silent_clip,), dest, title="Book", cover=missing)
    assert list(dest.parent.iterdir()) == [silent_clip]
    dest.touch()
    with pytest.raises(ArtifactError, match="already exists"):
        assembly.assemble_m4b((silent_clip,), dest, title="Book")
    with pytest.raises(ArtifactError, match="already exists"):
        mastering.master_wav(silent_clip, dest)
    with pytest.raises(ArtifactError, match="missing or empty"):
        inspection.inspect_audio(dest)
    with pytest.raises(ArtifactError, match="missing or empty"):
        mastering.encode_mp3(dest, missing)


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([], "at least one replacement"),
        ([("a", 1, 3), ("a", 3, 5)], "IDs must be unique"),
        ([("a", 0, 60), ("b", 20, 100)], "intervals overlap"),
        ([("a", 390, 410)], "outside the base WAV"),
        ([("", 0, 2)], "identity and interval"),
        ([("a", 2, 2)], "identity and interval"),
    ],
)
def test_splice_rejects_ambiguous_or_impossible_frame_assignments(
    silent_clip: Path, items: list[tuple[str, int, int]], message: str
) -> None:
    dest = silent_clip.with_name("patched.wav")
    with pytest.raises(ArtifactError, match=message):
        parts = tuple(
            FrameReplacement(identity, start, end, silent_clip)
            for identity, start, end in items
        )
        splice_wav_regions(silent_clip, parts, dest)
    assert not dest.exists()


def test_splice_requires_readable_compatible_sound_for_each_replacement(
    silent_clip: Path,
) -> None:
    replacement = silent_clip.with_name("replacement.wav")
    dest = silent_clip.with_name("output.wav")
    dest.write_bytes(b"previous")
    item = FrameReplacement("r", 100, 200, replacement)
    with pytest.raises(ArtifactError, match="Cannot process PCM WAV"):
        splice_wav_regions(replacement, (item,), dest, overwrite=True)
    with pytest.raises(ArtifactError, match="Cannot read PCM WAV"):
        splice_wav_regions(silent_clip, (item,), dest, overwrite=True)
    with wave.open(str(replacement), "wb") as output:
        output.setparams((2, 2, 8000, 0, "NONE", ""))
        output.writeframes(bytes(80))
    with pytest.raises(ArtifactError, match="formats are incompatible"):
        splice_wav_regions(silent_clip, (item,), dest, overwrite=True)
    assert dest.read_bytes() == b"previous"


def test_acoustic_detectors_reject_empty_and_truncated_pcm(silent_clip: Path) -> None:
    none = inspect_speech_islands(silent_clip)
    assert none.primary_island is None and none.regions == none.islands == ()
    silent_clip.write_bytes(silent_clip.read_bytes()[:-1])
    with pytest.raises(ArtifactError, match="truncated frame data"):
        detect_speech_regions(silent_clip)
    with wave.open(str(silent_clip), "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", ""))
    with pytest.raises(ArtifactError, match="Unsupported PCM"):
        detect_speech_regions(silent_clip)
    with pytest.raises(ArtifactError, match="empty frame data"):
        inspect_signal_quality(silent_clip)
    silent_clip.write_bytes(b"bad")
    with pytest.raises(ArtifactError, match="Cannot read PCM"):
        detect_speech_regions(silent_clip)
    with pytest.raises(ArtifactError, match="Cannot read PCM"):
        inspect_signal_quality(silent_clip)


def test_crop_preserves_unsigned_8_bit_pcm(silent_clip: Path) -> None:
    with wave.open(str(silent_clip), "wb") as writer:
        writer.setparams((1, 1, 8000, 0, "NONE", ""))
        writer.writeframes(bytes([192]) * 400)
    dest = silent_clip.with_name("cut.wav")
    with pytest.raises(ArtifactError, match="outside the source"):
        crop_aligned_wav(
            silent_clip,
            dest,
            start_seconds=0,
            end_seconds=1,
            pre_roll_ms=0,
            post_roll_ms=0,
            fade_ms=0,
        )
    crop_aligned_wav(
        silent_clip,
        dest,
        start_seconds=0.01,
        end_seconds=0.02,
        pre_roll_ms=0,
        post_roll_ms=0,
        fade_ms=0,
        zero_crossing_window_ms=0,
    )
    with wave.open(str(dest)) as reader:
        assert reader.getsampwidth() == 1
        assert reader.readframes(80) == bytes([192]) * 80
