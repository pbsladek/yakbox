from __future__ import annotations

import json
import math
import struct
import tomllib
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import pytest
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox import direct_batch
from yakbox._files import sha256_file
from yakbox.audio import inspect_audio
from yakbox.audio.processes import run_command
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.planner import plan_audiobook
from yakbox.audiobook.sources import normalize_manifest
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest, TextToSpeechService
from yakbox.speech.services import FakeSpeechService


def _record_speech(monkeypatch: pytest.MonkeyPatch) -> list[SpeechSynthesisRequest]:
    requests: list[SpeechSynthesisRequest] = []
    original = FakeSpeechService.synthesize_to_file

    async def synthesize(
        self: FakeSpeechService,
        request: SpeechSynthesisRequest,
        path: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        requests.append(request)
        return await original(self, request, path, overwrite=overwrite)

    monkeypatch.setattr(FakeSpeechService, "synthesize_to_file", synthesize)
    return requests


def test_single_voice_target_uses_edition_profile_and_retains_attribution(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    with manifest_path.open("a", encoding="utf-8") as stream:
        stream.write("""
[voices.mara]
display_name = "Mara"
rights_basis = "not_applicable"

[profiles.mara]
backend = "fake"
voice = "mara"

[targets.solo]
profile = "mara"
output_root = "build/solo"
single_voice = true

[characters.narrator]
profile = "default"

[characters.mara]
profile = "mara"

[dialogue]
strip_attribution_tags = true
""")
    validate_contract("audiobook-manifest", tomllib.loads(manifest_path.read_text()))
    (book_workspace / "source/book.md").write_text(
        "# Opening\n\nThe room went quiet.\n\n"
        "<!-- yakbox:speech:speaker name=mara -->\n"
        "“Leave the window open,” Mara whispered.\n"
    )
    manifest = load_manifest(manifest_path)
    base = normalize_manifest(manifest)
    solo = plan_audiobook(manifest, base, target_name="solo")
    assert solo.profile == "mara"
    assert solo.document_sha256 != base.sha256
    requests = _record_speech(monkeypatch)
    args = ("build", "--manifest", str(manifest_path), "--through", "synthesize")
    invoke_json(*args)
    assert {item.voice for item in requests} == {"narrator", "mara"}
    assert all("Mara whispered" not in item.text for item in requests)
    requests.clear()
    invoke_json(*args, "--target", "solo")
    assert {item.voice for item in requests} == {"mara"}
    assert any("Mara whispered" in item.text for item in requests)
    assert inspect_audio(book_workspace / "build/solo/raw/0001-opening.wav").valid


def test_stable_chapter_ids_reuse_audio_after_rename_and_reorder(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = book_workspace / "source/book.md"
    source.write_text(
        "# Opening {#opening}\n\nWelcome to the story.\n\n"
        "<!-- yakbox:speech:pause ms=200 -->\n\nLet's begin.\n\n"
        "# Closing {#closing}\n\nThank you for listening.\n"
    )
    args = ("build", "--manifest", str(book_workspace / "yakbox.toml"))
    invoke_json(*args)
    requests = _record_speech(monkeypatch)
    output = book_workspace / "build/yakbox"
    before = sha256_file(output / "raw/opening.wav")
    source.write_text(
        "# Closing {#closing}\n\nThank you for listening.\n\n"
        "# A New Opening {#opening}\n\nWelcome to the story.\n\n"
        "<!-- yakbox:speech:pause ms=200 -->\n\nLet's begin.\n"
    )
    build = invoke_json(*args)
    assert requests == []
    assert "opening:synthesize" in build["reused_nodes"]
    assert "closing:synthesize" in build["reused_nodes"]
    assert sha256_file(output / "raw/opening.wav") == before
    tags = _ffmpeg_output(
        "ffprobe",
        "-show_entries",
        "format_tags=title,track",
        "-of",
        "json",
        str(output / "release/mp3/opening.mp3"),
    )
    assert json.loads(tags)["format"]["tags"] == {
        "title": "A New Opening",
        "track": "2/2",
    }


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        ("{#same}", "Duplicate chapter ID"),
        ("{#../outside}", "chapter ID must start"),
    ],
)
def test_chapter_id_rejects_duplicates_and_unsafe_values(
    book_workspace: Path, suffix: str, message: str
) -> None:
    (book_workspace / "source/book.md").write_text(
        f"# One {{#same}}\n\nFirst sentence.\n\n# Two {suffix}\n\nSecond sentence.\n"
    )
    assert (
        message
        in invoke_json(
            "check", "--manifest", str(book_workspace / "yakbox.toml"), expect=1
        )["message"]
    )


def test_edition_pause_changes_join_timing_and_reuses_speech(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Pauses\n\nThis first sentence fills most of the space. "
        "This second sentence also fills most of the space.\n\n"
        "A third paragraph.\n\n<!-- yakbox:speech:pause ms=150 -->\n\n"
        "A final paragraph.\n"
    )
    path.write_text(path.read_text().replace("chunk_chars = 100", "chunk_chars = 52"))
    args = ("build", "--manifest", str(path), "--through", "synthesize")
    invoke_json(*args)
    joined = book_workspace / "build/yakbox/raw/0001-pauses.wav"
    with wave.open(str(joined), "rb") as reader:
        baseline, rate = reader.getnframes(), reader.getframerate()
    requests = _record_speech(monkeypatch)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\nsentence_pause_ms = 610\n")
    manifest = load_manifest(path)
    plan = plan_audiobook(manifest, normalize_manifest(manifest))
    assert plan.nodes[0].chunk_boundaries == (
        "sentence",
        "paragraph",
        "paragraph",
        "explicit_pause",
        "paragraph",
    )
    invoke_json(*args)
    with wave.open(str(joined), "rb") as reader:
        assert reader.getnframes() - baseline == round(0.51 * rate)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("paragraph_pause_ms = 860\n")
    invoke_json(*args)
    assert requests == []
    with wave.open(str(joined), "rb") as reader:
        assert reader.getnframes() - baseline == round(1.12 * rate)


@pytest.fixture
def labeled_release(book_workspace: Path) -> tuple[Path, Path, dict[str, Any]]:
    manifest = book_workspace / "yakbox.toml"
    manifest.write_text(
        manifest.read_text().replace("[book]\n", '[book]\ncover = "cover.png"\n')
    )
    (book_workspace / "source/book.md").write_text(
        "# Opening {#first}\n\nFirst chapter.\n\n"
        "# First Interlude {#interlude}\n\nInterlude chapter.\n\n"
        "# Closing {#last}\n\nFinal chapter.\n"
    )
    _ffmpeg_output(
        "ffmpeg",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=48x48",
        "-frames:v",
        "1",
        "-threads",
        "1",
        str(book_workspace / "cover.png"),
    )
    result = invoke_json(
        "release",
        "publish",
        "--build",
        "--manifest",
        str(manifest),
        "--label",
        "Library edition",
    )
    path = Path(result["release_manifest"])
    snapshot = json.loads(path.read_bytes())
    validate_contract("audiobook-release", snapshot)
    return manifest, path, snapshot


def _ffmpeg_output(tool: str, *arguments: str) -> str:
    run = run_command([tool, "-v", "error", *arguments], timeout=30)
    assert run.returncode == 0, run.stderr
    return run.stdout


def _decoded_digest(path: Path) -> str:
    return _ffmpeg_output(
        "ffmpeg",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-c:a",
        "pcm_s32le",
        "-f",
        "hash",
        "-hash",
        "sha256",
        "-",
    ).strip()


def test_release_labels_and_selected_flac_zip_use_archived_assets(
    labeled_release: tuple[Path, Path, dict[str, Any]],
) -> None:
    manifest, path, snapshot = labeled_release
    assert snapshot["label"] == "Library edition"
    result = invoke_json("release", "list", "--manifest", str(manifest))
    validate_contract("audiobook-release-list", result)
    assert result["releases"][0]["label"] == "Library edition"
    second = invoke_json(
        "release",
        "publish",
        "--manifest",
        str(manifest),
        "--label",
        "Author edition",
    )
    assert json.loads(Path(second["release_manifest"]).read_bytes())["label"] == (
        "Author edition"
    )
    released_cover = (path.parent / snapshot["book"]["cover_path"]).read_bytes()
    (manifest.parent / "cover.png").unlink()
    (manifest.parent / "source/book.md").unlink()
    assert {
        item["label"]
        for item in invoke_json("release", "list", "--manifest", str(manifest))[
            "releases"
        ]
    } == {"Library edition", "Author edition"}
    destination = manifest.parent / "delivery.zip"
    options = ("release", "export", snapshot["release_id"], "--manifest", str(manifest))
    result = invoke_json(
        *options,
        "--format",
        "flac",
        "--chapter",
        "3,first",
        "--include-cover",
        "--playlist",
        "--out",
        str(destination),
    )
    assert result["files"] == ["first.flac", "last.flac"]
    assert result["cover"] == "cover.png"
    with ZipFile(destination) as archive:
        assert set(archive.namelist()) == {
            "first.flac",
            "last.flac",
            "cover.png",
            "playlist.m3u8",
            "SHA256SUMS",
        }
        assert archive.read("cover.png") == released_cover
        assert archive.read("playlist.m3u8") == b"#EXTM3U\n./first.flac\n./last.flac\n"
        extracted = manifest.parent / "first.flac"
        extracted.write_bytes(archive.read("first.flac"))
        assert (
            f"{sha256_file(extracted)}  first.flac"
            in archive.read("SHA256SUMS").decode()
        )
    archived_wav = path.parent / "wav/first.wav"
    flac, wav = inspect_audio(extracted), inspect_audio(archived_wav)
    assert flac.codec == "flac"
    assert (flac.sample_rate, flac.channels) == (wav.sample_rate, wav.channels)
    assert _decoded_digest(extracted) == _decoded_digest(archived_wav)
    (path.parent / snapshot["book"]["cover_path"]).write_bytes(b"damaged")
    broken = manifest.parent / "failed-export"
    invoke_json(
        *options, "--include-cover", "--chapter", "1", "--out", str(broken), expect=1
    )
    assert not broken.exists()


def test_label_requires_publication(book_workspace: Path) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    invoke_json("build", "--manifest", manifest, "--label", "Draft", expect=2)
    invoke_json(
        "release", "check", "--manifest", manifest, "--label", "Draft", expect=2
    )
    invoke_json(
        "release",
        "publish",
        "--build",
        "--manifest",
        manifest,
        "--label",
        "  ",
        expect=1,
    )
    assert not (book_workspace / "build").exists()


@pytest.mark.parametrize("output_format", ["wav", "mp3"])
def test_standalone_tts_speed_preserves_pitch(
    book_workspace: Path, output_format: str
) -> None:
    slow = book_workspace / "normal.wav"
    fast = book_workspace / f"fast.{output_format}"
    mode = (
        ("--manifest", str(book_workspace / "yakbox.toml"))
        if output_format == "mp3"
        else ("--backend", "fake")
    )
    args = ("audio", "speak", "A steady tone for testing narration speed. " * 4, *mode)
    invoke_json(*args, "--out", str(slow))
    rendered = invoke_json(
        *args, "--speed", "1.6", "--format", output_format, "--out", str(fast)
    )
    assert rendered["sha256"] == sha256_file(fast)
    original, adjusted = inspect_audio(slow), inspect_audio(fast)
    assert adjusted.duration_seconds == pytest.approx(
        original.duration_seconds / 1.6, abs=0.065
    )
    assert _tone_frequency(fast) == pytest.approx(_tone_frequency(slow), rel=0.03)


def _tone_frequency(path: Path, *, trim: int = 1000) -> float:
    raw_path = path.with_suffix(".pcm")
    _ffmpeg_output(
        "ffmpeg",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        str(raw_path),
    )
    raw = raw_path.read_bytes()
    samples = cast(tuple[int, ...], struct.unpack(f"<{len(raw) // 2}h", raw))
    steady = samples[trim:-trim]
    crossings = sum(a <= 0 < b for a, b in pairwise(steady))
    return crossings * 16_000 / len(steady)


def test_clip_copies_stereo_frames_and_preserves_source(tmp_path: Path) -> None:
    source, output = tmp_path / "original.wav", tmp_path / "clip.wav"
    frames = b"".join(
        struct.pack("<hh", value % 32_000, -(value % 32_000))
        for value in range(128_000)
    )
    with wave.open(str(source), "wb") as writer:
        writer.setparams((2, 2, 8_000, 128_000, "NONE", "not compressed"))
        writer.writeframes(frames)
    checksum = sha256_file(source)
    args = ("audio", "clip", str(source), "--start", "00:01.25", "--out", str(output))
    result = invoke_json(*args, "--end", "00:00:12.5")
    assert result["sha256"] == sha256_file(output)
    with wave.open(str(output), "rb") as reader:
        assert reader.getparams()[:4] == (2, 2, 8_000, 90_000)
        assert reader.readframes(90_001) == frames[40_000:400_000]
    invoke_json(*args, "--end", "20", "--overwrite", expect=1)
    assert sha256_file(output) == result["sha256"]
    invoke_json(
        "audio",
        "clip",
        str(source),
        "--start",
        "0",
        "--end",
        "1",
        "--out",
        str(source),
        "--overwrite",
        expect=1,
    )
    assert sha256_file(source) == checksum


@pytest.mark.parametrize("extension", ["csv", "yaml"])
def test_seed_changes_only_one_batch_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extension: str
) -> None:
    source = tmp_path / f"batch.{extension}"
    out = tmp_path / "out"
    template = (
        "text,output,seed\nOpening,opening.wav,{seed}\nClosing,closing.wav,0\n"
        if extension == "csv"
        else "- text: Opening\n  output: opening.wav\n  seed: {seed}\n"
        "- text: Closing\n  output: closing.wav\n  seed: 0\n"
    )

    @asynccontextmanager
    async def fake_backend(name: str) -> AsyncGenerator[TextToSpeechService]:
        assert name == "chatterbox-local"
        yield FakeSpeechService()

    monkeypatch.setattr(direct_batch, "open_speech_backend", fake_backend)
    requests = _record_speech(monkeypatch)
    source.write_text(template.format(seed=15))
    args = (
        "audio",
        "batch",
        str(source),
        "--backend",
        "chatterbox-local",
        "--out-dir",
        str(out),
    )
    invoke_json(*args)
    assert [item.chatterbox.seed for item in requests if item.chatterbox] == [15, 0]
    requests.clear()
    source.write_text(template.format(seed=16))
    assert invoke_json(*args, "--resume")["reused"] == 1
    assert [item.chatterbox.seed for item in requests if item.chatterbox] == [16]
    assert invoke_json(*args, "--resume")["reused"] == 2
    source.write_text(template.format(seed=2**32))
    assert (
        "seed must be an integer" in invoke_json(*args, "--resume", expect=1)["message"]
    )


def test_short_standalone_tts_can_slow_down_without_changing_pitch(
    tmp_path: Path,
) -> None:
    normal = tmp_path / "normal.wav"
    slower = tmp_path / "slower.wav"
    args = ("audio", "speak", "Hi", "--backend", "fake")
    invoke_json(*args, "--out", str(normal))
    invoke_json(*args, "--out", str(slower), "--speed", "0.5")
    assert inspect_audio(slower).duration_seconds == pytest.approx(
        inspect_audio(normal).duration_seconds * 2, abs=0.001
    )
    assert _tone_frequency(slower, trim=100) == pytest.approx(
        _tone_frequency(normal, trim=100), rel=0.10
    )


def test_fast_short_tts_preserves_sound_at_the_end_of_the_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = FakeSpeechService.synthesize_to_file

    async def trailing_sound(
        service: FakeSpeechService,
        request: SpeechSynthesisRequest,
        path: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        artifact = await original(service, request, path, overwrite=overwrite)
        samples = [0] * 600 + [
            round(14_000 * math.sin(2 * math.pi * index / 8)) for index in range(200)
        ]
        with wave.open(str(path), "wb") as writer:
            writer.setparams((1, 2, 16_000, 800, "NONE", ""))
            writer.writeframes(struct.pack("<800h", *samples))
        return artifact

    monkeypatch.setattr(FakeSpeechService, "synthesize_to_file", trailing_sound)
    output = tmp_path / "fast.wav"
    invoke_json(
        "audio",
        "speak",
        "Hi",
        "--backend",
        "fake",
        "--speed",
        "2",
        "--out",
        str(output),
    )

    with wave.open(str(output), "rb") as reader:
        assert reader.getnframes() == 400
        assert not any(reader.readframes(200))
        assert any(reader.readframes(200))


def test_build_and_repair_timeline_support_localized_titles_and_target_names(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    manifest.write_text(
        manifest.read_text()
        + '\n[targets."Proof V2"]\nextends = "default"\noutput_root = "build/proof"\n'
    )
    (book_workspace / "source/book.md").write_text(
        "# Échos de la nuit\n\nA quiet night.\n\n"
        "# El niño\n\nA short passage.\n\n# 東京\n\nMorning light.\n"
    )
    args = ("--manifest", str(manifest), "--target", "Proof V2")
    result = invoke_json("build", *args)
    assert result["status"] == "complete"
    chapters = invoke_json("project", "chapters", *args)["chapters"]
    assert [item["id"] for item in chapters] == [
        "0001-échos-de-la-nuit",
        "0002-el-niño",
        "0003-東京",
    ]
    for chapter in chapters:
        found = invoke_json("repair", "locate", chapter["id"], "0.05", *args)
        assert found["chunk"]["source"]["start_line"] == chapter["start_line"]
