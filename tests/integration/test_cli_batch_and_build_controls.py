from __future__ import annotations

import hashlib
import json
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import override
from zipfile import ZipFile

import pytest
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox import cli
from yakbox._files import sha256_file
from yakbox.audio.processes import run_command
from yakbox.audiobook import stages
from yakbox.errors import BuildError
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest, TextToSpeechService
from yakbox.speech.services import FakeSpeechService


def test_keep_going_skips_failed_chapter_media_and_finishes_other_chapters(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    (book_workspace / "source/book.md").write_text(
        "# First\n\nOne chapter.\n\n# Second\n\nAnother chapter.\n"
    )
    original = stages.master_wav

    def fail_first(
        source: Path,
        destination: Path,
        *,
        sample_rate: int,
        overwrite: bool,
        loudness_lufs: float,
        true_peak_dbfs: float,
        bit_depth: int,
        channels: int,
    ) -> None:
        if source.stem == "0001-first":
            raise BuildError("Master failed")
        original(
            source,
            destination,
            sample_rate=sample_rate,
            overwrite=overwrite,
            loudness_lufs=loudness_lufs,
            true_peak_dbfs=true_peak_dbfs,
            bit_depth=bit_depth,
            channels=channels,
        )

    with monkeypatch.context() as patch:
        patch.setattr(stages, "master_wav", fail_first)
        failed = invoke_json(
            "release",
            "publish",
            "--build",
            "--manifest",
            manifest,
            "--keep-going",
            expect=1,
        )
    assert failed["build"]["failed_nodes"] == ["0001-first:master"]
    output = book_workspace / "build/yakbox"
    assert not (output / "release/mp3/0001-first.mp3").exists()
    assert (output / "release/mp3/0002-second.mp3").is_file()
    assert not list((output / "release").glob("*/release.json"))
    retried = invoke_json("build", "--manifest", manifest)
    assert "0002-second:encode_mp3" in retried["reused_nodes"]
    assert (output / "release/mp3/0001-first.mp3").is_file()


def test_media_refresh_regenerates_the_requested_stages_and_reuses_narration(
    book_workspace: Path,
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    invoke_json("build", "--manifest", manifest, "--refresh-from", "master", expect=1)
    invoke_json("build", "--manifest", manifest)
    output = book_workspace / "build/yakbox"
    raw = output / "raw/0001-chapter-one.wav"
    master = output / "mastered/0001-chapter-one.wav"
    raw_time, master_time = raw.stat().st_mtime_ns, master.stat().st_mtime_ns
    planned = invoke_json(
        "plan", "--manifest", manifest, "--refresh-from", "encode_mp3"
    )
    assert planned["preflight"]["chapter_work"][0]["pending_stages"] == [
        "encode_mp3",
        "inspect",
    ]
    encoded = invoke_json(
        "build", "--manifest", manifest, "--refresh-from", "encode_mp3"
    )
    assert "0001-chapter-one:encode_mp3" not in encoded["reused_nodes"]
    assert master.stat().st_mtime_ns == master_time
    invoke_json("build", "--manifest", manifest, "--refresh-from", "master")
    assert master.stat().st_mtime_ns > master_time
    assert raw.stat().st_mtime_ns == raw_time


@pytest.mark.parametrize(
    ("extension", "rows"),
    [
        (
            "csv",
            "text,output,profile\nOpening,opening.wav,default\n"
            "Guest reply,reply.wav,guest\n",
        ),
        (
            "yaml",
            "- text: Opening\n  output: opening.wav\n  profile: default\n"
            "- text: Guest reply\n  output: reply.wav\n  profile: guest\n",
        ),
    ],
)
def test_batch_resolves_manifest_profile_per_row(
    book_workspace: Path,
    extension: str,
    rows: str,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("""
[voices.guest]
display_name = "Guest"
rights_basis = "not_applicable"
[profiles.guest]
backend = "fake"
voice = "guest"
sample_rate = 24000
""")
    script = book_workspace / f"lines.{extension}"
    script.write_text(rows)
    out = book_workspace / "batch"
    args = ("audio", "batch", str(script), "--out-dir", str(out))
    invoke_json(*args, expect=1)
    assert not out.exists()
    first = invoke_json(*args, "--manifest", str(manifest))
    assert [entry["voice"] for entry in first["artifacts"]] == ["narrator", "guest"]
    assert invoke_json(*args, "--manifest", str(manifest), "--resume")["reused"] == 2


def test_globs_keep_entry_order_and_discover_new_chapters(book_workspace: Path) -> None:
    manifest = book_workspace / "yakbox.toml"
    source = book_workspace / "source"
    (source / "chapter-20.md").write_text("# Twenty\n\nWritten second.\n")
    (source / "chapter-10.md").write_text("# Ten\n\nWritten first.\n")
    manifest.write_text(
        manifest.read_text().replace(
            '"source/book.md"', '"source/book.md", "source/chapter-*.md"'
        )
    )
    initial = invoke_json("plan", "--manifest", str(manifest))
    chapter_ids = list(dict.fromkeys(item["chapter_id"] for item in initial["nodes"]))
    assert chapter_ids == ["0001-chapter-one", "0002-ten", "0003-twenty"]
    (source / "chapter-30.md").write_text("# Thirty\n\nA new chapter.\n")
    rerender = invoke_json(
        "build",
        "--manifest",
        str(manifest),
        "--chapter",
        "Thirty",
        "--through",
        "synthesize",
    )
    assert Path(rerender["artifacts"][0]).stem == "0004-thirty"
    manifest.write_text(manifest.read_text().replace("chapter-*.md", "missing-*.md"))
    assert (
        "matches no"
        in invoke_json("plan", "--manifest", str(manifest), expect=1)["message"]
    )


def test_init_creates_editable_credits_in_book_order(tmp_path: Path) -> None:
    root = tmp_path / "book"
    manifest = invoke_json(
        "init",
        "--demo",
        str(root),
        "--title",
        "The Story",
        "--author",
        "Ada",
        "--narrator",
        "Mara",
        "--credits",
    )["manifest"]
    assert (
        "The Story, by Ada. Read by Mara."
        in (root / "source/opening-credits.md").read_text()
    )
    assert "You have been listening" in (root / "source/closing-credits.md").read_text()
    built = invoke_json("build", "--manifest", manifest, "--through", "synthesize")
    assert [Path(path).stem for path in built["artifacts"]] == [
        "0001-opening-credits",
        "0002-chapter-one",
        "0003-closing-credits",
    ]
    conflict = tmp_path / "opening-credits.md"
    conflict.write_text("# Existing\n\nKeep this file.\n")
    ignored = tmp_path / "other"
    invoke_json("init", str(ignored), "--credits", "--source", str(conflict), expect=1)
    assert not (ignored / "yakbox.toml").exists()


def test_tts_seed_is_passed_to_local_speech_without_loading_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    original = FakeSpeechService.synthesize_to_file

    class SeededSpeech(FakeSpeechService):
        @override
        async def synthesize_to_file(
            self,
            request: SpeechSynthesisRequest,
            destination: Path,
            *,
            overwrite: bool = False,
        ) -> SpeechArtifact:
            assert request.chatterbox is not None
            seen.append((request.backend, request.chatterbox.seed))
            return await original(self, request, destination, overwrite=overwrite)

    @asynccontextmanager
    async def open_backend(
        name: str, *, device: str | None = None
    ) -> AsyncGenerator[TextToSpeechService]:
        assert name == "chatterbox-local"
        assert device is None
        yield SeededSpeech()

    monkeypatch.setattr(cli, "open_speech_backend", open_backend)
    output = tmp_path / "speech.wav"
    invoke_json(
        "audio", "speak", "Standalone line.", "--seed", "0", "--out", str(output)
    )
    assert seen == [("chatterbox-local", 0)]
    invoke_json(
        "audio", "speak", "Fake line.", "--backend", "fake", "--seed", "42", expect=1
    )
    invoke_json("audio", "speak", "Invalid seed.", "--seed", str(2**32), expect=2)
    assert sha256_file(output)


def _media(*arguments: str) -> str:
    result = run_command(list(arguments), timeout=20)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _cover(path: Path, color: str) -> None:
    _media(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color={color}:s=32x32",
        "-frames:v",
        "1",
        "-threads",
        "1",
        str(path),
    )


def test_release_archives_original_cover_and_checks_it_before_assembly(
    book_workspace: Path,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest_path.write_text(
        manifest_path.read_text().replace("[book]\n", '[book]\ncover = "cover.png"\n')
    )
    cover = book_workspace / "cover.png"
    _cover(cover, "red")
    original_digest = sha256_file(cover)
    manifest = str(manifest_path)
    released = Path(
        invoke_json("release", "publish", "--build", "--manifest", manifest)[
            "release_manifest"
        ]
    )
    snapshot = json.loads(released.read_bytes())
    validate_contract("audiobook-release", snapshot)
    saved = released.parent / snapshot["book"]["cover_path"]
    assert saved.is_relative_to(released.parent)
    assert sha256_file(saved) == snapshot["book"]["cover_sha256"] == original_digest
    second = Path(
        invoke_json("release", "publish", "--manifest", manifest)["release_manifest"]
    )
    assert invoke_json(
        "release", "diff", str(released), str(second), "--manifest", manifest
    )["identical"]
    cover.unlink()
    assembled = invoke_json(
        "release", "assemble", "--manifest", manifest, "--release", released.parent.name
    )
    extracted = book_workspace / "extracted.png"
    _media(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        assembled["path"],
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-frames:v",
        "1",
        str(extracted),
    )
    assert sha256_file(extracted) == original_digest
    saved.write_bytes(b"Corrupt archived cover")
    assert (
        "Archived cover"
        in invoke_json(
            "release",
            "assemble",
            "--manifest",
            manifest,
            "--release",
            released.parent.name,
            expect=1,
        )["message"]
    )


def test_playlist_order_and_checksum_match_in_folder_and_zip(
    book_workspace: Path,
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    with (book_workspace / "source/book.md").open("a", encoding="utf-8") as source:
        source.write("\n# Another Chapter\n\nA second passage.\n")
    snapshot = Path(
        invoke_json("release", "publish", "--build", "--manifest", manifest)[
            "release_manifest"
        ]
    )
    args = (
        "release",
        "export",
        snapshot.parent.name,
        "--manifest",
        manifest,
        "--playlist",
    )
    directory = book_workspace / "delivery"
    folder = invoke_json(*args, "--out", str(directory))
    playlist = Path(folder["playlist"]).read_bytes()
    assert playlist.decode().splitlines() == [
        "#EXTM3U",
        *(f"./{name}" for name in folder["files"]),
    ]
    checksum = f"{hashlib.sha256(playlist).hexdigest()}  playlist.m3u8"
    assert checksum in (directory / "SHA256SUMS").read_text().splitlines()
    exported = invoke_json(*args, "--out", str(book_workspace / "delivery.zip"))
    with ZipFile(exported["archive"]) as archive:
        assert archive.read(exported["playlist"]) == playlist
        assert archive.read("SHA256SUMS") == (directory / "SHA256SUMS").read_bytes()


def test_vbr_delivery_changes_packet_allocation_without_resynthesis(
    book_workspace: Path,
) -> None:
    path = book_workspace / "yakbox.toml"
    manifest = str(path)
    invoke_json("build", "--manifest", manifest)
    output = book_workspace / "build/yakbox"
    master = output / "mastered/0001-chapter-one.wav"
    mp3 = output / "release/mp3/0001-chapter-one.mp3"
    previous_master = master.stat().st_mtime_ns
    previous_digest = sha256_file(mp3)
    path.write_text(
        path.read_text().replace(
            'mp3_bitrate = "96k"', 'mp3_bitrate = "96k"\nmp3_quality = 2'
        )
    )
    result = invoke_json("build", "--manifest", manifest)
    assert result["preflight"]["chapter_work"][0]["pending_stages"] == [
        "encode_mp3",
        "inspect",
    ]
    assert set(result["reused_nodes"]) == {
        f"{chapter['chapter_id']}:{stage}"
        for chapter in result["preflight"]["chapter_work"]
        for stage in ("synthesize", "master")
    }
    assert master.stat().st_mtime_ns == previous_master
    assert sha256_file(mp3) != previous_digest
    packets = json.loads(
        _media(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "packet=size",
            "-of",
            "json",
            str(mp3),
        )
    )["packets"]
    sizes = {int(packet["size"]) for packet in packets}
    assert max(sizes) - min(sizes) > 1
    path.write_text(path.read_text().replace("mp3_quality = 2", "mp3_quality = 10"))
    assert (
        "mp3_quality"
        in invoke_json("check", "--manifest", manifest, expect=1)["message"]
    )


def _clip(path: Path, sample_rate: int, amplitude: int) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(
            amplitude.to_bytes(2, "little", signed=True) * (sample_rate // 10)
        )


@pytest.mark.parametrize("second_rate", [16_000, 24_000])
def test_join_preserves_input_order_duration_and_source_files(
    tmp_path: Path, second_rate: int
) -> None:
    first, second, output = (
        tmp_path / name for name in ("first.wav", "second.wav", "joined.wav")
    )
    _clip(first, 16_000, 5000)
    _clip(second, second_rate, -5000)
    sources = (sha256_file(first), sha256_file(second))
    joined = invoke_json("audio", "join", str(first), str(second), "--out", str(output))
    assert joined["clips"] == 2
    assert joined["sha256"] == sha256_file(output)
    assert sources == (sha256_file(first), sha256_file(second))
    with wave.open(str(output), "rb") as audio:
        assert audio.getframerate() == 16_000
        assert audio.getnframes() == 3200
        audio.setpos(800)
        assert int.from_bytes(audio.readframes(1), "little", signed=True) > 0
        audio.setpos(2400)
        assert int.from_bytes(audio.readframes(1), "little", signed=True) < 0
    invoke_json(
        "audio",
        "join",
        str(first),
        str(second),
        "--out",
        str(first),
        "--overwrite",
        expect=1,
    )
    assert sources == (sha256_file(first), sha256_file(second))
