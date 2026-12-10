from __future__ import annotations

import json
import struct
import tomllib
import wave
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import pytest
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox._files import sha256_file
from yakbox.audio import inspect_audio
from yakbox.audio.processes import run_command
from yakbox.audiobook import backend, synthesis


def _unexpected_backend(*_args: object, **_kwargs: object) -> None:
    pytest.fail("Cache-only builds must never open the speech backend")


def test_chapters_reports_selectable_ids_and_source_ranges(
    book_workspace: Path,
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    (book_workspace / "source/book.md").write_text(
        "# One {#opening}\n\nFirst paragraph.\n\n"
        "Second paragraph.\n\n## Two\n\nClosing paragraph.\n"
    )
    result = invoke_json("project", "chapters", "--manifest", manifest)
    assert result["chapters"] == [
        {
            "order": 1,
            "id": "opening",
            "title": "One",
            "source": "source/book.md",
            "start_line": 3,
            "end_line": 5,
        },
        {
            "order": 2,
            "id": "0002-two",
            "title": "Two",
            "source": "source/book.md",
            "start_line": 9,
            "end_line": 9,
        },
    ]
    assert (
        invoke_json(
            "project", "chapters", "--manifest", manifest, "--chapter", "opening"
        )["chapters"]
        == (result["chapters"][:1])
    )
    invoke_json(
        "project", "chapters", "--manifest", manifest, "--chapter", "missing", expect=1
    )
    assert not (book_workspace / "build").exists()
    assert not (book_workspace / ".yakbox").exists()


def test_cache_only_reports_missing_chunks_before_rendering(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    monkeypatch.setattr(backend, "open_speech_backend", _unexpected_backend)
    result = invoke_json("build", "--manifest", manifest, "--cache-only", expect=1)
    assert "missing 2 speech chunk(s): 0001-chapter-one/" in result["message"]
    assert "A very short opening" not in result["message"]
    assert not (book_workspace / ".yakbox/runs").exists()
    assert not (book_workspace / "build/yakbox/raw").exists()


def test_multi_target_cache_only_stops_before_building_any_target(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("""
[profiles.alternate]
backend = "fake"
voice = "narrator"
sample_rate = 24000

[targets.alternate]
profile = "alternate"
output_root = "build/alternate"
""")
    invoke_json("build", "--manifest", str(manifest), "--through", "synthesize")
    monkeypatch.setattr(backend, "open_speech_backend", _unexpected_backend)
    result = invoke_json(
        "build",
        "--manifest",
        str(manifest),
        "--target",
        "default",
        "--target",
        "alternate",
        "--cache-only",
        expect=1,
    )
    assert "Cache-only build for alternate is missing" in result["message"]
    assert not (book_workspace / "build/yakbox/mastered").exists()


def test_cache_only_blocks_backend_when_a_cache_entry_disappears_after_preflight(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    invoke_json("build", "--manifest", manifest, "--through", "synthesize")
    (book_workspace / "build/yakbox/raw/0001-chapter-one.wav").unlink()
    monkeypatch.setattr(backend, "open_speech_backend", _unexpected_backend)
    monkeypatch.setattr(synthesis, "_cached_chunk", lambda *_args: None)
    result = invoke_json("build", "--manifest", manifest, "--cache-only", expect=1)
    assert "speech_cache_unavailable" in result["message"]


def test_chapter_silence_reuses_cached_speech_and_shifts_timeline(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    args = ("build", "--manifest", str(manifest), "--through", "synthesize")
    invoke_json(*args)
    raw = book_workspace / "build/yakbox/raw/0001-chapter-one.wav"
    with wave.open(str(raw), "rb") as reader:
        initial = reader.readframes(reader.getnframes())
        rate, width = reader.getframerate(), reader.getsampwidth()
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("\nchapter_lead_ms = 200\nchapter_tail_ms = 300\n")
    validate_contract("audiobook-manifest", tomllib.loads(manifest.read_text()))
    monkeypatch.setattr(backend, "open_speech_backend", _unexpected_backend)
    invoke_json(*args, "--cache-only")
    with wave.open(str(raw), "rb") as reader:
        assert reader.readframes(reader.getnframes()) == (
            bytes(rate // 5 * width) + initial + bytes(rate * 3 // 10 * width)
        )
    path = book_workspace / ".yakbox/assemblies/default/0001-chapter-one.json"
    timeline = json.loads(path.read_bytes())
    validate_contract("audiobook-assembly", timeline)
    assert timeline["chunks"][0]["start_frame"] == rate // 5
    assert timeline["total_frames"] - timeline["chunks"][-1]["end_frame"] == (
        rate * 3 // 10
    )


@pytest.mark.parametrize("mastering", [True, False])
def test_wav_bit_depth_reuses_raw_audio_and_preserves_sample_rate(
    book_workspace: Path, mastering: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    manifest.write_text(
        manifest.read_text().replace(
            "mastering = true",
            f"mastering = {str(mastering).lower()}\nwav_bit_depth = 24",
        )
    )
    args = ("build", "--manifest", str(manifest), "--through", "master")
    invoke_json(*args)
    output = book_workspace / "build/yakbox"
    raw = output / "raw/0001-chapter-one.wav"
    master = output / "mastered/0001-chapter-one.wav"
    original_raw = sha256_file(raw)
    with wave.open(str(master), "rb") as reader:
        assert reader.getsampwidth() == 3
        rate = reader.getframerate()
        assert rate == (44_100 if mastering else 16_000)
    manifest.write_text(
        manifest.read_text().replace("wav_bit_depth = 24", "wav_bit_depth = 16")
    )
    monkeypatch.setattr(backend, "open_speech_backend", _unexpected_backend)
    result = invoke_json(*args, "--cache-only")
    assert "0001-chapter-one:synthesize" in result["reused_nodes"]
    assert "0001-chapter-one:master" not in result["reused_nodes"]
    with wave.open(str(master), "rb") as reader:
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == rate
    assert sha256_file(raw) == original_raw


def _tags(path: Path) -> dict[str, str]:
    result = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags",
            "-of",
            "json",
            str(path),
        ],
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    return cast(dict[str, str], json.loads(result.stdout)["format"]["tags"])


def test_edition_credits_retag_delivery_and_reach_both_m4b_paths(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    invoke_json("build", "--manifest", str(manifest))
    monkeypatch.setattr(backend, "open_speech_backend", _unexpected_backend)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(
            '\ntitle = "Library Edition"\n'
            'subtitle = "After Dark"\n'
            'narrator = "Ada Vale"\n'
        )
    built = invoke_json(
        "release", "publish", "--build", "--manifest", str(manifest), "--cache-only"
    )
    assert {"0001-chapter-one:synthesize", "0001-chapter-one:master"}.issubset(
        built["build"]["reused_nodes"]
    )
    assert "0001-chapter-one:encode_mp3" not in built["build"]["reused_nodes"]
    release = Path(built["release_manifest"])
    snapshot = json.loads(release.read_bytes())
    for key, expected in (
        ("title", "Library Edition"),
        ("subtitle", "After Dark"),
        ("narrator", "Ada Vale"),
    ):
        assert snapshot["book"][key] == expected
    tags = _tags(release.parent / "mp3/0001-chapter-one.mp3")
    assert tags["album"] == "Library Edition"
    assert tags["composer"] == "Ada Vale"
    assert tags.get("TIT3", tags.get("subtitle")) == "After Dark"
    for command in ((), ("--release", snapshot["release_id"])):
        assembly = invoke_json(
            "release", "assemble", "--manifest", str(manifest), *command
        )
        tags = _tags(Path(assembly["path"]))
        assert tags["title"] == "Library Edition"
        assert tags["composer"] == "Ada Vale"
        assert tags["description"] == "After Dark"


@pytest.fixture
def archived_book(book_workspace: Path) -> tuple[Path, Path, dict[str, Any]]:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Opening {#opening}\n\nThe beginning.\n\n"
        "# The Night Train {#train}\n\nThe midnight departure.\n\n"
        "# Arrivals / Goodbyes {#arrivals}\n\nThe end of the line.\n"
    )
    build = invoke_json(
        "release",
        "publish",
        "--build",
        "--manifest",
        str(manifest),
        "--label",
        "Travel edition",
    )
    release = Path(build["release_manifest"])
    return manifest, release, json.loads(release.read_bytes())


def test_release_list_reports_measured_runtime_and_archived_sizes(
    archived_book: tuple[Path, Path, dict[str, Any]],
) -> None:
    manifest, release, snapshot = archived_book
    validate_contract("audiobook-release", snapshot)
    result = invoke_json("release", "list", "--manifest", str(manifest))
    validate_contract("audiobook-release-list", result)
    listed = result["releases"][0]["statistics"]
    assert listed == snapshot["statistics"]
    assert listed["chapter_count"] == 3
    assert listed["duration_seconds"] == pytest.approx(
        sum(
            inspect_audio(clip).duration_seconds
            for clip in (release.parent / "wav").glob("*.wav")
        ),
        abs=0.000_01,
    )
    for extension in ("wav", "mp3"):
        assert listed[f"{extension}_bytes"] == sum(
            audio.stat().st_size
            for audio in (release.parent / extension).glob(f"*.{extension}")
        )
    snapshot.pop("statistics")
    release.write_text(json.dumps(snapshot))
    assert (
        invoke_json("release", "list", "--manifest", str(manifest))["releases"][0][
            "statistics"
        ]
        == listed
    )


@pytest.mark.parametrize(("audio_format", "archive"), [("mp3", False), ("flac", True)])
def test_release_uses_archived_titles_in_filenames_playlists_and_checksums(
    archived_book: tuple[Path, Path, dict[str, Any]], audio_format: str, archive: bool
) -> None:
    manifest, release, snapshot = archived_book
    (manifest.parent / "source/book.md").unlink()
    destination = manifest.parent / ("delivery.zip" if archive else "delivery")
    result = invoke_json(
        "release",
        "export",
        snapshot["release_id"],
        "--manifest",
        str(manifest),
        "--format",
        audio_format,
        "--filename-style",
        "title",
        "--chapter",
        "train,arrivals",
        "--out",
        str(destination),
        "--playlist",
    )
    names = [
        f"02 - The Night Train.{audio_format}",
        f"03 - Arrivals Goodbyes.{audio_format}",
    ]
    assert result["files"] == names
    if archive:
        with ZipFile(destination) as zipped:
            payload = {name: zipped.read(name) for name in zipped.namelist()}
    else:
        payload = {item.name: item.read_bytes() for item in destination.iterdir()}
        assert payload[names[0]] == (release.parent / "mp3/train.mp3").read_bytes()
    assert (
        payload["playlist.m3u8"]
        == ("#EXTM3U\n" + "".join(f"./{name}\n" for name in names)).encode()
    )
    assert [
        line.split("  ", 1)[1] for line in payload["SHA256SUMS"].decode().splitlines()
    ] == [
        *names,
        "playlist.m3u8",
    ]


def test_batch_only_uses_ids_and_names_and_resumes_mp3_outputs(tmp_path: Path) -> None:
    script, output = tmp_path / "script.csv", tmp_path / "delivery"
    script.write_text(
        "id,text,output\nwelcome,Welcome to the story.,intro.wav\n"
        "main,Chapter text goes here.,chapter.wav\n"
        "close,Thank you for listening.,credits.wav\n"
    )
    args = (
        "audio",
        "batch",
        str(script),
        "--backend",
        "fake",
        "--out-dir",
        str(output),
    )
    invoke_json(*args, "--only", "does-not-exist", expect=1)
    assert not output.exists()
    pair = (*args, "--format", "mp3", "--only", "credits,welcome")
    first = invoke_json(*pair)
    assert [Path(item["path"]).name for item in first["artifacts"]] == [
        "intro.mp3",
        "credits.mp3",
    ]
    assert not (output / "chapter.mp3").exists()
    for filename in ("intro.mp3", "credits.mp3"):
        assert inspect_audio(output / filename).codec == "mp3"
    checkpoint = output / ".yakbox-batch/mp3/credits.json"
    validate_contract("batch-checkpoint", json.loads(checkpoint.read_bytes()))
    assert invoke_json(*pair, "--resume")["reused"] == 2
    intro = output / "intro.mp3"
    previous = intro.read_bytes(), intro.stat().st_mtime_ns
    invoke_json(*args, "--format", "mp3", "--only", "main", "--resume")
    assert (intro.read_bytes(), intro.stat().st_mtime_ns) == previous
    assert inspect_audio(output / "chapter.mp3").codec == "mp3"
    wave_result = invoke_json(*args, "--only", "welcome", "--resume")
    assert wave_result["reused"] == 0
    assert inspect_audio(output / "intro.wav").codec == "pcm_s16le"
    assert invoke_json(*pair, "--resume")["reused"] == 2
    credits = output / "credits.mp3"
    before_retry = credits.stat().st_mtime_ns
    assert invoke_json(*args, "--format", "mp3", "--only", "close")["reused"] == 0
    assert credits.stat().st_mtime_ns > before_retry
    assert (intro.read_bytes(), intro.stat().st_mtime_ns) == previous


def test_clip_fades_both_edges_in_place_in_the_new_timeline(tmp_path: Path) -> None:
    source, output = tmp_path / "recording.wav", tmp_path / "excerpt.wav"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((2, 2, 8000, 1600, "NONE", "not compressed"))
        writer.writeframes(struct.pack("<hh", 1234, -2345) * 1600)
    digest = sha256_file(source)
    invoke_json(
        "audio",
        "clip",
        str(source),
        "--start",
        "0.025",
        "--end",
        "0.125",
        "--fade-ms",
        "10",
        "--out",
        str(output),
    )
    with wave.open(str(output), "rb") as reader:
        assert reader.getparams()[:4] == (2, 2, 8000, 800)
        samples = list(struct.iter_unpack("<hh", reader.readframes(800)))
    assert samples[:1] == samples[-1:] == [(0, 0)]
    assert samples[79:-79] == [(1234, -2345)] * 642
    assert samples[1:79] == samples[-79:-1][::-1]
    assert sha256_file(source) == digest
