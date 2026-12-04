from __future__ import annotations

import json
import math
import shutil
import struct
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner
from tests.schema_helpers import validate_contract

from yakbox._files import sha256_file
from yakbox.audio import assemble_m4b, inspect_audio
from yakbox.audio.processes import run_command
from yakbox.audiobook import backend, memory_budget, transcript_export
from yakbox.cli import main
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest, TextToSpeechService
from yakbox.speech.alignment import AlignmentResult, AlignmentToken
from yakbox.speech.memory import SynthesisMemoryError
from yakbox.speech.services import FakeSpeechService


def _invoke(*args: str, expect: int = 0) -> dict[str, Any]:
    result = CliRunner().invoke(main, ["--json", *args])
    assert result.exit_code == expect, result.output or result.exception
    payload = json.loads(result.output)
    validate_contract("cli-output", payload)
    return cast(dict[str, Any], payload.get("error", payload.get("data")))


def test_memory_aware_build_retries_smaller_batches_and_keeps_completed_chunks(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = book_workspace / "source/book.md"
    source.write_text(
        "# Story\n\n"
        + "\n\n".join(
            f"This is paragraph number {i} in the performance." for i in range(5)
        )
    )
    sizes: list[int] = []
    rendered: list[str] = []

    class SometimesOutOfMemory(FakeSpeechService):
        async def synthesize_many_to_files(
            self,
            requests: tuple[tuple[SpeechSynthesisRequest, Path], ...],
            *,
            overwrite: bool = False,
        ) -> tuple[SpeechArtifact, ...]:
            sizes.append(len(requests))
            artifacts = []
            for index, (request, path) in enumerate(requests):
                if len(sizes) == 1 and index == 1:
                    raise SynthesisMemoryError("simulated allocator failure")
                artifacts.append(
                    await self.synthesize_to_file(request, path, overwrite=overwrite)
                )
                rendered.append(request.text)
            return tuple(artifacts)

    @asynccontextmanager
    async def open_service(
        *_args: object, **_kwargs: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield SometimesOutOfMemory()

    monkeypatch.setattr(backend, "open_speech_backend", open_service)
    monkeypatch.setattr(memory_budget, "available_memory_percent", lambda: 90)
    _invoke(
        "build",
        str(book_workspace / "yakbox.toml"),
        "--memory-aware",
        "--through",
        "synthesize",
    )
    assert sizes == [5, 2, 2]
    assert len(set(rendered)) == len(rendered) == 5
    _invoke(
        "build",
        str(book_workspace / "yakbox.toml"),
        "--cache-only",
        "--through",
        "synthesize",
    )
    assert sizes == [5, 2, 2]


def _tone(path: Path, *, frames: int = 3200, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, rate, frames, "NONE", ""))
        writer.writeframes(
            b"".join(
                struct.pack(
                    "<h", round(16000 * math.sin(2 * math.pi * 1000 * frame / rate))
                )
                for frame in range(frames)
            )
        )


def _wav_frames(path: Path) -> int:
    with wave.open(str(path), "rb") as reader:
        return reader.getnframes()


def test_cue_markers_mix_final_audio_and_do_not_invalidate_narration(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    source = book_workspace / "source/book.md"
    source.write_text("# Story {#story}\n\nThe first passage.\n\nThe second passage.\n")
    manifest.write_text(
        manifest.read_text().replace("mastering = true", "mastering = false")
    )
    args = ("build", str(manifest), "--through", "master")
    _invoke(*args)
    output = book_workspace / "build/yakbox"
    raw, master = output / "raw/story.wav", output / "mastered/story.wav"
    original_frames = _wav_frames(raw)
    original_hash = sha256_file(raw)
    _tone(book_workspace / "music.wav")
    new_source = (
        "# Story {#story}\n\n<!-- yakbox:audio:cue name=intro -->\n\n"
        "The first passage.\n\n<!-- yakbox:audio:cue name=bed -->\n\n"
        "The second passage.\n"
    )
    source.write_text(new_source)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("""
[audio_cues.intro]
path = "music.wav"
gain_db = -6
fade_in_ms = 10
fade_out_ms = 10

[audio_cues.bed]
path = "music.wav"
mode = "overlay"
gain_db = -18
""")
    result = _invoke(*args, "--cache-only")
    assert "story:synthesize" in result["reused_nodes"]
    assert "story:master" not in result["reused_nodes"]
    assert sha256_file(raw) == original_hash
    assert _wav_frames(master) == original_frames + 3200
    location = _invoke("repair", "locate", "story", "0.25", str(manifest))
    assert location["chunk"]["source"]["start_line"] == 5
    source.write_text(new_source.replace("The first passage.", "\nThe first passage."))
    unchanged = _invoke(*args, "--cache-only")
    assert {"story:synthesize", "story:master"} <= set(unchanged["reused_nodes"])
    relocated = _invoke("repair", "locate", "story", "0.25", str(manifest))
    assert relocated["chunk"]["source"]["start_line"] == 6
    with wave.open(str(master), "rb") as reader:
        assert reader.getsampwidth() == 3
        data = reader.readframes(3200)
    peaks = [
        max(
            abs(int.from_bytes(data[index : index + 3], "little", signed=True))
            for index in range(start * 3, end * 3, 3)
        )
        for start, end in ((0, 40), (160, 200), (3160, 3200))
    ]
    assert peaks[0] < peaks[1] / 3 and peaks[2] < peaks[1] / 3
    mixed = sha256_file(master)
    manifest.write_text(manifest.read_text().replace("gain_db = -18", "gain_db = -30"))
    _invoke(*args, "--cache-only")
    assert sha256_file(raw) == original_hash
    assert sha256_file(master) != mixed
    assert _wav_frames(master) == original_frames + 3200


class _TimedRecognition:
    fingerprint = "test-recognizer"

    def __init__(self) -> None:
        self.audio: list[tuple[str, str, float, float]] = []

    async def align_window(
        self,
        path: Path,
        expected_text: str,
        *,
        language: str,
        start_seconds: float,
        end_seconds: float,
    ) -> AlignmentResult:
        assert not expected_text
        self.audio.append((path.name, language, start_seconds, end_seconds))
        return AlignmentResult(
            (AlignmentToken("hello", 0, 0.04), AlignmentToken("there", 0.04, 0.07)),
            (),
            "test",
            "test",
            self.fingerprint,
            transcript="Hello, there!",
        )


def test_release_transcripts_use_archived_final_audio_and_emit_valid_timings(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    manifest.write_text(
        manifest.read_text().replace("[book]", '[book]\nlanguage = "en-GB"')
    )
    (book_workspace / "source/book.md").write_text(
        "# First {#one}\n\nFirst passage.\n\n# Second {#two}\n\nSecond passage.\n"
    )
    built = _invoke("build", str(manifest), "--publish")
    release = Path(built["release_manifest"])
    (book_workspace / "source/book.md").unlink()
    engine = _TimedRecognition()
    monkeypatch.setattr(
        transcript_export, "open_local_aligner", lambda *_args, **_kwargs: engine
    )
    caption_dir = book_workspace / "captions"
    args = ("release", "transcripts", release.parent.name, "--manifest", str(manifest))
    result = _invoke(*args, "--chapter", "two", "--to", str(caption_dir))
    assert result["files"] == ["two.vtt", "two.srt"]
    assert engine.audio[0][:3] == ("two.wav", "en-GB", 0)
    assert (caption_dir / "two.vtt").read_text() == (
        "WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.070\nHello, there!\n\n"
    )
    assert (caption_dir / "two.srt").read_text() == (
        "1\n00:00:00,000 --> 00:00:00,070\nHello, there!\n\n"
    )
    (release.parent / "wav/two.wav").write_bytes(b"changed")
    target = book_workspace / "broken-captions"
    _invoke(*args, "--chapter", "two", "--to", str(target), expect=1)
    assert not target.exists()
    assert len(engine.audio) == 1
    assert json.loads(release.read_bytes())["book"]["language"] == "en-GB"


@pytest.mark.parametrize("archived", [False, True])
def test_m4b_assembly_preserves_audio_from_mixed_pcm_masters(
    book_workspace: Path, archived: bool
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# First {#first}\n\nSome opening narration.\n\n"
        "# Second {#second}\n\n<!-- yakbox:audio:cue name=intro -->\n\n"
        "More narration.\n"
    )
    _tone(book_workspace / "intro.wav", frames=16000)
    manifest.write_text(
        manifest.read_text().replace("mastering = true", "mastering = false")
        + '\n[audio_cues.intro]\npath = "intro.wav"\ngain_db = 0\n'
    )
    built = _invoke("build", str(manifest), "--publish")
    extra = (
        ("--release", Path(built["release_manifest"]).parent.name) if archived else ()
    )
    m4b = _invoke("assemble", str(manifest), *extra)["path"]
    decoded = book_workspace / "decoded.wav"
    result = run_command(
        ["ffmpeg", "-v", "error", "-i", m4b, "-map", "0:a:0", str(decoded)], timeout=20
    )
    assert result.returncode == 0, result.stderr
    first = book_workspace / "build/yakbox/mastered/first.wav"
    second = book_workspace / "build/yakbox/mastered/second.wav"
    with wave.open(str(first), "rb") as reader:
        assert reader.getsampwidth() == 2
        chapter_start = reader.getnframes()
    with wave.open(str(second), "rb") as reader:
        assert reader.getsampwidth() == 3
    with wave.open(str(decoded), "rb") as reader:
        reader.setpos(chapter_start + 4000)
        samples = [
            item[0] for item in struct.iter_unpack("<h", reader.readframes(8000))
        ]
    crossings = sum(before <= 0 < after for before, after in pairwise(samples))
    assert crossings == pytest.approx(500, abs=2)
    assert max(samples) == pytest.approx(16000, rel=0.10)


def test_repair_locates_master_speech_after_an_inserted_cue(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Story {#story}\n\n<!-- yakbox:audio:cue name=intro -->\n\n"
        "The first passage.\n\nThe second passage.\n"
    )
    _tone(book_workspace / "intro.wav", frames=32000)
    manifest.write_text(
        manifest.read_text() + '\n[audio_cues.intro]\npath = "intro.wav"\n'
    )
    _invoke("build", str(manifest), "--through", "master")
    args = ("repair", "locate", "story")
    mastered = _invoke(*args, "2.05", str(manifest))
    raw = _invoke(*args, "0.05", str(manifest), "--raw")
    assert mastered["chunk"] == raw["chunk"]
    assert mastered["chunk"]["source"]["start_line"] == 5
    cue = _invoke(*args, "0.05", str(manifest), expect=1)
    assert "inside an inserted audio cue" in cue["message"]
    end = _invoke(*args, "3", str(manifest), expect=1)
    assert "outside the chapter" in end["message"]
    timeline = book_workspace / ".yakbox/assemblies/default/story.json"
    validate_contract("audiobook-assembly", json.loads(timeline.read_bytes()))


def test_inserted_audio_is_included_in_build_storage_preflight(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Story\n\n<!-- yakbox:audio:cue name=intro -->\n\nThe first passage.\n"
    )
    _tone(book_workspace / "intro.wav", frames=16000)
    manifest.write_text(
        manifest.read_text().replace(
            "m4b = true", "m4b = true\nstorage_budget_bytes = 350000"
        )
        + '\n[audio_cues.intro]\npath = "intro.wav"\n'
    )
    _invoke("build", str(manifest), "--through", "synthesize")
    failure = _invoke("build", str(manifest), "--stage", "master", expect=1)
    assert "target storage budget" in failure["message"]
    assert not (book_workspace / "build/yakbox/mastered").exists()


@pytest.mark.parametrize("with_original_cue", [False, True])
def test_repair_rejects_an_old_master_after_a_synthesis_only_rebuild(
    book_workspace: Path, with_original_cue: bool
) -> None:
    manifest = book_workspace / "yakbox.toml"
    source = book_workspace / "source/book.md"
    marker = "<!-- yakbox:audio:cue name=intro -->\n\n"
    if with_original_cue:
        _tone(book_workspace / "intro.wav", frames=6400)
        manifest.write_text(
            manifest.read_text() + '\n[audio_cues.intro]\npath = "intro.wav"\n'
        )
    opening = marker if with_original_cue else ""
    source.write_text(f"# Story {{#story}}\n\n{opening}The original opening.\n")
    _invoke("build", str(manifest), "--through", "master")
    source.write_text("# Story {#story}\n\nA different opening.\n")
    _invoke("build", str(manifest), "--through", "synthesize")

    locate = ("repair", "locate", "story", "0.05", str(manifest))
    assert "Master timing is missing or stale" in _invoke(*locate, expect=1)["message"]
    raw = _invoke(*locate, "--raw")
    _invoke("build", str(manifest), "--refresh-from", "master", "--through", "master")
    assert _invoke(*locate)["chunk"] == raw["chunk"]


@pytest.mark.parametrize("mode", ["insert", "overlay"])
def test_cues_leave_the_chapters_edge_padding_silent(
    book_workspace: Path,
    mode: str,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    source = book_workspace / "source/book.md"
    marker = "<!-- yakbox:audio:cue name=music -->\n"
    source.write_text(f"# Story {{#story}}\n\n{marker}\nSome spoken words.\n\n{marker}")
    _tone(book_workspace / "music.wav", frames=12_800)
    manifest.write_text(
        manifest.read_text().replace(
            "mastering = true",
            "mastering = false\nchapter_lead_ms = 300\nchapter_tail_ms = 300",
        )
        + f'\n[audio_cues.music]\npath = "music.wav"\nmode = "{mode}"\n'
    )

    _invoke("build", str(manifest), "--through", "master")
    master = book_workspace / "build/yakbox/mastered/story.wav"
    with wave.open(str(master), "rb") as reader:
        padding = reader.getframerate() * 3 // 10
        assert not any(reader.readframes(padding))
        assert any(reader.readframes(100))
        reader.setpos(reader.getnframes() - padding - 100)
        assert any(reader.readframes(100))
        assert not any(reader.readframes(padding))


def test_inserted_cue_budget_accounts_for_the_cast_sample_rate(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Story\n\n<!-- yakbox:audio:cue name=intro -->\n\n"
        "<!-- yakbox:speech:speaker name=actor -->\nHi there.\n"
    )
    _tone(book_workspace / "intro.wav", frames=80_000)
    manifest.write_text(
        manifest.read_text()
        .replace("mastering = true", "mastering = false\nstorage_budget_bytes = 450000")
        .replace("sample_rate = 16000", "sample_rate = 8000")
        + """
[audio_cues.intro]
path = "intro.wav"

[voices.actor]
display_name = "Actor"
rights_basis = "not_applicable"

[profiles.actor]
backend = "fake"
voice = "actor"
sample_rate = 48000

[characters.actor]
profile = "actor"

[characters.narrator]
profile = "default"
"""
    )
    _invoke("build", str(manifest), "--through", "synthesize")
    master = _invoke("build", str(manifest), "--stage", "master", expect=1)
    assert "target storage budget" in master["message"]
    assert not (book_workspace / "build/yakbox/mastered").exists()


def test_mixed_rate_m4b_preserves_wideband_audio_after_a_narrowband_intro(
    tmp_path: Path,
) -> None:
    opening = tmp_path / "opening.wav"
    chapter = tmp_path / "chapter.wav"
    for path, rate, frequency in ((opening, 8_000, 400), (chapter, 48_000, 10_000)):
        with wave.open(str(path), "wb") as writer:
            writer.setparams((1, 2, rate, rate, "NONE", ""))
            writer.writeframes(
                b"".join(
                    struct.pack(
                        "<h",
                        round(
                            12_000 * math.sin(2 * math.pi * frequency * index / rate)
                        ),
                    )
                    for index in range(rate)
                )
            )
    m4b = tmp_path / "book.m4b"
    assemble_m4b((opening, chapter), m4b, title="Mixed rates")
    assert inspect_audio(m4b).sample_rate == 48_000
    decoded = tmp_path / "decoded.wav"
    result = run_command(
        ["ffmpeg", "-v", "error", "-i", str(m4b), "-map", "0:a:0", str(decoded)],
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    with wave.open(str(decoded), "rb") as reader:
        reader.setpos(60_000)
        samples = [
            sample for (sample,) in struct.iter_unpack("<h", reader.readframes(24_000))
        ]
    crossings = sum(before <= 0 < after for before, after in pairwise(samples))
    assert crossings == pytest.approx(5_000, rel=0.01)
    assert max(samples) > 8_000


def test_repair_locates_the_verified_master_after_raw_cleanup(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Story {#story}\n\n<!-- yakbox:audio:cue name=intro -->\n\n"
        "Chapter narration.\n"
    )
    _tone(book_workspace / "intro.wav", frames=3200)
    manifest.write_text(
        manifest.read_text() + '\n[audio_cues.intro]\npath = "intro.wav"\n'
    )
    _invoke("build", str(manifest), "--publish")
    args = ("repair", "locate", "story", "0.25", str(manifest))
    original = _invoke(*args)
    _invoke(
        "artifacts",
        "clean",
        str(manifest),
        "--kind",
        "raw",
        "--keep-runs",
        "0",
        "--apply",
    )

    assert not (book_workspace / "build/yakbox/raw/story.wav").exists()
    assert _invoke(*args)["chunk"] == original["chunk"]
    assert "raw audio is missing" in _invoke(*args, "--raw", expect=1)["message"]
    master = book_workspace / "build/yakbox/mastered/story.wav"
    with master.open("ab") as stream:
        stream.write(b"changed master")
    assert "Master timing is missing or stale" in _invoke(*args, expect=1)["message"]


def test_explicit_pause_counts_toward_the_storage_budget(book_workspace: Path) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Story\n\nWait.\n\n<!-- yakbox:speech:pause ms=30000 -->\n\nGo.\n"
    )
    manifest.write_text(
        manifest.read_text().replace(
            "m4b = true", "m4b = true\nstorage_budget_bytes = 500000"
        )
    )
    args = ("build", str(manifest), "--through", "synthesize")
    dry_run = _invoke(*args, "--dry-run", expect=1)
    assert "target storage budget" in dry_run["message"]
    assert "target storage budget" in _invoke(*args, expect=1)["message"]
    assert not (book_workspace / ".yakbox").exists()


def test_free_space_preflight_reserves_temporary_cue_audio(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "# Story\n\n<!-- yakbox:audio:cue name=intro -->\n\nHi.\n"
    )
    _tone(book_workspace / "intro.wav", frames=160_000)
    manifest.write_text(
        manifest.read_text()
        .replace("mastering = true", "mastering = false")
        .replace("sample_rate = 16000", "sample_rate = 48000")
        + '\n[audio_cues.intro]\npath = "intro.wav"\n'
    )
    args = ("build", str(manifest), "--through", "master")
    preflight = _invoke(*args, "--dry-run")["preflight"]
    assert preflight["estimated_output_bytes"] < 2_000_000
    assert preflight["estimated_temporary_bytes"] >= 2_880_000

    available = shutil.disk_usage(book_workspace)._replace(free=2_000_000)
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: available)
    assert "Insufficient free disk space" in _invoke(*args, expect=1)["message"]
    assert not (book_workspace / ".yakbox").exists()
