from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox import cli, direct_speech
from yakbox._files import sha256_file
from yakbox.audio import inspect_audio
from yakbox.audio.processes import run_command
from yakbox.audiobook import BuildProgressCallback, load_manifest
from yakbox.audiobook.build import BuildResult, PreparedBuild
from yakbox.errors import BuildError
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest
from yakbox.speech.services import FakeSpeechService


@pytest.fixture
def two_chapters(book_workspace: Path) -> Path:
    manuscript = book_workspace / "source/book.md"
    with manuscript.open("a", encoding="utf-8") as stream:
        stream.write("\n# Appendix\n\nKeep this separate from the main text.\n")
    return book_workspace / "yakbox.toml"


def test_init_imports_manuscript_files_in_argument_order(tmp_path: Path) -> None:
    first, second = tmp_path / "z.md", tmp_path / "a.txt"
    first.write_text("# Opening\n\nA short beginning.\n")
    second.write_text("A short ending.\n")
    root = tmp_path / "book"
    initialized = invoke_json(
        "init", "--demo", str(root), "--source", str(first), "--source", str(second)
    )
    manifest = load_manifest(root / "yakbox.toml")
    assert manifest.sources == (root / "source/z.md", root / "source/a.txt")
    assert initialized["sources"] == list(map(str, manifest.sources))
    assert initialized["source"] == str(manifest.sources[0])
    assert [path.read_bytes() for path in manifest.sources] == [
        first.read_bytes(),
        second.read_bytes(),
    ]
    assert (
        invoke_json(
            "build", "--manifest", str(manifest.path), "--through", "synthesize"
        )["status"]
        == "complete"
    )


@pytest.mark.parametrize("invalid", ["duplicate", "encoding", "collision"])
def test_init_checks_all_imports_before_writing_manifest(
    tmp_path: Path, invalid: str
) -> None:
    first, root = tmp_path / "one.md", tmp_path / "book"
    first.write_text("# One\n\nAn opening.\n")
    destination = root / "source/one.md"
    second = tmp_path / "two.txt"
    if invalid == "duplicate":
        second = tmp_path / "other/one.md"
        second.parent.mkdir()
    if invalid == "collision":
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"Keep this manuscript")
    second.write_bytes(b"\xff" if invalid == "encoding" else b"An ending.")
    invoke_json(
        "init",
        "--demo",
        str(root),
        "--source",
        str(first),
        "--source",
        str(second),
        expect=1,
    )
    assert not (root / "yakbox.toml").exists()
    if invalid == "collision":
        assert destination.read_bytes() == b"Keep this manuscript"
    else:
        assert not destination.exists()


def test_batch_recovers_after_interruption_and_regenerates_only_stale_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, output = tmp_path / "lines.txt", tmp_path / "audio"
    script.write_text("First sentence.\nSecond sentence.\nThird sentence.\n")
    args = (
        "audio",
        "batch",
        str(script),
        "--backend",
        "fake",
        "--out-dir",
        str(output),
    )
    calls: list[str] = []
    original = FakeSpeechService.synthesize_to_file

    async def render(
        self: FakeSpeechService,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        calls.append(request.text)
        if len(calls) == 2:
            raise BuildError("Backend interrupted")
        return await original(self, request, destination, overwrite=overwrite)

    with monkeypatch.context() as patched:
        patched.setattr(FakeSpeechService, "synthesize_to_file", render)
        invoke_json(*args, expect=1)
    first = output / "000001.wav"
    digest = sha256_file(first)
    result = invoke_json(*args, "--resume")
    assert result["reused"] == 1
    assert len(result["artifacts"]) == 3
    assert sha256_file(first) == digest
    checkpoint = output / ".yakbox-batch/000001.json"
    validate_contract("batch-checkpoint", json.loads(checkpoint.read_bytes()))
    assert b"First sentence" not in checkpoint.read_bytes()

    (output / "000002.wav").write_bytes(b"damaged audio")
    script.write_text("First sentence.\nSecond sentence.\nChanged ending.\n")
    updated = invoke_json(*args, "--resume")
    assert updated["reused"] == 1
    assert updated["artifacts"][1]["sha256"] == result["artifacts"][1]["sha256"]
    assert updated["artifacts"][2]["sha256"] != result["artifacts"][2]["sha256"]
    assert invoke_json(*args, "--resume", "--voice", "other")["reused"] == 0


def test_batch_resume_refuses_to_adopt_existing_untracked_audio(tmp_path: Path) -> None:
    script = tmp_path / "lines.txt"
    script.write_text("One line.\n")
    path = tmp_path / "000001.wav"
    path.write_bytes(b"Keep this file")
    result = invoke_json(
        "audio", "batch", str(script), "--out-dir", str(tmp_path), "--resume", expect=1
    )
    assert "no Yakbox checkpoint" in result["message"]
    assert path.read_bytes() == b"Keep this file"


def test_standalone_speech_uses_manifest_voice_rate_and_pronunciation(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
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
    original = FakeSpeechService.synthesize_to_file
    seen: list[SpeechSynthesisRequest] = []

    async def capture(
        self: FakeSpeechService,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        seen.append(request)
        return await original(self, request, destination, overwrite=overwrite)

    monkeypatch.setattr(FakeSpeechService, "synthesize_to_file", capture)
    path = book_workspace / "guest.wav"
    invoke_json(
        "audio",
        "speak",
        "A short speech.",
        "--manifest",
        str(manifest),
        "--profile",
        "guest",
        "--out",
        str(path),
    )
    [request] = seen
    assert (request.voice, request.profile, request.text) == (
        "guest",
        "guest",
        "A brief speech.",
    )
    with wave.open(str(path), "rb") as audio:
        assert audio.getframerate() == 24000
    invoke_json(
        "audio",
        "speak",
        "A short speech.",
        "--manifest",
        str(manifest),
        "--voice",
        "other",
        expect=2,
    )


def test_tts_encodes_an_mp3_and_preserves_it_on_destination_collision(
    tmp_path: Path,
) -> None:
    path = tmp_path / "speech.mp3"
    args = (
        "audio",
        "speak",
        "A short speech.",
        "--backend",
        "fake",
        "--format",
        "mp3",
        "--out",
        str(path),
    )
    output = invoke_json(*args)
    audio = inspect_audio(path)
    assert audio.valid and audio.format_name == "mp3"
    assert output["format"] == "mp3"
    assert output["bytes_written"] == path.stat().st_size
    digest = sha256_file(path)
    assert output["sha256"] == digest
    invoke_json(*args, expect=1)
    assert sha256_file(path) == digest
    assert not list(tmp_path.glob(".yakbox-tts-*"))


def test_multiple_targets_run_sequentially_with_a_temporary_media_limit(
    two_chapters: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with two_chapters.open("a", encoding="utf-8") as stream:
        stream.write(
            '\n[targets.second]\nextends = "default"\noutput_root = "build/second"\n'
        )
    execute = cli.execute_prepared
    observed = []

    async def track(
        prepared: PreparedBuild,
        *,
        dry_run: bool,
        resume: bool,
        progress: BuildProgressCallback | None,
    ) -> BuildResult:
        observed.append((prepared.target.name, prepared.target.media_concurrency))
        return await execute(
            prepared, dry_run=dry_run, resume=resume, progress=progress
        )

    monkeypatch.setattr(cli, "execute_prepared", track)
    result = invoke_json(
        "build",
        "--manifest",
        str(two_chapters),
        "--target",
        "second",
        "--target",
        "default",
        "--media-jobs",
        "1",
    )
    assert observed == [("second", 1), ("default", 1)]
    assert [item["target"] for item in result["builds"]] == ["second", "default"]
    assert all(item["status"] == "complete" for item in result["builds"])
    assert load_manifest(two_chapters).target("default").media_concurrency == 2
    later = invoke_json("plan", "--manifest", str(two_chapters))
    assert all(
        not work["pending_stages"] for work in later["preflight"]["chapter_work"]
    )


def test_plan_selects_numeric_chapter_id_even_when_it_matches_a_range(
    book_workspace: Path,
) -> None:
    (book_workspace / "source/book.md").write_text(
        "# 2\n\nFirst chapter.\n\n# Finale\n\nSecond chapter.\n"
    )
    manifest = book_workspace / "yakbox.toml"
    selected = invoke_json("plan", "--manifest", str(manifest), "--chapter", "0001-2")
    assert {node["chapter_id"] for node in selected["nodes"]} == {"0001-2"}
    ranged = invoke_json("plan", "--manifest", str(manifest), "--chapter", "1-2")
    assert {node["chapter_id"] for node in ranged["nodes"]} == {"0001-2", "0002-finale"}


def test_build_skip_excludes_the_chapter_and_refuses_partial_publication(
    two_chapters: Path,
) -> None:
    invoke_json(
        "release",
        "publish",
        "--build",
        "--manifest",
        str(two_chapters),
        "--exclude-chapter",
        "Appendix",
        expect=2,
    )
    invoke_json(
        "build", "--manifest", str(two_chapters), "--exclude-chapter", "1-2", expect=1
    )
    built = invoke_json(
        "build", "--manifest", str(two_chapters), "--exclude-chapter", "Appendix"
    )
    work = built["preflight"]["chapter_work"]
    assert [item["chapter_id"] for item in work] == ["0001-chapter-one"]
    assert not (two_chapters.parent / "build/yakbox/raw/0002-appendix.wav").exists()
    invoke_json("release", "check", "--manifest", str(two_chapters), expect=1)


def test_assemble_excerpt_uses_only_selected_master_and_preserves_title(
    two_chapters: Path,
) -> None:
    invoke_json(
        "build",
        "--manifest",
        str(two_chapters),
        "--chapter",
        "2",
        "--through",
        "master",
    )
    built = invoke_json(
        "release", "assemble", "--manifest", str(two_chapters), "--chapter", "2"
    )
    path = Path(built["path"])
    assert path.name.endswith("-excerpt.m4b")
    result = run_command(
        ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(path)],
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    chapters = json.loads(result.stdout)["chapters"]
    assert [entry["tags"]["title"] for entry in chapters] == ["Appendix"]
    invoke_json(
        "release",
        "assemble",
        "--manifest",
        str(two_chapters),
        "--chapter",
        "1",
        expect=1,
    )
    invoke_json("release", "assemble", "--manifest", str(two_chapters), expect=1)


def test_build_publish_and_release_export_verify_audio_in_delivery_order(
    two_chapters: Path,
    tmp_path: Path,
) -> None:
    built = invoke_json(
        "release", "publish", "--build", "--manifest", str(two_chapters)
    )
    release = Path(built["release_manifest"])
    snapshot = json.loads(release.read_bytes())
    validate_contract("audiobook-release", snapshot)
    destination = tmp_path / "delivery-mp3"
    args = (
        "release",
        "export",
        snapshot["release_id"],
        "--manifest",
        str(two_chapters),
    )
    spec = invoke_json(*args, "--format", "mp3", "--out", str(destination))
    assert spec["files"] == ["0001-chapter-one.mp3", "0002-appendix.mp3"]
    expected = [
        f"{item['sha256']}  {Path(item['path']).name}"
        for item in snapshot["delivery_mp3s"]
    ]
    assert (destination / "SHA256SUMS").read_text().splitlines() == expected
    for item in snapshot["delivery_mp3s"]:
        assert sha256_file(destination / Path(item["path"]).name) == item["sha256"]
    invoke_json(*args, "--out", str(destination), expect=1)
    source = release.parent / "mp3/0002-appendix.mp3"
    source.write_bytes(b"damaged snapshot")
    bad = tmp_path / "failed-copy"
    invoke_json(*args, "--out", str(bad), expect=1)
    assert not bad.exists()


def test_profile_tts_default_mp3_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    init = invoke_json("init", "--demo", "book")
    result = invoke_json(
        "audio",
        "speak",
        "One standalone line.",
        "--manifest",
        init["manifest"],
        "--format",
        "mp3",
    )
    path = tmp_path / "speech.mp3"
    assert Path(result["path"]) == path
    assert inspect_audio(path).format_name == "mp3"


def test_tts_overwrite_keeps_previous_audio_when_encoding_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "speech.mp3"
    path.write_bytes(b"Keep previous audio")

    def fail_encoding(*_args: object, **_kwargs: object) -> None:
        raise BuildError("Encoder stopped")

    monkeypatch.setattr(direct_speech, "encode_mp3", fail_encoding)
    invoke_json(
        "audio",
        "speak",
        "Replacement speech.",
        "--backend",
        "fake",
        "--format",
        "mp3",
        "--out",
        str(path),
        "--overwrite",
        expect=1,
    )
    assert path.read_bytes() == b"Keep previous audio"
    assert list(tmp_path.iterdir()) == [path]


def test_build_publish_rejects_limited_stages_before_writing(
    two_chapters: Path,
) -> None:
    invoke_json(
        "release",
        "publish",
        "--build",
        "--manifest",
        str(two_chapters),
        "--through",
        "master",
        expect=2,
    )
    assert not (two_chapters.parent / "build").exists()
