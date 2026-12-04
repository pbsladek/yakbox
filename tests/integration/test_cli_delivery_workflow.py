from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import pytest
from click.testing import CliRunner
from tests.schema_helpers import validate_contract
from tests.support.model_files import snapshot_files

from yakbox import cli
from yakbox._files import sha256_file
from yakbox.audio.processes import run_command
from yakbox.audiobook import release_assembly
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest, TextToSpeechService
from yakbox.speech.services import FakeSpeechService


def _invoke(*args: str, expect: int = 0) -> dict[str, Any]:
    result = CliRunner().invoke(cli.main, ["--json", *args])
    assert result.exit_code == expect, result.output or result.exception
    payload = json.loads(result.output)
    validate_contract("cli-output", payload)
    return cast(dict[str, Any], payload.get("error", payload.get("data")))


def _probe(path: Path) -> dict[str, Any]:
    result = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_chapters",
            "-of",
            "json",
            str(path),
        ],
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    return cast(dict[str, Any], json.loads(result.stdout))


@pytest.fixture
def three_chapters(book_workspace: Path) -> Path:
    with (book_workspace / "source/book.md").open("a", encoding="utf-8") as stream:
        stream.write(
            "\n# Second\n\nThe second passage.\n\n# Third\n\nThe third passage.\n"
        )
    return book_workspace / "yakbox.toml"


def test_batch_named_output_survives_reordering(tmp_path: Path) -> None:
    script, output = tmp_path / "script.csv", tmp_path / "outputs"
    script.write_text(
        "text,output\nA short opening.,intro.wav\nEnd credits.,Épilogue.WAV\n"
    )
    args = ("batch", str(script), "--backend", "fake", "--out-dir", str(output))
    first = _invoke(*args)
    assert [Path(item["path"]).name for item in first["artifacts"]] == [
        "intro.wav",
        "Épilogue.WAV",
    ]
    checkpoint = output / ".yakbox-batch/intro.json"
    validate_contract("batch-checkpoint", json.loads(checkpoint.read_bytes()))
    script.write_text(
        "text,output\nEnd credits.,Épilogue.WAV\nA short opening.,intro.wav\n"
    )
    resumed = _invoke(*args, "--resume")
    assert resumed["reused"] == 2
    assert resumed["artifacts"] == first["artifacts"][::-1]


@pytest.mark.parametrize(
    "output", ["../outside.wav", "nested/file.wav", "other.mp3", "INTRO.wav"]
)
def test_batch_rejects_unsafe_or_duplicate_names_before_writing(
    tmp_path: Path, output: str
) -> None:
    script = tmp_path / "script.yaml"
    root = tmp_path / "outputs"
    script.write_text(
        f"- text: First\n  output: intro.wav\n- text: Second\n  output: {output}\n"
    )
    _invoke("batch", str(script), "--out-dir", str(root), expect=1)
    assert not root.exists()


def test_project_commands_find_nearest_manifest_but_honor_explicit_paths(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested = book_workspace / "source" / "drafts"
    nested.mkdir()
    inner = Path(_invoke("init", str(nested), "--title", "Nested project")["manifest"])
    target = nested / "source"
    monkeypatch.chdir(target)
    implicit = _invoke("build", "--through", "synthesize")
    assert Path(implicit["artifacts"][0]).is_relative_to(inner.parent)
    outer = _invoke(
        "build", str(book_workspace / "yakbox.toml"), "--through", "synthesize"
    )
    assert not Path(outer["artifacts"][0]).is_relative_to(inner.parent)
    _invoke("validate", "yakbox.toml", expect=1)


def test_missing_builds_limit_chapters_and_keep_total_track_numbers(
    three_chapters: Path,
) -> None:
    manifest = str(three_chapters)
    _invoke("build", manifest, "--max-chapters", "1", expect=2)
    for chapter_id, track in (
        ("0001-chapter-one", "1/3"),
        ("0002-second", "2/3"),
        ("0003-third", "3/3"),
    ):
        built = _invoke("build", manifest, "--missing", "--max-chapters", "1")
        [work] = built["preflight"]["chapter_work"]
        assert work["chapter_id"] == chapter_id
        mp3 = three_chapters.parent / f"build/yakbox/release/mp3/{chapter_id}.mp3"
        assert _probe(mp3)["format"]["tags"]["track"] == track
    assert (
        _invoke("build", manifest, "--missing", "--max-chapters", "1")["status"]
        == "up_to_date"
    )


def test_mastering_change_reuses_narration_and_remasters_audio(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    _invoke("build", str(manifest))
    root = book_workspace / "build/yakbox"
    raw = root / "raw/0001-chapter-one.wav"
    master = root / "mastered/0001-chapter-one.wav"
    raw_before, master_before = sha256_file(raw), sha256_file(master)
    contents = manifest.read_text()
    manifest.write_text(
        contents.replace(
            "mastering = true",
            "mastering = true\nmastering_lufs = -28.0\nmastering_true_peak_dbfs = -6.0",
        )
    )
    actual = _invoke("build", str(manifest))
    [work] = actual["preflight"]["chapter_work"]
    assert work["reusable_stages"] == ["synthesize"]
    assert work["pending_stages"] == ["master", "encode_mp3", "inspect"]
    assert sha256_file(raw) == raw_before
    assert sha256_file(master) != master_before
    manifest.write_text(
        manifest.read_text().replace("mastering_lufs = -28.0", "mastering_lufs = -71.0")
    )
    invalid = _invoke("validate", str(manifest), expect=1)
    assert "mastering_lufs" in invalid["message"]


def test_one_off_reference_is_forwarded_to_local_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, output = tmp_path / "reference.wav", tmp_path / "speech.wav"
    _invoke(
        "tts",
        "A reference from a fixture.",
        "--backend",
        "fake",
        "--out",
        str(reference),
    )
    actual = FakeSpeechService.synthesize_to_file

    class CapturingSpeech(FakeSpeechService):
        async def synthesize_to_file(
            self,
            request: SpeechSynthesisRequest,
            destination: Path,
            *,
            overwrite: bool = False,
        ) -> SpeechArtifact:
            assert request.reference_audio == reference
            assert request.backend == "chatterbox-local"
            return await actual(self, request, destination, overwrite=overwrite)

    @asynccontextmanager
    async def backend(
        name: str, *, device: str | None = None
    ) -> AsyncGenerator[TextToSpeechService]:
        assert name == "chatterbox-local"
        assert device is None
        yield CapturingSpeech()

    monkeypatch.setattr(cli, "open_speech_backend", backend)
    result = _invoke(
        "tts",
        "Use this voice.",
        "--reference-audio",
        str(reference),
        "--out",
        str(output),
    )
    assert result["sha256"] == sha256_file(output)
    _invoke(
        "tts",
        "Wrong backend.",
        "--backend",
        "fake",
        "--reference-audio",
        str(reference),
        expect=1,
    )


@pytest.mark.parametrize("variant", ["original", "mlx-turbo"])
def test_verified_model_snippet_is_copyable_toml(tmp_path: Path, variant: str) -> None:
    model = snapshot_files(tmp_path / 'local "archive"', variant)
    _invoke(
        "models",
        "--record",
        str(model),
        "--variant",
        variant,
        "--repository",
        "ResembleAI/chatterbox",
        "--revision",
        "a" * 40,
        "--license",
        "Apache-2.0" if variant == "mlx-turbo" else "MIT",
    )
    verified = _invoke(
        "models",
        "--verify",
        str(model),
        "--variant",
        variant,
        "--profile-snippet",
        "named voice",
    )
    validate_contract("chatterbox-model", verified)
    human = CliRunner().invoke(
        cli.main,
        [
            "models",
            "--verify",
            str(model),
            "--variant",
            variant,
            "--profile-snippet",
            "named voice",
        ],
    )
    assert human.exit_code == 0, human.output
    assert tomllib.loads(human.output) == tomllib.loads(verified["profile_snippet"])
    snippet = tomllib.loads(verified["profile_snippet"])["profiles"]["named voice"]
    assert snippet["model_directory"] == str(model)
    assert snippet["model_fingerprint"] == verified["fingerprint"]
    assert snippet["variant"] == variant
    assert snippet.get("device") == ("auto" if variant == "mlx-turbo" else None)
    manifest = Path(_invoke("init", str(tmp_path / "book"))["manifest"])
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("\n" + verified["profile_snippet"] + "\n")
    _invoke("validate", str(manifest))
    (model / "extra.py").write_text("untrusted")
    _invoke(
        "models",
        "--verify",
        str(model),
        "--variant",
        variant,
        "--profile-snippet",
        "named voice",
        expect=1,
    )


def test_archived_m4b_uses_saved_metadata_and_refuses_changed_masters(
    three_chapters: Path,
) -> None:
    manifest = str(three_chapters)
    published = Path(_invoke("build", manifest, "--publish")["release_manifest"])
    three_chapters.write_text(
        three_chapters.read_text().replace('title = "Test Book"', 'title = "New Book"')
    )
    source = three_chapters.parent / "source/book.md"
    source.unlink()
    working = three_chapters.parent / "build/yakbox/mastered/0001-chapter-one.wav"
    working.write_bytes(b"Broken working master")
    result = _invoke("assemble", manifest, "--release", published.parent.name)
    probe = _probe(Path(result["path"]))
    assert [item["tags"]["title"] for item in probe["chapters"]] == [
        "Chapter One",
        "Second",
        "Third",
    ]
    assert probe["format"]["tags"]["title"] == "Test Book"
    master = published.parent / "wav/0002-second.wav"
    master.write_bytes(b"Broken archived master")
    _invoke("assemble", manifest, "--release", published.parent.name, expect=1)


def test_zip_export_streams_ordered_verified_audio_and_leaves_no_corrupt_zip(
    three_chapters: Path, tmp_path: Path
) -> None:
    manifest = str(three_chapters)
    published = Path(_invoke("build", manifest, "--publish")["release_manifest"])
    release = json.loads(published.read_bytes())
    args = ("release", "export", published.parent.name, "--manifest", manifest, "--zip")
    output = tmp_path / "delivery.zip"
    exported = _invoke(*args, "--to", str(output))
    assert exported["archive"] == str(output)
    assert exported["checksums"] == "SHA256SUMS"
    with ZipFile(output) as archive:
        assert archive.namelist() == [*exported["files"], "SHA256SUMS"]
        expected = []
        for chapter in release["delivery_mp3s"]:
            name = Path(chapter["path"]).name
            assert hashlib.sha256(archive.read(name)).hexdigest() == chapter["sha256"]
            expected.append(f"{chapter['sha256']}  {name}")
        assert archive.read("SHA256SUMS").decode().splitlines() == expected
    _invoke(*args, "--to", str(output), expect=1)
    corrupted = published.parent / "mp3/0003-third.mp3"
    corrupted.write_bytes(b"Broken delivery file")
    bad = tmp_path / "bad.zip"
    _invoke(*args, "--to", str(bad), expect=1)
    assert not bad.exists()
    assert not list(tmp_path.glob(".*.part.zip"))


@pytest.mark.parametrize("selector", ["1,no-such-chapter", "1,9", "1-4", "1,,3"])
def test_release_export_rejects_partial_chapter_selection(
    three_chapters: Path, tmp_path: Path, selector: str
) -> None:
    manifest = str(three_chapters)
    published = Path(_invoke("build", manifest, "--publish")["release_manifest"])
    destination = tmp_path / "exported"
    failure = _invoke(
        "release",
        "export",
        published.parent.name,
        "--manifest",
        manifest,
        "--chapter",
        selector,
        "--to",
        str(destination),
        expect=1,
    )
    assert "chapter" in failure["message"].lower()
    assert not destination.exists()


def test_exported_mp3_has_the_inherited_subtitle(three_chapters: Path) -> None:
    three_chapters.write_text(
        three_chapters.read_text().replace("[book]", '[book]\nsubtitle = "A Voyage"')
    )
    published = Path(
        _invoke("build", str(three_chapters), "--publish")["release_manifest"]
    )
    mp3 = published.parent / "mp3" / "0001-chapter-one.mp3"
    assert _probe(mp3)["format"]["tags"]["TIT3"] == "A Voyage"


def test_m4b_assembly_handles_newlines_in_the_workspace_path(
    three_chapters: Path, tmp_path: Path
) -> None:
    project = tmp_path / "book\nworkspace"
    shutil.copytree(three_chapters.parent / "source", project / "source")
    for filename in ("yakbox.toml", "pronunciations.toml"):
        shutil.copyfile(three_chapters.parent / filename, project / filename)
    manifest = str(project / "yakbox.toml")
    published = Path(_invoke("build", manifest, "--publish")["release_manifest"])
    for args in ((), ("--release", published.parent.name)):
        output = Path(_invoke("assemble", manifest, *args)["path"])
        assert len(_probe(output)["chapters"]) == 3


@pytest.mark.parametrize("fail_at", ["provenance", "output_record"])
def test_archived_m4b_publishes_no_partial_release(
    three_chapters: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    manifest = str(three_chapters)
    published = Path(_invoke("build", manifest, "--publish")["release_manifest"])
    releases = published.parent.parent
    initial = set(releases.iterdir())
    if fail_at == "provenance":
        sidecar = published.parent / "wav/0001-chapter-one.wav.artifact.json"
        sidecar.write_text("{invalid json")

        def reject_encoding(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Invalid provenance should be detected before encoding")

        monkeypatch.setattr(release_assembly, "assemble_m4b", reject_encoding)
    else:

        def fail_record(path: Path, *_args: object, **_kwargs: object) -> None:
            assert path.with_suffix("").with_suffix("").is_file()
            raise OSError("injected artifact record write failure")

        monkeypatch.setattr(release_assembly, "atomic_write_json", fail_record)
    _invoke("assemble", manifest, "--release", published.parent.name, expect=1)
    assert set(releases.iterdir()) == initial
