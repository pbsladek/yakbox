from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import pytest
from tests.support.media import probe_media

from yakbox.audiobook import (
    AudiobookManifest,
    assemble_release,
    build_audiobook,
    check_release,
    load_manifest,
)
from yakbox.speech import FakeSpeechService, SpeechArtifact, SpeechSynthesisRequest


def _copy_example(tmp_path: Path, name: str) -> AudiobookManifest:
    example = Path(__file__).parents[2] / "examples" / name
    workspace = shutil.copytree(
        example, tmp_path / name, ignore=shutil.ignore_patterns(".yakbox", "build")
    )
    return load_manifest(workspace / "yakbox.toml")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("tiny-book", "default"),
        ("pronunciation-heavy", "default"),
        ("multiple-voices", "narrator-edition"),
        ("multiple-voices", "character-edition"),
    ],
)
async def test_offline_example_builds_and_releases(
    tmp_path: Path, name: str, target: str
) -> None:
    manifest = _copy_example(tmp_path, name)
    result = await build_audiobook(manifest, target_name=target)
    assert result.status == "complete"
    release = check_release(manifest, target_name=target, write_manifest=True)
    assert release.complete and release.release_manifest is not None


@pytest.mark.asyncio
async def test_cast_edition_publishes_the_tagged_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _copy_example(tmp_path, "multiple-voices")
    calls: list[tuple[str, str]] = []
    synthesize = FakeSpeechService.synthesize_to_file

    async def record(
        self: FakeSpeechService,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        calls.append((request.voice, request.text))
        return await synthesize(self, request, destination, overwrite=overwrite)

    monkeypatch.setattr(FakeSpeechService, "synthesize_to_file", record)
    result = await build_audiobook(manifest, target_name="cast-edition")
    assert result.status == "complete"
    assert result.artifacts and all(
        item.logical_voices == ("narrator", "character") for item in result.artifacts
    )
    assert [voice for voice, text in calls if "station clock" in text] == ["narrator"]
    assert [voice for voice, text in calls if "night train" in text] == ["character"]
    release = check_release(manifest, target_name="cast-edition", write_manifest=True)
    assert release.complete and release.release_manifest is not None
    assert release.release_manifest.is_file()


@pytest.mark.asyncio
async def test_m4b_example_publishes_manuscript_chapters(tmp_path: Path) -> None:
    manifest = _copy_example(tmp_path, "m4b-release")
    result = await build_audiobook(manifest)
    assert result.status == "complete"
    release = check_release(manifest, write_manifest=True)
    assert release.complete and release.release_manifest is not None
    output = assemble_release(manifest)
    _assert_chapter_table(output, ("Morning", "Evening"), release.master_wavs)
    original = json.loads(output.with_suffix(".m4b.artifact.json").read_bytes())
    source = manifest.root / "source/book.md"
    source.write_text(source.read_text().replace("# Morning", "# Sunrise"))
    await build_audiobook(manifest)
    renamed = assemble_release(manifest)
    _assert_chapter_table(renamed, ("Sunrise", "Evening"), release.master_wavs)
    updated = json.loads(renamed.with_suffix(".m4b.artifact.json").read_bytes())
    assert updated["fingerprint"] != original["fingerprint"]


def _assert_chapter_table(
    output: Path, titles: tuple[str, ...], masters: tuple[Path, ...]
) -> None:
    chapters = probe_media(output)["chapters"]
    assert [chapter["tags"]["title"] for chapter in chapters] == list(titles)
    elapsed = 0.0
    for chapter, master in zip(chapters, masters, strict=True):
        assert float(chapter["start_time"]) == pytest.approx(elapsed, abs=0.001)
        with wave.open(str(master), "rb") as wav:
            elapsed += round(wav.getnframes() / wav.getframerate(), 3)
        assert float(chapter["end_time"]) == pytest.approx(elapsed, abs=0.001)


@pytest.mark.asyncio
async def test_selective_rebuild_example_changes_only_one_chapter(
    tmp_path: Path,
) -> None:
    manifest = _copy_example(tmp_path, "selective-rebuild")
    first = await build_audiobook(manifest)
    assert first.status == "complete" and len(first.artifacts) == 12
    release = check_release(manifest, write_manifest=True)
    assert release.complete and release.release_manifest is not None

    source = manifest.root / "source" / "book.md"
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            "The conductor checked the platform.",
            "The conductor carefully checked the empty platform.",
        ),
        encoding="utf-8",
    )
    second = await build_audiobook(load_manifest(manifest.path))

    assert len(second.reused_nodes) == 8
    assert len(second.artifacts) == 12
    assert {node.split(":")[0] for node in second.reused_nodes} == {
        "0001-first-stop",
        "0003-third-stop",
    }
