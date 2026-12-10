from __future__ import annotations

from pathlib import Path

import pytest

from yakbox.audiobook.build import (
    BuildRequest,
    audition_audiobook,
    check_release,
    prepare_build,
    preview_audiobook,
    publish_completed_build,
    run_audiobook_build,
)
from yakbox.audiobook.manifest import load_manifest
from yakbox.errors import BuildError, ValidationError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profiles", "matrix", "error"),
    [
        ((), (), "At least one"),
        (("default", "default"), (), "duplicate name"),
        (("default",), ("sample_rate",), "Invalid audition matrix"),
        (("default",), ("sample_rate=1,",), "Invalid audition matrix"),
        (("default",), ("sample_rate=1", "sample_rate=2"), "is repeated"),
        (("default",), ("sample_rate=0",), "must be positive"),
        (("default",), ("sample_rate=one",), "must be an integer"),
        (("local",), ("exaggeration=invalid",), "must be a number"),
        (("local",), ("cfg_weight=NaN",), "must be finite"),
        (("local",), ("device=TPU",), "device must be"),
        (("local",), ("seed=invalid",), "must be an integer"),
    ],
)
async def test_audition_rejects_unrenderable_variants_before_starting_workers(
    book_workspace: Path, profiles: tuple[str, ...], matrix: tuple[str, ...], error: str
) -> None:
    path = book_workspace / "yakbox.toml"
    with path.open("a") as stream:
        stream.write(
            '\n[profiles.local]\nbackend="chatterbox-local"\nvoice="narrator"\n'
        )
    manifest = load_manifest(path)
    with pytest.raises(ValidationError, match=error):
        await audition_audiobook(manifest, profiles=profiles, matrix=matrix)
    assert not (manifest.target("default").output_root / "auditions").exists()


@pytest.mark.asyncio
async def test_preview_and_audition_require_an_audible_sample(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    with pytest.raises(BuildError, match="must not be empty"):
        await preview_audiobook(manifest, text="   ")
    with pytest.raises(BuildError, match="must not be empty"):
        await audition_audiobook(manifest, profiles=("default",), text=" ")
    with pytest.raises(ValidationError):
        await audition_audiobook(
            manifest, profiles=("default",), chapter_selector="absent"
        )


@pytest.mark.asyncio
async def test_typed_stage_request_completes_even_if_a_progress_listener_fails(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    events = []

    def listener(event: object) -> None:
        events.append(event)
        raise RuntimeError("display disconnected")

    result = await run_audiobook_build(
        manifest, BuildRequest(through_stage="synthesize"), progress=listener
    )
    assert events
    assert result.status == "complete"
    assert all(item.path.is_file() for item in result.artifacts)
    assert result.artifacts and all(
        item.path.suffix == ".wav" for item in result.artifacts
    )
    with pytest.raises(BuildError, match="full target changed"):
        publish_completed_build(manifest, result)


def test_preparation_rejects_nonexecution_stages_and_bad_exclusions(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    for stage in ("bad", "release"):
        with pytest.raises(ValidationError):
            prepare_build(manifest, through_stage=stage)
    with pytest.raises(ValidationError):
        prepare_build(manifest, exclude_chapters=("missing",))
    with pytest.raises(ValidationError, match="label requires publishing"):
        check_release(manifest, label="candidate")
