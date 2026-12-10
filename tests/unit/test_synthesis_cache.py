from __future__ import annotations

import asyncio
import errno
import json
import os
import wave
from pathlib import Path

import pytest

from yakbox._files import sha256_bytes, sha256_file
from yakbox.audiobook import cache as cache_module
from yakbox.audiobook.cache import apply_cache_cleanup, plan_cache_cleanup
from yakbox.audiobook.journal import chapter_cache_lock, synthesis_cache_lock
from yakbox.errors import ArtifactError, BuildError


def _cache_entry(workspace: Path, fingerprint: str, data: bytes) -> Path:
    audio = (
        workspace / ".yakbox/cache/synthesis" / fingerprint[:2] / f"{fingerprint}.wav"
    )
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(data)
    audio.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "fingerprint": fingerprint,
                "size": len(data),
                "sha256": sha256_bytes(data),
            }
        ),
        encoding="utf-8",
    )
    return audio


def test_cache_cleanup_rejects_a_root_symlink_outside_the_workspace(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    audio = _cache_entry(outside, "a" * 64, b"keep this audio")
    workspace = tmp_path / "workspace"
    linked = workspace / ".yakbox/cache/synthesis"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(outside / ".yakbox/cache/synthesis", target_is_directory=True)

    with pytest.raises(ArtifactError, match="escapes managed root"):
        plan_cache_cleanup(workspace, max_bytes=0)

    assert audio.read_bytes() == b"keep this audio"


def test_cache_cleanup_revalidates_all_candidates_before_deleting_any(
    tmp_path: Path,
) -> None:
    first = _cache_entry(tmp_path, "a" * 64, b"first cached chunk")
    second = _cache_entry(tmp_path, "b" * 64, b"second cached chunk")
    plan = plan_cache_cleanup(tmp_path, max_bytes=0)
    _cache_entry(tmp_path, "b" * 64, b"newly regenerated second chunk")

    with pytest.raises(ArtifactError, match="changed after planning"):
        apply_cache_cleanup(plan)

    assert first.is_file()
    assert second.read_bytes() == b"newly regenerated second chunk"


def _pin_entry(workspace: Path, fingerprint: str) -> None:
    raw = workspace / "chapter.wav"
    raw.write_bytes(b"current assembled chapter")
    assembly = workspace / ".yakbox/assemblies/chapter.json"
    assembly.parent.mkdir(parents=True)
    assembly.write_text(
        json.dumps(
            {
                "raw_audio": "chapter.wav",
                "raw_sha256": sha256_file(raw),
                "chunks": [{"cache_fingerprint": fingerprint}],
            }
        ),
        encoding="utf-8",
    )


def test_cache_cleanup_preserves_chunks_pinned_after_planning(tmp_path: Path) -> None:
    fingerprint = "a" * 64
    audio = _cache_entry(tmp_path, fingerprint, b"cached chunk")
    plan = plan_cache_cleanup(tmp_path, max_bytes=0)
    _pin_entry(tmp_path, fingerprint)

    with pytest.raises(ArtifactError, match="changed after planning"):
        apply_cache_cleanup(plan)

    assert audio.is_file()


def test_cache_cleanup_preserves_pinned_chunks_with_invalid_metadata(
    tmp_path: Path,
) -> None:
    fingerprint = "a" * 64
    audio = _cache_entry(tmp_path, fingerprint, b"cached chunk")
    audio.with_suffix(".json").write_bytes(b"broken JSON")
    _pin_entry(tmp_path, fingerprint)

    assert plan_cache_cleanup(tmp_path, max_bytes=0).candidates == ()


@pytest.mark.parametrize("metadata", [b"broken JSON", b"\xff\xfe"])
def test_unpinned_corrupt_metadata_is_a_cleanup_candidate(
    tmp_path: Path, metadata: bytes
) -> None:
    audio = _cache_entry(tmp_path, "a" * 64, b"cached chunk")
    audio.with_suffix(".json").write_bytes(metadata)

    plan = plan_cache_cleanup(tmp_path)

    assert len(plan.candidates) == 1
    assert not plan.candidates[0].valid
    assert apply_cache_cleanup(plan) == 1
    assert not audio.exists()


@pytest.mark.parametrize("same_filesystem", [True, False])
def test_cache_survives_replacement_of_chunk_staging_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_filesystem: bool
) -> None:
    staged = tmp_path / "chunk.wav"
    with wave.open(str(staged), "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(480))
    digest = sha256_file(staged)

    def cross_device(_source: Path, _destination: Path) -> None:
        raise OSError(errno.EXDEV, "different filesystems")

    if not same_filesystem:
        monkeypatch.setattr(os, "link", cross_device)
    cache_module.store_cached_chunk(tmp_path, digest, staged)
    cached = cache_module.cached_chunk(tmp_path, digest)
    assert cached is not None
    assert staged.samefile(cached) == same_filesystem
    replacement = tmp_path / "normalized.wav"
    replacement.write_bytes(b"normalized staging data")
    replacement.replace(staged)
    staged.unlink()
    assert sha256_file(cached) == digest


def test_orphan_sidecars_obey_pins_and_count_once(tmp_path: Path) -> None:
    keep = _cache_entry(tmp_path, "a" * 64, b"one")
    remove = _cache_entry(tmp_path, "b" * 64, b"two")
    _pin_entry(tmp_path, keep.stem)
    keep.unlink()
    remove.unlink()
    orphan = remove.with_suffix(".json")
    orphan.write_bytes(b"unreadable metadata")
    other = orphan.with_name("unrelated.json")
    other.write_text("{}")

    inventory = cache_module.inventory_synthesis_cache(tmp_path)
    assert inventory.invalid_entries == 2
    plan = plan_cache_cleanup(tmp_path)
    assert [entry.metadata_path for entry in plan.candidates] == [orphan]
    assert plan.bytes_reclaimed == orphan.stat().st_size
    assert apply_cache_cleanup(plan) == 1
    assert keep.with_suffix(".json").exists()
    assert other.exists()
    assert not orphan.exists()


@pytest.mark.asyncio
async def test_chapter_waits_for_cleanup_and_can_share_lock(tmp_path: Path) -> None:
    attempting = asyncio.Event()
    acquired = asyncio.Event()

    async def chapter() -> None:
        attempting.set()
        async with chapter_cache_lock(tmp_path):
            acquired.set()
            with synthesis_cache_lock(tmp_path, shared=True):
                pass

    with synthesis_cache_lock(tmp_path, shared=False):
        task = asyncio.create_task(chapter())
        await asyncio.wait_for(attempting.wait(), timeout=2)
        assert not acquired.is_set()
    await asyncio.wait_for(task, timeout=2)
    assert acquired.is_set()


def test_cleanup_holds_lock_until_last_file_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _cache_entry(tmp_path, "a" * 64, b"unreferenced")
    plan = plan_cache_cleanup(tmp_path, max_bytes=0)
    original = Path.unlink
    checked: list[Path] = []

    def unlink_while_chapter_attempts_to_start(
        path: Path, missing_ok: bool = False
    ) -> None:
        with (
            pytest.raises(BuildError, match="already locked"),
            synthesis_cache_lock(tmp_path, shared=True),
        ):
            pytest.fail("chapter acquired lock during eviction")
        checked.append(path)
        original(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_while_chapter_attempts_to_start)
    assert apply_cache_cleanup(plan) == 1
    assert checked == [audio, audio.with_suffix(".json")]


def test_orphan_cleanup_unlinks_metadata_symlink_only(tmp_path: Path) -> None:
    audio = _cache_entry(tmp_path, "a" * 64, b"one")
    audio.unlink()
    metadata = audio.with_suffix(".json")
    original = metadata.with_name("notes.json")
    metadata.rename(original)
    metadata.symlink_to(original)
    assert apply_cache_cleanup(plan_cache_cleanup(tmp_path)) == 1
    assert original.is_file()
    assert not metadata.is_symlink()


def test_cache_retention_preserves_recent_entries_and_handles_empty_cache(
    tmp_path: Path,
) -> None:
    assert apply_cache_cleanup(plan_cache_cleanup(tmp_path, max_age_days=1)) == 0
    with pytest.raises(ArtifactError, match="non-negative"):
        plan_cache_cleanup(tmp_path, max_age_days=-1)
    with pytest.raises(ArtifactError, match="non-negative"):
        plan_cache_cleanup(tmp_path, max_bytes=-1)
    staged = tmp_path / "staged.wav"
    with wave.open(str(staged), "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", ""))
        writer.writeframes(bytes(480))
    payload = staged.read_bytes()
    old = _cache_entry(tmp_path, "a" * 64, payload)
    recent = _cache_entry(tmp_path, "b" * 64, payload)
    os.utime(old, (1, 1))
    assert (
        apply_cache_cleanup(
            plan_cache_cleanup(
                tmp_path, max_age_days=1, max_bytes=recent.stat().st_size
            )
        )
        == 1
    )
    assert recent.read_bytes() == payload and not old.exists()
