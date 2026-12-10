"""Reuse verified archived audio through independent copy-on-write snapshots."""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from yakbox._clone import clone_file
from yakbox._files import atomic_output_path, safe_child, sha256_file
from yakbox.contracts import is_schema_version, is_string_dict, schema_uri
from yakbox.errors import ArtifactError


class ReleaseStorage:
    """Select known digests from committed snapshots for one publication."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.resolve()
        self.previous = _archived_audio(self.output_root)
        self.shared_audio_bytes = 0
        self.copied_audio_bytes = 0

    def store(self, source: Path, destination: Path, *, audio: bool = True) -> str:
        """Commit verified bytes and report whether the filesystem shared extents."""
        destination = safe_child(self.output_root, destination)
        expected = sha256_file(source)
        size = source.stat().st_size
        candidates = tuple(self.previous.get(expected, ())) if audio else ()
        with atomic_output_path(destination) as staging:
            shared = _clone_verified((*candidates, source), staging, expected)
            if not shared:
                _copy_verified(source, staging, expected, size)
        if audio:
            if shared:
                self.shared_audio_bytes += size
            else:
                self.copied_audio_bytes += size
            self.previous.setdefault(expected, []).insert(0, destination)
        return expected


def _clone_verified(candidates: tuple[Path, ...], staging: Path, digest: str) -> bool:
    for source in candidates:
        staging.unlink(missing_ok=True)
        if not source.is_file() or source.is_symlink():
            continue
        if clone_file(source, staging):
            if sha256_file(staging) == digest:
                return True
        elif staging.exists():
            # A failed clone can leave an empty staging file.
            staging.unlink()
    return False


def _copy_verified(source: Path, staging: Path, digest: str, size: int) -> None:
    available = shutil.disk_usage(staging.parent).free
    if size > available:
        raise ArtifactError(
            f"Release copy requires {size} bytes but only {available} are free"
        )
    shutil.copyfile(source, staging)
    if sha256_file(staging) != digest:
        raise ArtifactError("Audio changed while publishing the release")


def _archived_audio(output: Path) -> dict[str, list[Path]]:
    releases = safe_child(output, output / "release")
    candidates: dict[str, list[Path]] = defaultdict(list)
    for manifest in sorted(releases.glob("*/release.json"), reverse=True):
        if manifest.is_symlink() or manifest.parent.is_symlink():
            continue
        document = _read_snapshot(manifest)
        if document is None:
            continue
        for key, extension in (("master_wavs", "wav"), ("delivery_mp3s", "mp3")):
            folder = manifest.parent / extension
            for path, digest in _snapshot_candidates(document.get(key), output, folder):
                candidates[digest].append(path)
    return dict(candidates)


def _read_snapshot(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_bytes())
    except OSError, ValueError:
        return None
    if (
        not is_string_dict(value)
        or value.get("$schema") != schema_uri("audiobook-release")
        or not is_schema_version(value.get("schema_version"))
        or value.get("release_id") != path.parent.name
    ):
        return None
    return value


def _snapshot_candidates(
    value: object, output: Path, folder: Path
) -> tuple[tuple[Path, str], ...]:
    if not isinstance(value, list) or folder.is_symlink():
        return ()
    result = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        relative, digest = entry.get("path"), entry.get("sha256")
        if not isinstance(relative, str) or not isinstance(digest, str):
            continue
        path = output / relative
        if path.parent == folder and re.fullmatch(r"[0-9a-f]{64}", digest):
            result.append((path, digest))
    return tuple(result)
