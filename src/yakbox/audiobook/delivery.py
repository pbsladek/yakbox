"""Shared filesystem and chapter selection rules for release delivery."""

import json
import re
from pathlib import Path
from typing import cast

from yakbox._files import sha256_file
from yakbox.audiobook.manifest import BuildTarget
from yakbox.audiobook.planner import select_chapters
from yakbox.audiobook.sources import Chapter
from yakbox.errors import ArtifactError

type ExportFiles = tuple[tuple[Path, str], ...]


def safe_book_name(value: str) -> str:
    return re.sub(r"[^\w-]+", "-", value.casefold()).strip("-") or "audiobook"


def load_release_document(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"Cannot read release manifest {path}: {error}") from error
    if not isinstance(raw, dict) or not isinstance(raw.get("release_id"), str):
        raise ArtifactError(f"Invalid release manifest: {path}")
    return cast(dict[str, object], raw)


def export_destination(targets: tuple[BuildTarget, ...], destination: Path) -> Path:
    if destination.exists() or destination.is_symlink():
        raise ArtifactError(f"Export destination already exists: {destination}")
    destination = destination.resolve()
    if any(destination.is_relative_to(target.output_root) for target in targets):
        raise ArtifactError("Export destination must be outside managed build output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def publish_export(staging: Path, destination: Path) -> None:
    destination.mkdir()
    try:
        staging.replace(destination)
    except OSError:
        destination.rmdir()
        raise


def select_audio(files: ExportFiles, metadata: object, selector: str) -> ExportFiles:
    titles = snapshot_chapter_titles(metadata)
    chapters = tuple(
        Chapter(path.stem, titles.get(path.stem, path.stem), order, path, ())
        for order, (path, _) in enumerate(files, 1)
    )
    selected = {chapter.id for chapter in select_chapters(chapters, selector)}
    return tuple(item for item in files if item[0].stem in selected)


def verify_export_digest(path: Path, digest: str) -> None:
    if not path.is_file() or sha256_file(path) != digest:
        raise ArtifactError(f"Release file differs from its manifest: {path.name}")


def snapshot_chapter_titles(metadata: object) -> dict[str, str]:
    """Extract unique titles keyed by the archived chapter ID."""
    if metadata is None:
        return {}
    if not isinstance(metadata, list):
        raise ArtifactError("Invalid release chapter metadata")
    titles: dict[str, str] = {}
    for chapter in metadata:
        if not isinstance(chapter, dict):
            raise ArtifactError("Invalid release chapter metadata")
        identity, title = chapter.get("id"), chapter.get("title")
        if (
            not isinstance(identity, str)
            or not isinstance(title, str)
            or identity in titles
        ):
            raise ArtifactError("Invalid or duplicate release chapter metadata")
        titles[identity] = title
    return titles
