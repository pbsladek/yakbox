"""Copy the verified audio of an immutable release for delivery."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from yakbox._files import (
    atomic_output_path,
    atomic_write_bytes,
    safe_child,
    sha256_file,
)
from yakbox.audio.master import copy_audio, encode_flac
from yakbox.audiobook.build import _load_release_document
from yakbox.audiobook.manifest import BuildTarget, find_target, load_release_targets
from yakbox.audiobook.planner import _select_chapters
from yakbox.audiobook.sources import Chapter
from yakbox.contracts import schema_uri
from yakbox.errors import ArtifactError, ValidationError

_FILES_BY_FORMAT = {"mp3": "delivery_mp3s", "wav": "master_wavs"}

type _ExportFiles = tuple[tuple[Path, str], ...]


@dataclass(frozen=True, slots=True)
class _DeliveryFile:
    source: Path
    digest: str
    name: str


@dataclass(frozen=True, slots=True)
class ReleaseExport:
    """Exported chapter names in the release's delivery order."""

    path: Path
    files: tuple[str, ...]
    cover: str | None = None


def export_release(
    manifest_path: Path,
    release_id: str,
    *,
    target_name: str,
    destination: Path,
    audio_format: str,
    archive: bool = False,
    playlist: bool = False,
    chapter_selector: str | None = None,
    include_cover: bool = False,
    filename_style: str = "id",
) -> ReleaseExport:
    """Publish verified copies and SHA256SUMS into a fresh destination."""
    targets = load_release_targets(manifest_path)
    output = find_target(targets, target_name).output_root
    snapshot, raw = load_snapshot(output, target_name, release_id)
    archived_format = "wav" if audio_format == "flac" else audio_format
    archived = snapshot_audio(raw, output, snapshot, archived_format)
    files = (
        _select_audio(archived, raw.get("chapters"), chapter_selector)
        if chapter_selector is not None
        else archived
    )
    names = _delivery_names(archived, raw.get("chapters"), filename_style)
    cover = tuple(
        _DeliveryFile(path, digest, path.name)
        for path, digest in (
            _cover_file(snapshot, raw.get("book")) if include_cover else ()
        )
    )
    destination = _export_destination(targets, destination)
    with TemporaryDirectory(prefix=".yakbox-export-", dir=destination.parent) as work:
        staging = Path(work)
        if audio_format == "flac":
            files = _convert_masters(files, staging / "flac")
        delivery = tuple(
            _DeliveryFile(path, digest, names[path.stem] + path.suffix)
            for path, digest in files
        )
        payload = _playlist(delivery) if playlist else None
        _write_export(
            delivery + cover, destination, payload, archive=archive, staging=staging
        )
    return ReleaseExport(
        destination,
        tuple(item.name for item in delivery),
        cover[0].name if cover else None,
    )


def _delivery_names(
    archived: _ExportFiles, metadata: object, style: str
) -> dict[str, str]:
    if style == "id":
        return {path.stem: path.stem for path, _ in archived}
    if style != "title":
        raise ValidationError(f"Unsupported release filename style: {style}")
    titles = snapshot_chapter_titles(metadata)
    width = max(2, len(str(len(archived))))
    return {
        path.stem: f"{index:0{width}d} - "
        + _filename_title(titles.get(path.stem, path.stem))
        for index, (path, _) in enumerate(archived, 1)
    }


def _filename_title(value: str) -> str:
    title = unicodedata.normalize("NFC", value)
    cleaned = "".join(
        " "
        if char in '/\\<>:"|?*' or unicodedata.category(char).startswith("C")
        else char
        for char in title
    )
    bounded = " ".join(cleaned.split()).encode()[:180].decode(errors="ignore")
    return bounded.rstrip(". ") or "Chapter"


def _export_destination(targets: tuple[BuildTarget, ...], destination: Path) -> Path:
    if destination.exists() or destination.is_symlink():
        raise ArtifactError(f"Export destination already exists: {destination}")
    destination = destination.resolve()
    if any(destination.is_relative_to(target.output_root) for target in targets):
        raise ArtifactError("Export destination must be outside managed build output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def _write_export(
    files: tuple[_DeliveryFile, ...],
    destination: Path,
    playlist: bytes | None,
    *,
    archive: bool,
    staging: Path,
) -> None:
    if len({item.name.casefold() for item in files}) != len(files):
        raise ArtifactError("Export files would have duplicate names")
    if archive:
        _write_zip(files, destination, playlist)
    else:
        folder = staging / "delivery"
        folder.mkdir()
        _copy_release_files(files, folder, playlist)
        _publish_export(folder, destination)


def _select_audio(files: _ExportFiles, metadata: object, selector: str) -> _ExportFiles:
    titles = snapshot_chapter_titles(metadata)
    chapters = tuple(
        Chapter(path.stem, titles.get(path.stem, path.stem), order, path, ())
        for order, (path, _) in enumerate(files, 1)
    )
    selected = {
        chapter.id for chapter in _select_chapters(chapters, selector, strict=True)
    }
    return tuple(item for item in files if item[0].stem in selected)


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


def _cover_file(snapshot: Path, book: object) -> _ExportFiles:
    if not isinstance(book, dict):
        raise ArtifactError("Release has no archived cover")
    value, digest = book.get("cover_path"), book.get("cover_sha256")
    if not isinstance(value, str) or not isinstance(digest, str):
        raise ArtifactError("Release has no archived cover")
    assets = safe_child(snapshot, snapshot / "assets")
    cover = safe_child(assets, snapshot / value)
    if (
        cover.parent != assets
        or re.fullmatch(r"cover(?:\.[a-z0-9]+)?", cover.name) is None
        or re.fullmatch(r"[a-f0-9]{64}", digest) is None
    ):
        raise ArtifactError("Invalid archived cover path or digest")
    return ((cover, digest),)


def _convert_masters(files: _ExportFiles, root: Path) -> _ExportFiles:
    root.mkdir()
    converted: list[tuple[Path, str]] = []
    for source, digest in files:
        _verify_export_digest(source, digest)
        destination = root / f"{source.stem}.flac"
        encode_flac(source, destination)
        _verify_export_digest(source, digest)
        converted.append((destination, sha256_file(destination)))
    return tuple(converted)


def _verify_export_digest(path: Path, digest: str) -> None:
    if not path.is_file() or sha256_file(path) != digest:
        raise ArtifactError(f"Release file differs from its manifest: {path.name}")


def load_snapshot(
    output: Path, target_name: str, release_id: str
) -> tuple[Path, dict[str, object]]:
    """Find and validate the named immutable release manifest."""
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", release_id) is None:
        raise ValidationError("A release ID must be a single directory name")
    releases = safe_child(output, output / "release")
    snapshot = safe_child(releases, releases / release_id)
    if snapshot.name != release_id or snapshot.parent != releases:
        raise ArtifactError("Release directory does not match its requested ID")
    raw = _load_release_document(safe_child(snapshot, snapshot / "release.json"))
    if (
        raw.get("$schema") != schema_uri("audiobook-release")
        or raw.get("schema_version") != 1
        or raw.get("release_id") != release_id
        or raw.get("target", target_name) != target_name
    ):
        raise ArtifactError("Release manifest does not match the requested snapshot")
    return snapshot, raw


def snapshot_audio(
    document: dict[str, object], output: Path, snapshot: Path, audio_format: str
) -> tuple[tuple[Path, str], ...]:
    """Resolve the recorded, ordered audio files within a release snapshot."""
    field = _FILES_BY_FORMAT.get(audio_format)
    if field is None:
        raise ValidationError(f"Unsupported release audio format: {audio_format}")
    values = document.get(field)
    if not isinstance(values, list) or not values:
        raise ArtifactError(f"Release contains no {audio_format.upper()} chapters")
    root = safe_child(snapshot, snapshot / audio_format)
    files: list[tuple[Path, str]] = []
    names: set[str] = set()
    for item in values:
        if not isinstance(item, dict):
            raise ArtifactError("Invalid export audio entry")
        path_value, digest = item.get("path"), item.get("sha256")
        if not isinstance(path_value, str) or not isinstance(digest, str):
            raise ArtifactError("Invalid export audio path or digest")
        path = safe_child(root, output / path_value)
        name = path.name.casefold()
        if (
            path.parent != root
            or path.suffix.casefold() != f".{audio_format}"
            or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            or name in names
            or "\n" in name
            or "\r" in name
            or "\\" in name
        ):
            raise ArtifactError("Invalid or duplicate export audio file")
        names.add(name)
        files.append((path, digest))
    return tuple(files)


def _copy_release_files(
    files: tuple[_DeliveryFile, ...], staging: Path, playlist: bytes | None
) -> None:
    checksums = []
    for item in files:
        copy = staging / item.name
        copy_audio(item.source, copy)
        if sha256_file(copy) != item.digest:
            raise ArtifactError(f"Release audio digest changed: {item.source.name}")
        checksums.append(f"{item.digest}  {item.name}\n")
    if playlist is not None:
        atomic_write_bytes(staging / "playlist.m3u8", playlist)
        checksums.append(_playlist_checksum(playlist))
    atomic_write_bytes(staging / "SHA256SUMS", "".join(checksums).encode())


def _write_zip(
    files: tuple[_DeliveryFile, ...], destination: Path, playlist: bytes | None
) -> None:
    checksums = []
    with (
        atomic_output_path(destination) as path,
        ZipFile(path, "w", compression=ZIP_STORED) as archive,
    ):
        for item in files:
            source = item.source
            if not source.is_file() or source.stat().st_size == 0:
                raise ArtifactError(f"Release audio is missing or empty: {source.name}")
            digest = hashlib.sha256()
            with (
                source.open("rb") as audio,
                archive.open(item.name, "w", force_zip64=True) as member,
            ):
                for block in iter(lambda: audio.read(1024 * 1024), b""):
                    digest.update(block)
                    member.write(block)
            if digest.hexdigest() != item.digest:
                raise ArtifactError(f"Release audio digest changed: {source.name}")
            checksums.append(f"{item.digest}  {item.name}\n")
        if playlist is not None:
            archive.writestr("playlist.m3u8", playlist)
            checksums.append(_playlist_checksum(playlist))
        archive.writestr("SHA256SUMS", "".join(checksums).encode())


def _playlist(files: tuple[_DeliveryFile, ...]) -> bytes:
    return ("#EXTM3U\n" + "".join(f"./{item.name}\n" for item in files)).encode()


def _playlist_checksum(payload: bytes) -> str:
    return f"{hashlib.sha256(payload).hexdigest()}  playlist.m3u8\n"


def _publish_export(staging: Path, destination: Path) -> None:
    destination.mkdir()
    try:
        staging.replace(destination)
    except OSError:
        destination.rmdir()
        raise
