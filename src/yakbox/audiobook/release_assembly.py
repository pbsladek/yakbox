"""Assemble an M4B from a saved release without consulting working chapter audio."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import atomic_output_path, atomic_write_json, safe_child, sha256_file
from yakbox.audio import assemble_m4b
from yakbox.audiobook.artifacts import (
    ArtifactKind,
    ArtifactRecord,
    artifact_metadata_path,
    load_artifact_record,
)
from yakbox.audiobook.delivery import (
    export_destination,
    publish_export,
    safe_book_name,
    snapshot_chapter_titles,
)
from yakbox.audiobook.journal import new_run_id, target_lock
from yakbox.audiobook.manifest import (
    BuildTarget,
    find_target,
    load_release_cover,
    load_release_targets,
    parse_audio_bitrate,
)
from yakbox.audiobook.release_export import (
    load_snapshot,
    snapshot_audio,
)
from yakbox.errors import ArtifactError


def assemble_snapshot(manifest: Path, *, target_name: str, release_id: str) -> Path:
    """Build an M4B from digest-verified archived masters and saved book metadata."""
    manifest = manifest.expanduser().resolve()
    target = find_target(load_release_targets(manifest), target_name)
    with target_lock(
        manifest.parent / ".yakbox", target.name, output_root=target.output_root
    ):
        return _assemble_snapshot(manifest, target, release_id)


def _assemble_snapshot(manifest: Path, target: BuildTarget, release_id: str) -> Path:
    output = target.output_root
    snapshot, document = load_snapshot(output, target.name, release_id)
    files = snapshot_audio(document, output, snapshot, "wav")
    provenance = _snapshot_provenance(target, files)
    book = _snapshot_book(document.get("book"))
    run_id = new_run_id()
    destination = safe_child(
        output,
        output
        / "release"
        / run_id
        / f"{safe_book_name(book['title'])}-{release_id}.m4b",
    )
    with TemporaryDirectory(prefix=".yakbox-assemble-", dir=snapshot.parent) as work:
        staging = Path(work) / "delivery"
        rendered = staging / destination.name
        _render_snapshot(
            snapshot, document, files, rendered, target=target, manifest=manifest
        )
        record = _snapshot_assembly_record(
            target,
            release_id,
            destination,
            run_id,
            files,
            rendered=rendered,
            provenance=provenance,
        )
        atomic_write_json(
            artifact_metadata_path(rendered),
            record.to_dict(root=output),
            overwrite=False,
        )
        publish_export(staging, destination.parent)
    return destination


def export_snapshot_m4b(
    manifest: Path, target_name: str, release_id: str, destination: Path
) -> Path:
    """Assemble an immutable snapshot directly into a new delivery file."""
    targets = load_release_targets(manifest)
    target = find_target(targets, target_name)
    output = target.output_root
    snapshot, document = load_snapshot(output, target_name, release_id)
    files = snapshot_audio(document, output, snapshot, "wav")
    destination = export_destination(targets, destination)
    with atomic_output_path(destination) as temporary:
        _render_snapshot(
            snapshot, document, files, temporary, target=target, overwrite=True
        )
    return destination


def _render_snapshot(
    snapshot: Path,
    document: dict[str, object],
    files: tuple[tuple[Path, str], ...],
    destination: Path,
    *,
    target: BuildTarget,
    manifest: Path | None = None,
    overwrite: bool = False,
) -> None:
    _verify_masters(files)
    masters = tuple(path for path, _ in files)
    book = _snapshot_book(document.get("book"))
    titles = _snapshot_titles(document.get("chapters"), masters)
    cover = _archived_cover(snapshot, book, manifest)
    bitrate = parse_audio_bitrate(
        document.get("m4b_bitrate", target.m4b_bitrate), "saved M4B bitrate"
    )
    assemble_m4b(
        masters,
        destination,
        title=book["title"],
        author=book.get("author"),
        narrator=book.get("narrator"),
        subtitle=book.get("subtitle"),
        genre=book.get("genre"),
        publisher=book.get("publisher"),
        copyright=book.get("copyright"),
        language=book.get("language"),
        date=book.get("publication_date"),
        series=book.get("series"),
        series_position=book.get("series_position"),
        cover=cover,
        chapter_titles=titles,
        bitrate=bitrate,
        overwrite=overwrite,
    )
    _verify_masters(files)


def _archived_cover(
    snapshot: Path, book: dict[str, str], manifest: Path | None
) -> Path | None:
    expected = book.get("cover_sha256")
    if path := book.get("cover_path"):
        cover = safe_child(snapshot, snapshot / path)
        if not cover.is_file() or sha256_file(cover) != expected:
            raise ArtifactError("Archived cover differs from its release manifest")
        return cover
    if (
        expected
        and manifest is not None
        and (current := load_release_cover(manifest)) is not None
        and current.is_file()
        and sha256_file(current) == expected
    ):
        return current
    return None


def _verify_masters(files: tuple[tuple[Path, str], ...]) -> None:
    for path, digest in files:
        if not path.is_file() or sha256_file(path) != digest:
            raise ArtifactError(
                f"Archived master differs from its release manifest: {path.name}"
            )


def _snapshot_book(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not isinstance(value.get("title"), str):
        raise ArtifactError("Release is missing book metadata")
    return {
        key: item
        for key, item in value.items()
        if isinstance(key, str) and isinstance(item, str)
    }


def _snapshot_titles(value: object, masters: tuple[Path, ...]) -> tuple[str, ...]:
    if value is None:
        return tuple(path.stem for path in masters)
    titles = snapshot_chapter_titles(value)
    if set(titles) != {path.stem for path in masters}:
        raise ArtifactError("Release chapter titles do not match its masters")
    return tuple(titles[path.stem] for path in masters)


def _snapshot_provenance(
    target: BuildTarget, files: tuple[tuple[Path, str], ...]
) -> tuple[ArtifactRecord, ...]:
    provenance = []
    for source, digest in files:
        sidecar = safe_child(target.output_root, artifact_metadata_path(source))
        if sidecar.is_file():
            record = load_artifact_record(sidecar, root=target.output_root)
            if record.path != source or record.sha256 != digest:
                raise ArtifactError(
                    f"Archived artifact record does not match {source.name}"
                )
            provenance.append(record)
    return tuple(provenance)


def _snapshot_assembly_record(
    target: BuildTarget,
    release_id: str,
    output: Path,
    run_id: str,
    files: tuple[tuple[Path, str], ...],
    *,
    rendered: Path,
    provenance: tuple[ArtifactRecord, ...],
) -> ArtifactRecord:
    voices = tuple(
        dict.fromkeys(voice for item in provenance for voice in item.logical_voices)
    )
    disclosures = {item.watermark_disclosure for item in provenance}
    digest = sha256_file(rendered)
    return ArtifactRecord(
        schema_version=1,
        id=f"{target.name}:release:{run_id}:m4b",
        kind=ArtifactKind.RELEASE,
        path=output,
        sha256=digest,
        size=rendered.stat().st_size,
        fingerprint=digest,
        target=target.name,
        run_id=run_id,
        protected=True,
        media_type="audio/mp4",
        dependencies=tuple(
            f"{target.name}:release:{release_id}:wav:{path.stem}" for path, _ in files
        ),
        logical_voice=voices[0] if len(voices) == 1 else None,
        logical_voices=voices,
        watermark_disclosure=disclosures.pop() if len(disclosures) == 1 else None,
    )
