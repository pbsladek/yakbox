from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from yakbox._files import atomic_output_path
from yakbox.audio.inspect import AudioInspection, inspect_audio
from yakbox.audio.processes import run_command
from yakbox.errors import ArtifactError, BackendUnavailableError


def assemble_m4b(
    chapters: tuple[Path, ...],
    destination: Path,
    *,
    title: str,
    author: str | None = None,
    narrator: str | None = None,
    subtitle: str | None = None,
    genre: str | None = None,
    publisher: str | None = None,
    copyright: str | None = None,
    language: str | None = None,
    date: str | None = None,
    series: str | None = None,
    series_position: str | None = None,
    cover: Path | None = None,
    chapter_titles: tuple[str, ...] | None = None,
    bitrate: str = "192k",
    overwrite: bool = False,
) -> None:
    """Assemble ordered chapter audio into an atomic, metadata-rich M4B file."""
    _validate_assembly_inputs(chapters, destination, overwrite=overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(
            prefix=".yakbox-m4b-", dir=destination.parent
        ) as directory,
        atomic_output_path(destination, overwrite=overwrite) as output,
    ):
        staging = Path(directory)
        list_path = staging / "chapters.txt"
        metadata_path = staging / "chapters.ffmetadata"
        inspections = tuple(inspect_audio(chapter) for chapter in chapters)
        if chapter_titles is not None and len(chapter_titles) != len(chapters):
            raise ArtifactError("M4B chapter_titles must match the chapter count")
        _write_chapter_metadata(
            metadata_path,
            inspections,
            title=title,
            author=author,
            chapter_titles=chapter_titles,
        )
        _write_concat_list(list_path, inspections)
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-i",
            str(metadata_path),
        ]
        if cover is not None:
            if not cover.is_file():
                raise ArtifactError(f"Missing M4B cover image: {cover}")
            command.extend(["-i", str(cover)])
        command.extend(
            [
                "-map",
                "0:a:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c:a",
                "aac",
                "-b:a",
                bitrate,
            ]
        )
        if cover is not None:
            command.extend(
                [
                    "-map",
                    "2:v:0",
                    "-c:v",
                    "copy",
                    "-disposition:v:0",
                    "attached_pic",
                ]
            )
        metadata = {
            "title": title,
            "artist": author,
            "composer": narrator,
            "description": subtitle,
            "genre": genre,
            "publisher": publisher,
            "copyright": copyright,
            "language": language,
            "date": date,
            "show": series,
            "episode_sort": series_position,
        }
        for key, value in metadata.items():
            if value:
                command.extend(["-metadata", f"{key}={value}"])
        command.extend(["-f", "ipod", "-y", str(output)])
        _run_ffmpeg_assembly(command)
        inspection = inspect_audio(output)
        if not inspection.valid:
            raise ArtifactError(
                "Assembled M4B is invalid: " + "; ".join(inspection.issues)
            )


def _validate_assembly_inputs(
    chapters: tuple[Path, ...],
    destination: Path,
    *,
    overwrite: bool,
) -> None:
    if not chapters:
        raise ArtifactError("At least one chapter is required for assembly")
    if shutil.which("ffmpeg") is None:
        raise BackendUnavailableError("FFmpeg is required for M4B assembly")
    if destination.exists() and not overwrite:
        raise ArtifactError(f"Output already exists: {destination}")
    missing = next((chapter for chapter in chapters if not chapter.is_file()), None)
    if missing is not None:
        raise ArtifactError(f"Missing chapter for assembly: {missing}")
    if len({chapter.resolve() for chapter in chapters}) != len(chapters):
        raise ArtifactError("Assembly chapters must not contain duplicates")


def _run_ffmpeg_assembly(command: list[str]) -> None:
    try:
        result = run_command(command, timeout=1800)
    except subprocess.TimeoutExpired as error:
        raise ArtifactError("FFmpeg assembly timed out") from error
    except OSError as error:
        raise ArtifactError(f"Cannot start FFmpeg assembly: {error}") from error
    if result.returncode:
        raise ArtifactError(f"FFmpeg assembly failed: {result.stderr[-2048:]}")


def _write_concat_list(
    destination: Path, chapters: tuple[AudioInspection, ...]
) -> None:
    formats = {(item.codec, item.sample_rate, item.channels) for item in chapters}
    codec, rate, channels = (
        (
            "pcm_s24le",
            max(item.sample_rate for item in chapters),
            max(item.channels for item in chapters),
        )
        if len(formats) > 1
        else next(iter(formats))
    )
    with destination.open("w", encoding="utf-8") as stream:
        for index, item in enumerate(chapters):
            if (item.codec, item.sample_rate, item.channels) != (codec, rate, channels):
                chapter = destination.with_name(f"chapter-{index}.wav")
                _run_ffmpeg_assembly(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        *(["-f", "wav"] if item.format_name == "wav" else []),
                        "-i",
                        str(item.path),
                        "-map",
                        "0:a:0",
                        "-ar",
                        str(rate),
                        "-ac",
                        str(channels),
                        "-c:a",
                        codec,
                        str(chapter),
                    ]
                )
            else:
                # FFconcat reads one file per line, so stage inputs under safe names.
                chapter = destination.with_name(f"chapter-{index}.audio")
                chapter.symlink_to(item.path)
            stream.write(f"file '{chapter.name}'\n")


def _write_chapter_metadata(
    destination: Path,
    chapters: tuple[AudioInspection, ...],
    *,
    title: str,
    author: str | None,
    chapter_titles: tuple[str, ...] | None,
) -> None:
    lines = [";FFMETADATA1", f"title={_escape_metadata(title)}"]
    if author:
        lines.append(f"artist={_escape_metadata(author)}")
    start = 0
    for index, inspection in enumerate(chapters):
        if not inspection.valid:
            raise ArtifactError(
                f"Cannot assemble invalid chapter {inspection.path}: "
                + "; ".join(inspection.issues)
            )
        duration = max(1, round(inspection.duration_seconds * 1_000))
        end = start + duration
        chapter_title = (
            chapter_titles[index] if chapter_titles else inspection.path.stem
        )
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start}",
                f"END={end}",
                f"title={_escape_metadata(chapter_title)}",
            ]
        )
        start = end
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _escape_metadata(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", " ")
    )
