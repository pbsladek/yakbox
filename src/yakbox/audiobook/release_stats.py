"""Read release lengths and payload sizes without decoding chapter audio."""

from __future__ import annotations

import math
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from yakbox._files import safe_child
from yakbox.errors import ArtifactError


@dataclass(frozen=True, slots=True)
class ReleaseStatistics:
    chapter_count: int
    duration_seconds: float | None
    wav_bytes: int | None
    mp3_bytes: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self, dict_factory=dict[str, object])


def measure_release(
    chapters: int, masters: tuple[Path, ...] | None, delivery: tuple[Path, ...] | None
) -> ReleaseStatistics:
    return ReleaseStatistics(
        chapters,
        _wav_duration(masters),
        _file_sizes(masters),
        _file_sizes(delivery),
    )


def snapshot_statistics(
    raw: dict[str, object], output: Path, snapshot: Path
) -> ReleaseStatistics:
    saved = raw.get("statistics")
    if isinstance(saved, dict):
        count = _nonnegative_integer(saved.get("chapter_count"))
        if count is not None:
            return ReleaseStatistics(
                count,
                _nonnegative_seconds(saved.get("duration_seconds")),
                _nonnegative_integer(saved.get("wav_bytes")),
                _nonnegative_integer(saved.get("mp3_bytes")),
            )
    master_entries, mp3_entries = raw.get("master_wavs"), raw.get("delivery_mp3s")
    chapters = raw.get("chapters")
    count = next(
        (
            len(entries)
            for entries in (chapters, master_entries, mp3_entries)
            if isinstance(entries, list) and entries
        ),
        0,
    )
    return measure_release(
        count,
        _archive_files(master_entries, output, snapshot / "wav"),
        _archive_files(mp3_entries, output, snapshot / "mp3"),
    )


def _nonnegative_integer(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _nonnegative_seconds(value: object) -> float | None:
    if isinstance(value, float | int) and not isinstance(value, bool):
        try:
            if math.isfinite(value) and value >= 0:
                return float(value)
        except OverflowError:
            pass
    return None


def _archive_files(value: object, output: Path, root: Path) -> tuple[Path, ...] | None:
    if not isinstance(value, list):
        return None
    try:
        root = safe_child(root.parent, root)
        paths = []
        for entry in value:
            if not isinstance(entry, dict) or not isinstance(
                path := entry.get("path"), str
            ):
                return None
            audio = safe_child(root, output / path)
            if audio.parent != root or not audio.is_file():
                return None
            paths.append(audio)
    except ArtifactError, OSError, ValueError:
        return None
    return tuple(paths)


def _wav_duration(paths: tuple[Path, ...] | None) -> float | None:
    if paths is None:
        return None
    duration = 0.0
    try:
        for path in paths:
            with wave.open(str(path), "rb") as clip:
                duration += clip.getnframes() / clip.getframerate()
    except OSError, EOFError, wave.Error:
        return None
    return duration


def _file_sizes(paths: tuple[Path, ...] | None) -> int | None:
    if paths is None:
        return None
    try:
        return sum(path.stat().st_size for path in paths)
    except OSError:
        return None
