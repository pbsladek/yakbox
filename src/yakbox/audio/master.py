from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from yakbox._files import commit_temporary_file
from yakbox.audio.processes import run_command
from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError

DEFAULT_MASTERING_LUFS = -18.0
DEFAULT_MASTERING_TRUE_PEAK_DBFS = -3.0
_MIN_MASTERING_LUFS = -70
_MAX_MASTERING_LUFS = -5
_MIN_MASTERING_TRUE_PEAK = -9
MAX_MP3_QUALITY = 9
_MAX_FLAC_PCM_BYTES = 3
DEFAULT_WAV_BIT_DEPTH = 24
WAV_BIT_DEPTHS = (16, DEFAULT_WAV_BIT_DEPTH)
MIN_PLAYBACK_SPEED = 0.5
MAX_PLAYBACK_SPEED = 2.0


def validate_mastering_levels(lufs: float, true_peak_dbfs: float) -> None:
    """Validate the target levels accepted by FFmpeg loudness normalization."""
    if not _MIN_MASTERING_LUFS <= lufs <= _MAX_MASTERING_LUFS:
        raise ValidationError("mastering_lufs must be between -70 and -5")
    if not _MIN_MASTERING_TRUE_PEAK <= true_peak_dbfs <= 0:
        raise ValidationError("mastering_true_peak_dbfs must be between -9 and 0")


def master_wav(
    source: Path,
    destination: Path,
    *,
    sample_rate: int = 44_100,
    normalize: bool = True,
    overwrite: bool = False,
    loudness_lufs: float = DEFAULT_MASTERING_LUFS,
    true_peak_dbfs: float = DEFAULT_MASTERING_TRUE_PEAK_DBFS,
    bit_depth: int = DEFAULT_WAV_BIT_DEPTH,
    channels: int = 1,
) -> None:
    """Master one WAV file to the requested rate and loudness policy."""
    validate_mastering_levels(loudness_lufs, true_peak_dbfs)
    codec = _wav_codec(bit_depth)
    if type(channels) is not int or channels not in {1, 2}:
        raise ValidationError("Master WAV channels must be one or two")
    _require_ffmpeg()
    _require_source(source)
    _prepare(destination, overwrite)
    temporary = _temporary_for(destination)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
    ]
    if normalize:
        command.extend(
            ["-af", f"loudnorm=I={loudness_lufs:g}:TP={true_peak_dbfs:g}:LRA=11"]
        )
    command.extend(["-c:a", codec, str(temporary)])
    try:
        _run(command, temporary)
        commit_temporary_file(temporary, destination, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)


def _wav_codec(bit_depth: int) -> str:
    if type(bit_depth) is not int or bit_depth not in WAV_BIT_DEPTHS:
        raise ValidationError("WAV bit depth must be 16 or 24")
    return f"pcm_s{bit_depth}le"


def convert_wav_bit_depth(source: Path, destination: Path, bit_depth: int) -> None:
    """Change PCM precision while retaining the source rate and channel layout."""
    _transcode_wav(source, destination, ["-c:a", _wav_codec(bit_depth)], overwrite=True)


def encode_flac(source: Path, destination: Path) -> None:
    """Encode an integer PCM WAV without changing its samples."""
    _require_source(source)
    try:
        with wave.open(str(source), "rb") as reader:
            if reader.getsampwidth() > _MAX_FLAC_PCM_BYTES:
                raise ArtifactError("FLAC export requires PCM masters up to 24 bits")
    except (wave.Error, EOFError) as error:
        raise ArtifactError("FLAC export requires an integer PCM WAV master") from error
    _transcode_wav(source, destination, ["-c:a", "flac"])


def retime_wav(source: Path, destination: Path, speed: float) -> None:
    """Change narration tempo while preserving pitch."""
    if (
        not math.isfinite(speed)
        or not MIN_PLAYBACK_SPEED <= speed <= MAX_PLAYBACK_SPEED
    ):
        raise ValidationError("Playback speed must be between 0.5 and 2.0")
    try:
        with wave.open(str(source), "rb") as reader:
            tempo = _tempo_filter(reader, speed)
    except (wave.Error, EOFError) as error:
        raise ArtifactError("Playback speed requires a readable PCM WAV") from error
    _transcode_wav(source, destination, ["-af", tempo, "-c:a", "pcm_s24le"])


def _tempo_filter(reader: wave.Wave_read, speed: float) -> str:
    frames, rate = reader.getnframes(), reader.getframerate()
    tempo = f"atempo={speed}"
    if frames * 5 >= rate:
        return tempo
    if speed > 1.0:
        return _compress_short_silence(reader, speed)
    # A short clip can end before atempo has enough samples for overlap.
    output_frames = max(1, round(frames / speed))
    return f"apad=pad_len={rate // 5},{tempo},atrim=end_sample={output_frames}"


def _compress_short_silence(reader: wave.Wave_read, speed: float) -> str:
    # At this length atempo can skip a whole phoneme. Shorten only the edge silence.
    frames = reader.getnframes()
    width, channels = reader.getsampwidth(), reader.getnchannels()
    frame_width = width * channels
    payload = reader.readframes(frames)
    if len(payload) != frames * frame_width:
        raise ArtifactError("WAV ended before its declared frame count")
    silent = (b"\x80" if width == 1 else bytes(width)) * channels
    audible = [
        index // frame_width
        for index in range(0, len(payload), frame_width)
        if payload[index : index + frame_width] != silent
    ]
    if not audible:
        return f"atrim=end_sample={max(1, round(frames / speed))}"
    leading, last = audible[0], audible[-1]
    silence = frames - (last - leading + 1)
    keep = max(0, round(frames / speed) - (last - leading + 1))
    front = round(keep * leading / silence) if silence else 0
    return f"atrim=start_sample={leading - front}:end_sample={last + 1 + keep - front}"


def _transcode_wav(
    source: Path, destination: Path, options: list[str], *, overwrite: bool = False
) -> None:
    _require_ffmpeg()
    _prepare(destination, overwrite)
    temporary = _temporary_for(destination)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        *options,
        str(temporary),
    ]
    try:
        _run(command, temporary)
        commit_temporary_file(temporary, destination, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)


def encode_mp3(
    source: Path,
    destination: Path,
    *,
    bitrate: str = "192k",
    title: str | None = None,
    album: str | None = None,
    artist: str | None = None,
    album_artist: str | None = None,
    composer: str | None = None,
    genre: str | None = None,
    publisher: str | None = None,
    copyright: str | None = None,
    language: str | None = None,
    date: str | None = None,
    cover: Path | None = None,
    track: int | None = None,
    overwrite: bool = False,
    track_total: int | None = None,
    quality: int | None = None,
    subtitle: str | None = None,
) -> None:
    """Encode a WAV source as an atomic MP3 with optional book metadata."""
    if quality is not None and (
        type(quality) is not int or not 0 <= quality <= MAX_MP3_QUALITY
    ):
        raise ValidationError("MP3 quality must be an integer from 0 to 9")
    track_metadata = _track_tag(track, track_total)
    _require_ffmpeg()
    _require_source(source)
    _prepare(destination, overwrite)
    temporary = _temporary_for(destination)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source),
    ]
    if cover is not None:
        _require_source(cover)
        command.extend(
            [
                "-i",
                str(cover),
                "-map",
                "0:a:0",
                "-map",
                "1:v:0",
                "-c:v",
                "copy",
                "-disposition:v:0",
                "attached_pic",
            ]
        )
    else:
        command.extend(["-map", "0:a:0"])
    command.extend(["-c:a", "libmp3lame"])
    command.extend(["-b:a", bitrate] if quality is None else ["-q:a", str(quality)])
    metadata = {
        "title": title,
        "album": album,
        "TIT3": subtitle,
        "artist": artist,
        "album_artist": album_artist,
        "composer": composer,
        "genre": genre,
        "publisher": publisher,
        "copyright": copyright,
        "language": language,
        "date": date,
        "track": track_metadata,
    }
    for key, value in metadata.items():
        if value:
            command.extend(["-metadata", f"{key}={value}"])
    command.extend(["-f", "mp3", str(temporary)])
    try:
        _run(command, temporary)
        commit_temporary_file(temporary, destination, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)


def _track_tag(track: int | None, total: int | None) -> str | None:
    if total is not None:
        if track is None or not 1 <= track <= total:
            raise ValidationError(
                "MP3 track must be between one and the total track count"
            )
        return f"{track}/{total}"
    return str(track) if track is not None else None


def copy_audio(source: Path, destination: Path, *, overwrite: bool = False) -> None:
    _require_source(source)
    _prepare(destination, overwrite)
    temporary = _temporary_for(destination)
    try:
        shutil.copyfile(source, temporary)
        commit_temporary_file(temporary, destination, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise BackendUnavailableError(
            "FFmpeg is required for mastering and encoding; "
            "install ffmpeg or disable mastering"
        )


def _prepare(path: Path, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise ArtifactError(f"Output already exists: {path}")


def _require_source(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ArtifactError(f"Input audio is missing or empty: {path}")


def _temporary_for(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    temporary.unlink()
    return temporary


def _run(command: list[str], temporary: Path) -> None:
    try:
        result = run_command(command, timeout=600)
    except subprocess.TimeoutExpired as error:
        temporary.unlink(missing_ok=True)
        raise ArtifactError("FFmpeg timed out") from error
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise ArtifactError(f"Cannot start FFmpeg: {error}") from error
    if result.returncode:
        temporary.unlink(missing_ok=True)
        detail = result.stderr.strip()[-2048:]
        raise ArtifactError(f"FFmpeg failed: {detail}")
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise ArtifactError("FFmpeg produced no output")
