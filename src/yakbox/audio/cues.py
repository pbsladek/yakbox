"""Mix timed effects and music into chapter audio using bounded media processes."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import atomic_output_path, sha256_file
from yakbox.audio.master import _require_ffmpeg, _run
from yakbox.errors import ArtifactError

MAX_AUDIO_CUES_PER_CHAPTER = 64


@dataclass(frozen=True, slots=True)
class AudioCue:
    name: str
    path: Path
    sha256: str
    mode: str = "insert"
    gain_db: float = -12.0
    fade_in_ms: int = 0
    fade_out_ms: int = 0


@dataclass(frozen=True, slots=True)
class PlacedCue:
    cue: AudioCue
    frame: int


@dataclass(frozen=True, slots=True)
class AudioInsertion:
    """Inserted audio length at a point in the source WAV, measured in raw frames."""

    raw_frame: int
    frames: int


@dataclass(frozen=True, slots=True)
class _AudioLayout:
    rate: int
    channels: int
    frames: int


def mix_chapter_cues(
    source: Path, destination: Path, cues: tuple[PlacedCue, ...], *, content_end: int
) -> tuple[AudioInsertion, ...]:
    """Insert clips or mix them under narration at raw sample positions."""
    _require_ffmpeg()
    layout = _read_layout(source)
    if len(cues) > MAX_AUDIO_CUES_PER_CHAPTER:
        raise ArtifactError("Chapter contains too many sound cues")
    with (
        TemporaryDirectory(dir=destination.parent) as staging,
        atomic_output_path(destination) as output,
    ):
        assets = _prepare_cues(cues, Path(staging), layout)
        inputs = [
            argument
            for path in (source, *assets.values())
            for argument in (
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(path),
            )
        ]
        clip_frames = {
            path: _read_layout(asset).frames for path, asset in assets.items()
        }
        graph = _chapter_graph(layout, cues, assets, clip_frames, content_end)
        _run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                *inputs,
                "-filter_complex",
                graph,
                "-map",
                "[mixed]",
                "-c:a",
                "pcm_s24le",
                "-f",
                "wav",
                "-y",
                str(output),
            ],
            output,
        )
    return tuple(
        AudioInsertion(item.frame, clip_frames[item.cue.path])
        for item in cues
        if item.cue.mode == "insert"
    )


def _read_layout(path: Path) -> _AudioLayout:
    try:
        with wave.open(str(path), "rb") as source:
            result = _AudioLayout(
                source.getframerate(), source.getnchannels(), source.getnframes()
            )
    except (OSError, wave.Error, EOFError) as error:
        raise ArtifactError("Audio cue mixing requires readable PCM WAV") from error
    if result.channels not in {1, 2} or result.frames < 1:
        raise ArtifactError("Audio cue mixing requires nonempty mono or stereo PCM WAV")
    return result


def _prepare_cues(
    cues: tuple[PlacedCue, ...], staging: Path, layout: _AudioLayout
) -> dict[Path, Path]:
    assets: dict[Path, Path] = {}
    for item in cues:
        source = item.cue.path
        if source in assets:
            continue
        output = staging / f"{len(assets)}.wav"
        _verify_cue(item.cue)
        _run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-ac",
                str(layout.channels),
                "-ar",
                str(layout.rate),
                "-c:a",
                "pcm_s24le",
                str(output),
            ],
            output,
        )
        _verify_cue(item.cue)
        assets[source] = output
    return assets


def _verify_cue(cue: AudioCue) -> None:
    if not cue.path.is_file() or sha256_file(cue.path) != cue.sha256:
        raise ArtifactError(f"Audio cue {cue.name} changed after the build was planned")


def _chapter_graph(
    layout: _AudioLayout,
    cues: tuple[PlacedCue, ...],
    assets: dict[Path, Path],
    clip_frames: dict[Path, int],
    content_end: int,
) -> str:
    asset_positions = {path: index for index, path in enumerate(assets, 1)}
    filters: list[str] = []
    for index, item in enumerate(cues):
        filters.append(
            _cue_filter(
                index,
                item.cue,
                asset_positions[item.cue.path],
                clip_frames[item.cue.path],
                layout.rate,
            )
        )
    inserts = [
        (index, cue) for index, cue in enumerate(cues) if cue.cue.mode == "insert"
    ]
    filters.extend(_insert_filters(inserts, layout.frames))
    overlay_end = content_end + sum(clip_frames[item.cue.path] for _, item in inserts)
    overlays = []
    for index, item in enumerate(cues):
        if item.cue.mode != "overlay":
            continue
        delay = item.frame + sum(
            clip_frames[insert.cue.path]
            for _, insert in inserts
            if insert.frame <= item.frame
        )
        if delay >= overlay_end:
            filters.append(f"[cue{index}]anullsink")
            continue
        filters.append(
            f"[cue{index}]atrim=end_sample={overlay_end - delay},"
            f"adelay={delay}S:all=1[overlay{index}]"
        )
        overlays.append(f"[overlay{index}]")
    head = "[narrated]"
    if overlays:
        filters.append(
            f"{head}{''.join(overlays)}"
            f"amix=inputs={len(overlays) + 1}:duration=first:normalize=0[combined]"
        )
        head = "[combined]"
    filters.append(f"{head}alimiter=limit=0.98:level=false:latency=true[mixed]")
    return ";".join(filters)


def _cue_filter(
    index: int, cue: AudioCue, asset_index: int, frames: int, rate: int
) -> str:
    fade_in = min(frames // 2, rate * cue.fade_in_ms // 1000)
    fade_out = min(frames // 2, rate * cue.fade_out_ms // 1000)
    filters = [f"volume={cue.gain_db:g}dB"]
    if fade_in:
        filters.append(f"afade=t=in:ss=0:ns={fade_in}")
    if fade_out:
        filters.append(f"afade=t=out:ss={frames - fade_out}:ns={fade_out}")
    return f"[{asset_index}:a:0]{','.join(filters)}[cue{index}]"


def _insert_filters(inserts: list[tuple[int, PlacedCue]], total: int) -> list[str]:
    cursor = 0
    filters = []
    pieces = []
    for index, item in inserts:
        if not cursor <= item.frame <= total:
            raise ArtifactError("Audio cue lies outside its chapter")
        if item.frame > cursor:
            filters.append(_slice(cursor, item.frame, f"voice{index}"))
            pieces.append(f"[voice{index}]")
        pieces.append(f"[cue{index}]")
        cursor = item.frame
    if cursor < total:
        filters.append(_slice(cursor, total, "voice_end"))
        pieces.append("[voice_end]")
    filters.append(f"{''.join(pieces)}concat=n={len(pieces)}:v=0:a=1[narrated]")
    return filters


def _slice(start: int, end: int, label: str) -> str:
    return (
        f"[0:a:0]atrim=start_sample={start}:end_sample={end},asetpts=N/SR/TB[{label}]"
    )
