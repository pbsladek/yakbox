"""Compose standalone PCM WAV clips with the audiobook join rules."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox.audio.master import copy_audio
from yakbox.audiobook.synthesis import _wav_params, normalize_speech_wavs
from yakbox.errors import ArtifactError, ValidationError
from yakbox.speech.waves import WavJoinPart, concatenate_wavs

_MIN_CLIPS = 2


def join_clips(clips: tuple[Path, ...], output: Path, *, overwrite: bool) -> Path:
    """Write one WAV, reconciling mixed source formats without touching the inputs."""
    if len(clips) < _MIN_CLIPS:
        raise ValidationError("Provide at least two PCM WAV clips")
    output = output.resolve()
    if output.suffix.casefold() != ".wav":
        raise ValidationError("Join output must be a .wav file")
    if output in {clip.resolve() for clip in clips}:
        raise ValidationError("Join output must differ from the input clips")
    if output.exists() and not overwrite:
        raise ArtifactError(f"Output already exists: {output}")
    shapes = tuple(_wav_params(clip) for clip in clips)
    if all(shape == shapes[0] for shape in shapes):
        concatenate_wavs(tuple(map(WavJoinPart, clips)), output, overwrite=overwrite)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".yakbox-join-", dir=output.parent) as stage:
            copies = tuple(Path(stage) / f"{index}.wav" for index in range(len(clips)))
            for clip, copy in zip(clips, copies, strict=True):
                copy_audio(clip, copy)
            normalize_speech_wavs(copies, preferred_sample_rate=shapes[0][2])
            concatenate_wavs(
                tuple(map(WavJoinPart, copies)), output, overwrite=overwrite
            )
    return output
