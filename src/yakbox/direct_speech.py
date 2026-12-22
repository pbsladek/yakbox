"""Standalone speech synthesis with the same profiles used by book builds."""

from __future__ import annotations

import math
import shutil
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import atomic_output_path, sha256_file
from yakbox.audio import inspect_audio
from yakbox.audio.master import encode_mp3, retime_wav
from yakbox.audio.processes import run_media
from yakbox.audiobook.backend import BackendSession, resolved_speech
from yakbox.audiobook.manifest import AudiobookManifest, BackendProfile
from yakbox.audiobook.sources import apply_pronunciations
from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError
from yakbox.speech import (
    AudioFormat,
    HostedUsageReportingService,
    HostedUsageSnapshot,
    SpeechArtifact,
    SpeechSynthesisRequest,
    TextToSpeechService,
)

MIN_SPEECH_SPEED = 0.5
MAX_SPEECH_SPEED = 2.0


async def synthesize_profile_text(
    text: str,
    manifest: AudiobookManifest,
    profile_name: str | None,
    *,
    destination: Path,
    output_format: AudioFormat,
    overwrite: bool,
    seed: int | None = None,
    speed: float = 1.0,
) -> tuple[SpeechArtifact, HostedUsageSnapshot | None]:
    """Apply a book's lexicon and render with its named voice profile."""
    profile = manifest.profile(profile_name or manifest.target("default").profile)
    request = profile_request(
        manifest, profile, text, output_format=output_format, seed=seed
    )
    with TemporaryDirectory(prefix="yakbox-tts-") as work:
        session = BackendSession.for_profile(profile).open(
            manifest, Path(work) / "worker.log"
        )
        return await synthesize_text(
            request, session, destination=destination, overwrite=overwrite, speed=speed
        )


def profile_request(
    manifest: AudiobookManifest,
    profile: BackendProfile,
    text: str,
    *,
    output_format: AudioFormat = AudioFormat.WAV,
    seed: int | None = None,
) -> SpeechSynthesisRequest:
    """Apply the lexicon and resolve a named profile into a synthesis request."""
    voice, sample_rate, project, use_hd, reference_audio, chatterbox, drama3 = (
        resolved_speech(profile, manifest)
    )
    if seed is not None:
        if chatterbox is None:
            raise ValidationError("A seed requires a local Chatterbox profile")
        chatterbox = replace(chatterbox, seed=seed)
    locale = next(
        (
            target.spoken_locale
            for target in manifest.targets
            if target.name == "default"
        ),
        None,
    )
    return SpeechSynthesisRequest(
        text=apply_pronunciations(text, manifest.pronunciations, spoken_locale=locale),
        voice=voice,
        backend=profile.backend,
        profile=profile.name,
        output_format=output_format,
        sample_rate=sample_rate,
        project=project,
        use_hd=use_hd,
        reference_audio=reference_audio,
        chatterbox=chatterbox,
        drama3=drama3,
    )


async def synthesize_text(
    request: SpeechSynthesisRequest,
    session: AbstractAsyncContextManager[TextToSpeechService],
    *,
    destination: Path,
    overwrite: bool,
    speed: float = 1.0,
) -> tuple[SpeechArtifact, HostedUsageSnapshot | None]:
    """Render speech with optional pitch-preserving tempo and encoding."""
    if not math.isfinite(speed) or not MIN_SPEECH_SPEED <= speed <= MAX_SPEECH_SPEED:
        raise ValidationError("Speech speed must be between 0.5 and 2.0")
    if request.output_format is AudioFormat.WAV and speed == 1.0:
        async with session as service:
            artifact = await service.synthesize_to_file(
                request, destination, overwrite=overwrite
            )
            return artifact, await _usage(service)
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise BackendUnavailableError(
            "FFmpeg and FFprobe are required for MP3 or tempo-adjusted speech"
        )
    return await _synthesize_processed(
        request, session, destination=destination, overwrite=overwrite, speed=speed
    )


async def _synthesize_processed(
    request: SpeechSynthesisRequest,
    session: AbstractAsyncContextManager[TextToSpeechService],
    *,
    destination: Path,
    overwrite: bool,
    speed: float,
) -> tuple[SpeechArtifact, HostedUsageSnapshot | None]:
    if destination.exists() and not overwrite:
        raise ArtifactError(f"Output already exists: {destination}")
    with (
        atomic_output_path(destination, overwrite=overwrite) as output,
        TemporaryDirectory(dir=output.parent, prefix=".yakbox-tts-") as work,
    ):
        wav = Path(work) / "speech.wav"
        async with session as service:
            artifact = await service.synthesize_to_file(
                replace(request, output_format=AudioFormat.WAV), wav
            )
            usage = await _usage(service)
        await run_media(_process_speech, wav, output, request.output_format, speed)
        inspection = await run_media(inspect_audio, output)
        if (
            not inspection.valid
            or request.output_format.value not in inspection.format_name
        ):
            raise ArtifactError("Processed speech failed audio inspection")
        encoded = replace(
            artifact,
            path=destination.resolve(),
            output_format=request.output_format,
            bytes_written=output.stat().st_size,
            sha256=sha256_file(output),
            duration_seconds=inspection.duration_seconds,
            sample_rate=inspection.sample_rate,
        )
    return encoded, usage


def _process_speech(
    source: Path, output: Path, format_: AudioFormat, speed: float
) -> None:
    if speed != 1.0:
        adjusted = source.with_name("tempo.wav")
        retime_wav(source, adjusted, speed)
        source = adjusted
    if format_ is AudioFormat.MP3:
        encode_mp3(source, output, overwrite=True)
    else:
        shutil.copyfile(source, output)


async def _usage(service: TextToSpeechService) -> HostedUsageSnapshot | None:
    if isinstance(service, HostedUsageReportingService):
        return await service.usage_snapshot()
    return None
