"""Built-wheel import and typing smoke test for the public SDK."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Literal, assert_type

from yakbox import ValidationError, YakboxError
from yakbox.audiobook import (
    AudiobookManifest,
    BuildProgress,
    BuildRequest,
    BuildResult,
    load_manifest,
    run_audiobook_build,
)
from yakbox.contracts import runtime_metadata
from yakbox.diagnostics import DoctorReport, run_doctor
from yakbox.speech import (
    AudioFormat,
    SpeechArtifact,
    SpeechBackendOptions,
    SpeechSynthesisRequest,
    TextToSpeechService,
    open_configured_speech_backend,
)

PUBLIC_MODULES = (
    "yakbox",
    "yakbox.audio",
    "yakbox.audiobook",
    "yakbox.diagnostics",
    "yakbox.speech",
)


def progress(event: BuildProgress) -> None:
    _ = (event.event.value, event.stage.value)


async def consume_build(manifest: AudiobookManifest) -> BuildResult:
    result = await run_audiobook_build(
        manifest,
        BuildRequest(dry_run=True),
        progress=progress,
    )
    return assert_type(result, BuildResult)


async def consume_speech() -> None:
    async with open_configured_speech_backend(
        "fake",
        SpeechBackendOptions(),
    ) as service:
        assert_type(service, TextToSpeechService)
        artifact = await service.synthesize_to_file(
            SpeechSynthesisRequest(
                text="typed consumer",
                voice="narrator",
                output_format=AudioFormat.WAV,
            ),
            Path("consumer.wav"),
        )
        assert_type(artifact, SpeechArtifact)


def type_surface(
    service: TextToSpeechService,
    doctor: DoctorReport,
) -> tuple[bool, int]:
    return service.capabilities.synthesis, len(doctor.diagnostics)


def import_surface() -> None:
    metadata = runtime_metadata("audio-inspection")
    assert_type(metadata["schema_version"], Literal[1])
    assert_type(metadata["timestamp"], str)
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            getattr(module, name)


def references() -> tuple[object, ...]:
    return (
        ValidationError,
        YakboxError,
        load_manifest,
        run_doctor,
    )


if __name__ == "__main__":
    import_surface()
