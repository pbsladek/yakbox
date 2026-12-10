"""Speech-analysis results and worker dependencies for contract tests."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import override

from yakbox._files import sha256_file
from yakbox.errors import WorkerProtocolError
from yakbox.speech.analysis_fingerprints import text_fingerprint
from yakbox.speech.analysis_models import (
    AlignmentPurpose,
    AudioSpan,
    ConversionIdentity,
    ExecutionIdentity,
    ForcedAlignmentResult,
    ForcedAlignmentUnit,
    ModelArtifactIdentity,
    ParakeetEvidence,
    QwenEvidence,
    RecognitionResult,
    RecognitionToken,
    ScoreKind,
    WhisperEvidence,
)
from yakbox.speech.analysis_services import (
    ForcedAligner,
    SpeechRecognizer,
)
from yakbox.speech.analysis_worker import EngineFactory

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def make_execution() -> ExecutionIdentity:
    return ExecutionIdentity(
        worker_artifact_digest=SHA_A,
        lock_digest=SHA_B,
        python_version="3.14.0",
        os_family="Darwin",
        os_version="26.0",
        architecture="arm64",
        mlx_version="1.0",
        metal_version=None,
        device_class="m5-64gb",
        determinism_mode="greedy",
        decode_seeds=(),
    )


def make_model(engine: str) -> ModelArtifactIdentity:
    return ModelArtifactIdentity(
        engine=engine,
        backend_package=f"{engine}-package",
        backend_version="1.0",
        adapter_version=1,
        worker_protocol_version=1,
        converted_repository=f"example/{engine}",
        converted_revision="1" * 40,
        converted_directory_fingerprint=SHA_A,
        upstream_repository=f"upstream/{engine}",
        upstream_revision="2" * 40,
        conversion=ConversionIdentity(
            source="upstream",
            tool="converter",
            tool_version="1",
            recipe_fingerprint=SHA_B,
            precision_policy="bf16",
            verified=True,
        ),
        precision="bf16",
        decode_fingerprint=SHA_C,
    )


def _evidence(engine: str) -> WhisperEvidence | ParakeetEvidence | QwenEvidence:
    if engine == "whisper":
        return WhisperEvidence(-0.1, 1.0, 0.01, 0.0)
    if engine == "parakeet":
        return ParakeetEvidence(0.99, "greedy", 1_920_000, 240_000)
    return QwenEvidence("stop", 0, 2)


def make_recognition(
    engine: str,
    tokens: tuple[str, ...],
    *,
    calibration_fingerprint: str = SHA_C,
    issues: tuple[str, ...] = (),
    span: AudioSpan | None = None,
) -> RecognitionResult:
    audio_span = span or AudioSpan(SHA_A, 0, 16_000, 16_000)
    recognized = tuple(
        RecognitionToken(
            token,
            index * 100,
            (index + 1) * 100,
            0.99,
            ScoreKind.PROBABILITY,
            calibration_fingerprint,
        )
        for index, token in enumerate(tokens)
    )
    joined = "\u001f".join(tokens)
    return RecognitionResult(
        engine=engine,
        model=make_model(engine),
        execution=make_execution(),
        span=audio_span,
        requested_language="en",
        detected_language="en" if engine == "whisper" else None,
        normalized_transcript_hash=text_fingerprint(joined),
        raw_transcript_hash=text_fingerprint(" ".join(tokens)),
        score_calibration_fingerprint=calibration_fingerprint,
        tokens=recognized,
        evidence=_evidence(engine),
        issues=issues,
    )


def make_forced_alignment(span: AudioSpan | None = None) -> ForcedAlignmentResult:
    audio_span = span or AudioSpan(SHA_A, 0, 16_000, 16_000)
    return ForcedAlignmentResult(
        engine="qwen-forced",
        model=make_model("qwen-forced"),
        execution=make_execution(),
        span=audio_span,
        purpose=AlignmentPurpose.NON_AUTHORITATIVE,
        aligner_text_hash=SHA_A,
        expected_lexical_span_hash=SHA_B,
        units=(ForcedAlignmentUnit(SHA_C, 10, 100),),
        coverage_ratio=1.0,
        issues=(),
    )


class FakeEngineFactory(EngineFactory):
    def __init__(
        self,
        recognizer: SpeechRecognizer,
        forced_aligner: ForcedAligner,
    ) -> None:
        self._recognizer = recognizer
        self._forced_aligner = forced_aligner

    @override
    def recognizer(self, engine: str) -> SpeechRecognizer:
        if engine != "whisper":
            raise WorkerProtocolError("unexpected recognizer")
        return self._recognizer

    @override
    def forced_aligner(self, engine: str) -> ForcedAligner:
        if engine != "qwen-forced":
            raise WorkerProtocolError("unexpected forced aligner")
        return self._forced_aligner


def write_audio_span(path: Path) -> AudioSpan:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\0\0" * 1_600)
    return AudioSpan(sha256_file(path), 0, 1_600, 16_000)
