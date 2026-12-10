"""Controlled speech services and evidence for short-utterance tests."""

from __future__ import annotations

import json
import struct
import wave
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, override

from yakbox._files import sha256_file
from yakbox.audio.crop import (
    SpeechIslandEvidence,
    SpeechRegion,
    wav_duration_seconds,
)
from yakbox.errors import ArtifactError
from yakbox.speech.alignment import (
    AlignmentResult,
    AlignmentToken,
    lexical_tokens,
)
from yakbox.speech.models import AudioFormat, SpeechArtifact, SpeechSynthesisRequest
from yakbox.speech.services import FakeSpeechService
from yakbox.speech.short_synthesis import CandidateEvaluation
from yakbox.speech.short_utterances import (
    CarrierPosition,
    CarrierRecipe,
)


def make_candidate(
    tmp_path: Path,
    *,
    index: int,
    position: CarrierPosition,
    confidence: float,
    leading_ms: float,
    natural: bool = False,
    regions: tuple[SpeechRegion, ...] | None = None,
) -> CandidateEvaluation:
    audio = tmp_path / f"candidate-{index}.wav"
    resolved_regions = regions or (SpeechRegion(leading_ms / 1_000, 0.95),)
    primary = SpeechRegion(
        resolved_regions[0].start_seconds,
        resolved_regions[-1].end_seconds,
    )
    evidence = SpeechIslandEvidence(
        duration_seconds=1.0,
        regions=resolved_regions,
        islands=(primary,),
        primary_island=primary,
        detached_prefix=(),
        detached_suffix=(),
        leading_silence_ms=primary.start_seconds * 1_000,
        trailing_silence_ms=(1.0 - primary.end_seconds) * 1_000,
    )
    return CandidateEvaluation(
        recipe=CarrierRecipe(index, "No.", "No.", "test", position, natural, index),
        accepted=True,
        reason_codes=(),
        full_audio=audio,
        extracted_audio=audio,
        confidence=confidence,
        crop=None,
        acoustic=evidence,
    )


class LongFakeSpeechService(FakeSpeechService):
    voice_levels: ClassVar[dict[str, int]] = {}

    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        if destination.exists() and not overwrite:
            raise ArtifactError(f"Output already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        rate = 16_000
        with wave.open(str(destination), "wb") as writer:
            writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            writer.writeframes(
                struct.pack("<h", self.voice_levels.get(request.voice, 1_000))
                * rate
                * 5
            )
        return SpeechArtifact(
            path=destination,
            backend="fake",
            voice=request.voice,
            output_format=AudioFormat.WAV,
            bytes_written=destination.stat().st_size,
            sha256=sha256_file(destination),
            duration_seconds=5.0,
            sample_rate=rate,
        )


class ExpectedTextAligner:
    def __init__(self, *, prefix: str | None = None) -> None:
        self.prefix = prefix
        self.calls = 0

    @property
    def fingerprint(self) -> str:
        return "a" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> AlignmentResult:
        del language
        self.calls += 1
        words = lexical_tokens(expected_text)
        if self.prefix is not None:
            words = (self.prefix, *words)
        duration = wav_duration_seconds(audio)
        step = duration * 0.8 / max(1, len(words))
        tokens = tuple(
            AlignmentToken(
                word,
                duration * 0.1 + index * step,
                duration * 0.1 + index * step + step * 0.45,
                0.99,
            )
            for index, word in enumerate(words)
        )
        return AlignmentResult(tokens, (), "fake", "fake", self.fingerprint)


def write_review_report(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    audio = root / "selected.wav"
    audio.write_bytes(b"reviewed-audio")
    report = root / "report.json"
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "short_utterance_qa",
                "selected_candidate": 1,
                "candidates": [
                    {
                        "candidate_index": 1,
                        "extracted_audio": audio.name,
                        "extracted_audio_sha256": sha256_file(audio),
                    }
                ],
            }
        )
    )
    return report


class WindowAligner(ExpectedTextAligner):
    async def align_window(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
        start_seconds: float,
        end_seconds: float,
    ) -> AlignmentResult:
        result = await self.align(audio, expected_text, language=language)
        return replace(
            result, clip_start_seconds=start_seconds, clip_end_seconds=end_seconds
        )
