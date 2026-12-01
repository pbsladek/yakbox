"""Whisper alignment evidence for offline tests."""

from __future__ import annotations

from yakbox.audio.crop import SpeechRegion
from yakbox.speech.alignment import (
    AlignmentResult,
    AlignmentSegment,
    AlignmentToken,
)


def make_whisper_alignment(
    *words: str,
    confidence: float = 0.9,
    fingerprint: str = "f" * 64,
) -> AlignmentResult:
    tokens = tuple(
        AlignmentToken(word, 0.2 + index * 0.3, 0.45 + index * 0.3, confidence)
        for index, word in enumerate(words)
    )
    return AlignmentResult(
        tokens=tokens,
        speech_regions=(SpeechRegion(0.2, max(0.45, len(words) * 0.3 + 0.2)),),
        backend="fake-whisper",
        model="fake",
        fingerprint=fingerprint,
        segments=(
            AlignmentSegment(
                0.2,
                max(0.5, len(words) * 0.3 + 0.2),
                -0.2,
                1.0,
                0.01,
                0.0,
            ),
        ),
        transcript=" ".join(words),
    )
