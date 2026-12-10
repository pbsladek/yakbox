"""Decode Whisper alignment evidence shared by the runtime and on-disk cache."""

from yakbox import _json_fields as fields
from yakbox.audio.crop import SpeechRegion
from yakbox.speech.alignment import (
    AlignmentResult,
    AlignmentSegment,
    AlignmentToken,
    DecodePassEvidence,
)


def read_alignment(raw: dict[str, object]) -> AlignmentResult:
    language = raw.get("language")
    return AlignmentResult(
        tokens=tuple(
            _token(fields.mapping(item)) for item in fields.array(raw["tokens"])
        ),
        speech_regions=tuple(
            _region(fields.mapping(item))
            for item in fields.array(raw["speech_regions"])
        ),
        backend=fields.text(raw["backend"]),
        model=fields.text(raw["model"]),
        fingerprint=fields.text(raw["fingerprint"]),
        segments=tuple(
            _segment(fields.mapping(item)) for item in fields.array(raw["segments"])
        ),
        issues=fields.strings(raw["issues"]),
        language=None if language is None else fields.text(language),
        timing_source=fields.text(raw["timing_source"]),
        transcript=fields.text(raw.get("transcript", "")),
        decode_passes=tuple(
            _decode_pass(fields.mapping(item))
            for item in fields.array(raw["decode_passes"])
        ),
        consensus_score=fields.optional_number(raw.get("consensus_score")),
        maximum_timing_delta_ms=fields.optional_number(
            raw.get("maximum_timing_delta_ms")
        ),
        consensus_reason_codes=fields.strings(raw["consensus_reason_codes"]),
        prompt_sensitivity=fields.text(raw["prompt_sensitivity"]),
        clip_start_seconds=fields.optional_number(raw.get("clip_start_seconds")),
        clip_end_seconds=fields.optional_number(raw.get("clip_end_seconds")),
    )


def _token(raw: dict[str, object]) -> AlignmentToken:
    return AlignmentToken(
        fields.text(raw["text"]),
        fields.number(raw["start_seconds"]),
        fields.number(raw["end_seconds"]),
        fields.optional_number(raw.get("confidence")),
    )


def _region(raw: dict[str, object]) -> SpeechRegion:
    return SpeechRegion(
        fields.number(raw["start_seconds"]), fields.number(raw["end_seconds"])
    )


def _segment(raw: dict[str, object]) -> AlignmentSegment:
    return AlignmentSegment(
        start_seconds=fields.number(raw["start_seconds"]),
        end_seconds=fields.number(raw["end_seconds"]),
        average_log_probability=fields.optional_number(
            raw.get("average_log_probability")
        ),
        compression_ratio=fields.optional_number(raw.get("compression_ratio")),
        no_speech_probability=fields.optional_number(raw.get("no_speech_probability")),
        temperature=fields.optional_number(raw.get("temperature")),
    )


def _decode_pass(raw: dict[str, object]) -> DecodePassEvidence:
    return DecodePassEvidence(
        name=fields.text(raw["name"]),
        transcript=fields.text(raw["transcript"]),
        tokens=fields.strings(raw["tokens"]),
        issues=fields.strings(raw["issues"]),
        minimum_confidence=fields.optional_number(raw.get("minimum_confidence")),
        matches_expected=fields.optional_bool(raw.get("matches_expected")),
    )
