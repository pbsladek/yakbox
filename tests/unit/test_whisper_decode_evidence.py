from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from yakbox import local_alignment as alignment
from yakbox.errors import BackendUnavailableError


@pytest.mark.parametrize(
    ("raw", "issues"),
    [
        ({}, ("segments_missing",)),
        ({"segments": []}, ("segments_empty",)),
        ({"segments": [None]}, ("segment_0_malformed",)),
        ({"segments": [{}]}, ("segment_0_timing_missing", "segment_0_words_missing")),
        (
            {"segments": [{"start": -1, "end": 2, "words": []}]},
            (
                "segment_0_timing_invalid",
                "segment_0_avg_logprob_missing",
                "segment_0_compression_ratio_missing",
                "segment_0_no_speech_prob_missing",
                "segment_0_temperature_missing",
                "segment_0_words_empty",
            ),
        ),
    ],
)
def test_unusable_segments_preserve_specific_evidence(
    raw: dict[str, object], issues: tuple[str, ...]
) -> None:
    parsed = alignment._parse_transcription(raw, audio_duration_seconds=1)
    assert parsed.issues == issues
    assert parsed.tokens == ()


@pytest.mark.parametrize(
    ("word", "issue", "retained"),
    [
        (None, "malformed", False),
        ({"word": None}, "text_missing", False),
        ({"word": "Hello", "start": float("nan"), "end": 1}, "timing_missing", False),
        ({"word": "two words", "start": 0, "end": 1}, "lexical_invalid", False),
        (
            {"word": "Hello", "start": 0, "end": 2, "probability": 1},
            "timing_invalid",
            True,
        ),
        (
            {"word": "Hello", "start": 0, "end": 1, "probability": True},
            "probability_missing",
            True,
        ),
        (
            {"word": "Hello", "start": 0, "end": 1, "probability": 1.1},
            "probability_invalid",
            True,
        ),
    ],
)
def test_word_evidence_distinguishes_missing_tokens_from_suspect_tokens(
    word: object, issue: str, retained: bool
) -> None:
    parsed = alignment._parse_transcription(
        {"segments": [{"words": [word]}]}, audio_duration_seconds=1
    )
    assert f"segment_0_word_0_{issue}" in parsed.issues
    assert tuple(token.text for token in parsed.tokens) == (
        ("hello",) if retained else ()
    )


@pytest.mark.parametrize(
    ("authority", "prompted", "expected", "label"),
    [
        ("a", "a", "a", "stable_match"),
        ("a", "b", "b", "prompt_rescued"),
        ("a", "b", "a", "prompt_destabilized"),
        ("a", "a", "b", "stable_mismatch"),
        ("a", "b", "c", "prompt_changed"),
    ],
)
def test_prompt_comparison_distinguishes_correction_and_regression(
    authority: str, prompted: str, expected: str, label: str
) -> None:
    assert (
        alignment._prompt_sensitivity((authority,), (prompted,), (expected,)) == label
    )


def test_consensus_reports_timing_disagreement_and_missing_evidence() -> None:
    def decode(start: float) -> alignment._ParsedTranscription:
        return alignment._parse_transcription(
            {
                "segments": [
                    {
                        "words": [
                            {"word": "one", "start": start, "end": 1, "probability": 1}
                        ]
                    }
                ]
            },
            audio_duration_seconds=1,
        )

    score, delta, reasons = alignment._compare_decodes(
        decode(0), decode(0.25), maximum_timing_delta_ms=180
    )
    assert (score, delta) == (1, 250)
    assert reasons == ("decode_consensus_evidence_invalid", "decode_timing_instability")
    empty = alignment._parse_transcription({}, audio_duration_seconds=1)
    assert alignment._compare_decodes(empty, empty, maximum_timing_delta_ms=180) == (
        1,
        0,
        ("decode_consensus_evidence_invalid",),
    )


def test_authority_cache_evicts_cold_audio_and_skips_unserializable_or_large_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = alignment.MlxWhisperAligner(model="test")
    monkeypatch.setattr(alignment, "_AUTHORITY_CACHE_ENTRIES", 2)
    monkeypatch.setattr(alignment, "_AUTHORITY_CACHE_MAXIMUM_BYTES", 25)
    module = Mock()
    module.transcribe.side_effect = [
        {"text": v}
        for v in ("a", "b", "c", "b2", "long" * 20, "small", object(), "plain")
    ]

    def decode(content: str) -> object:
        p = tmp_path / "audio"
        p.write_text(content)
        return instance._authority_transcription(module, p, p, {})["text"]

    assert [decode(v) for v in ("a", "b", "a", "c", "b")] == ["a", "b", "a", "c", "b2"]
    assert (decode("big"), decode("big")) == ("long" * 20, "small")
    assert type(decode("opaque")) is object
    assert decode("opaque") == "plain"


def test_lazy_aligner_reports_unsupported_backend_and_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(BackendUnavailableError, match="Unsupported local alignment"):
        alignment.open_local_aligner("other", model="test", revision=None)
    instance = alignment.open_local_aligner("MLX-Whisper", model="test", revision=None)
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    with pytest.raises(BackendUnavailableError, match="alignment extra"):
        instance._load_module()
