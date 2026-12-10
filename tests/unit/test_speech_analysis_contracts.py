from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from tests.support.documents import change_json_field
from tests.support.speech_analysis import (
    SHA_A,
    SHA_B,
    SHA_C,
    make_execution,
    make_forced_alignment,
    make_recognition,
)

from yakbox.errors import ValidationError, WorkerProtocolError
from yakbox.schemas import load_schema
from yakbox.speech.analysis_cache import RecognitionCacheIdentity
from yakbox.speech.analysis_calibration import (
    CalibrationObservation,
    fit_calibration_table,
)
from yakbox.speech.analysis_models import (
    AudioSpan,
    ClipClass,
    ConsensusOutcome,
    ParakeetEvidence,
    QwenEvidence,
    RecognitionResult,
    SpeechVerification,
    VerificationScope,
    WhisperEvidence,
)
from yakbox.speech.analysis_policy import (
    CalibrationTable,
    CalibrationThreshold,
    EnginePolicy,
    SpeechAnalysisPolicy,
)
from yakbox.speech.analysis_protocol import (
    RecognitionBatchItem,
    RecognitionManyWorkerRequest,
    RecognitionWorkerRequest,
    WorkerBatchFinished,
    WorkerItemSuccess,
    WorkerStatus,
    WorkerSuccess,
    encode_worker_handshake,
    encode_worker_request,
    encode_worker_response,
    parse_worker_handshake,
    parse_worker_request,
    parse_worker_response,
)
from yakbox.speech.analysis_scheduler import (
    OperationMetrics,
    build_worker_handshake,
)
from yakbox.speech.analysis_serialization import (
    consensus_from_report,
    consensus_report,
    forced_alignment_from_report,
    forced_alignment_report,
    recognition_from_report,
    recognition_report,
    verification_from_report,
    verification_report,
)
from yakbox.speech.consensus import evaluate_consensus
from yakbox.speech.normalization import (
    MAXIMUM_EQUIVALENCE_RULES,
    DirectionalEquivalence,
    EquivalenceSet,
    align_token_sequences,
    normalize_english,
)
from yakbox.speech.shadow import (
    ShadowClassification,
    ShadowGroundTruth,
    compare_shadow_decision,
)


def _policy() -> SpeechAnalysisPolicy:
    return SpeechAnalysisPolicy(
        version=1,
        preset="strict",
        language="en",
        baseline_recognizers=("whisper", "parakeet"),
        escalation_recognizer="qwen",
        forced_aligner="qwen-forced",
        always_escalate_clip_classes=(ClipClass.ONE_WORD,),
        always_escalate_repairs=True,
        reject_unresolved_disagreement=True,
        reject_unexpected_speech=True,
        missing_required_engine="error",
        valid_dissent="retry_then_reject",
        engines=tuple(
            EnginePolicy(
                engine,
                "test",
                f"example/{engine}",
                "1" * 40,
                10,
                "greedy",
            )
            for engine in ("whisper", "parakeet", "qwen", "qwen-forced")
        ),
    )


def _calibration() -> CalibrationTable:
    return CalibrationTable(
        version=1,
        language="en",
        corpus_fingerprint=SHA_A,
        approved=True,
        reviewer_disposition_fingerprint=SHA_B,
        execution_class_fingerprints=(make_execution().fingerprint,),
        thresholds=tuple(
            CalibrationThreshold(engine, clip_class, SHA_C)
            for engine in ("whisper", "parakeet", "qwen")
            for clip_class in (ClipClass.ONE_WORD, ClipClass.SENTENCE)
        ),
    )


def _calibrated_recognition(
    engine: str,
    tokens: tuple[str, ...],
    *,
    issues: tuple[str, ...] = (),
) -> RecognitionResult:
    return make_recognition(
        engine,
        tokens,
        calibration_fingerprint=SHA_C,
        issues=issues,
    )


def test_recognition_protocol_has_no_expected_text_authority() -> None:
    span = AudioSpan(SHA_A, 0, 1_600, 16_000)
    request = RecognitionWorkerRequest(
        "recognize-1",
        "whisper",
        SHA_B,
        "windows/one.wav",
        SHA_A,
        "en",
        span,
    )
    encoded = encode_worker_request(request)

    assert b"expected_text" not in encoded
    assert parse_worker_request(encoded) == request
    assert "expected_text" not in {
        field.name for field in fields(RecognitionWorkerRequest)
    }
    assert "expected_text" not in {
        field.name for field in fields(RecognitionCacheIdentity)
    }

    value = json.loads(encoded)
    value["expected_text"] = "the answer"
    with pytest.raises(WorkerProtocolError, match="Unexpected"):
        parse_worker_request(json.dumps(value).encode())

    without_span = json.loads(encoded)
    without_span["span"] = None
    with pytest.raises(WorkerProtocolError, match="requires a sample span"):
        parse_worker_request(json.dumps(without_span).encode())

    without_engine_fingerprint = json.loads(encoded)
    del without_engine_fingerprint["engine_fingerprint"]
    with pytest.raises(WorkerProtocolError, match=r"Missing.*engine_fingerprint"):
        parse_worker_request(json.dumps(without_engine_fingerprint).encode())

    mismatched_span = json.loads(encoded)
    mismatched_span["span"]["audio_digest"] = SHA_C
    with pytest.raises(WorkerProtocolError, match="span and audio digest"):
        parse_worker_request(json.dumps(mismatched_span).encode())


def test_batch_protocol_is_deadlined_item_framed_and_round_trips() -> None:
    span = AudioSpan(SHA_A, 0, 1_600, 16_000)
    request = RecognitionManyWorkerRequest(
        request_id="operation-1",
        batch_id="batch-1",
        engine="whisper",
        engine_fingerprint=SHA_B,
        timeout_milliseconds=12_500,
        items=(
            RecognitionBatchItem(
                index=0,
                request_fingerprint=SHA_C,
                relative_audio_path="windows/one.wav",
                audio_digest=SHA_A,
                language="en",
                span=span,
            ),
        ),
    )

    encoded = encode_worker_request(request)

    assert parse_worker_request(encoded) == request
    assert b'"operation":"recognize_many"' in encoded
    assert b'"timeout_milliseconds":12500' in encoded
    assert b"expected_text" not in encoded

    metrics = OperationMetrics(1_600, 1_600, 10, 20, 30, False, 1)
    response = WorkerItemSuccess(
        request_id="operation-1",
        batch_id="batch-1",
        index=0,
        request_fingerprint=SHA_C,
        result=make_recognition("whisper", ("wren", "asked"), span=span),
        metrics=metrics,
    )
    assert parse_worker_response(encode_worker_response(response)) == response
    assert parse_worker_response(
        encode_worker_response(WorkerBatchFinished("operation-1", "batch-1", 1))
    ) == WorkerBatchFinished("operation-1", "batch-1", 1)


def test_worker_handshake_round_trip_binds_every_planned_identity() -> None:
    handshake = build_worker_handshake(
        family="whisper",
        engines=("whisper",),
        worker_artifact_fingerprint=SHA_A,
        environment_lock_fingerprint=SHA_B,
        adapter_fingerprint=SHA_C,
    )

    assert parse_worker_handshake(encode_worker_handshake(handshake)) == handshake
    raw = json.loads(encode_worker_handshake(handshake))
    raw["environment_lock_fingerprint"] = SHA_A
    assert parse_worker_handshake(json.dumps(raw).encode()) != handshake


def test_worker_responses_round_trip_typed_evidence() -> None:
    recognition = make_recognition("whisper", ("wren", "asked"))
    alignment = make_forced_alignment()

    status = WorkerStatus(
        pid=1,
        family="whisper",
        python_version="3.14.4",
        environment_fingerprint=SHA_A,
        ready=True,
        loaded_engines=(),
        active_request_id=None,
        completed_requests=2,
        failed_requests=0,
        model_loads=(),
        peak_resident_memory_bytes=128,
        metal_active_memory_bytes=None,
        metal_peak_memory_bytes=None,
    )
    for result in (recognition, alignment, status):
        response = WorkerSuccess("request-1", result)
        assert parse_worker_response(encode_worker_response(response)) == response


def test_fake_reports_validate_generic_schemas() -> None:
    recognition = make_recognition("whisper", ("wren", "asked"))
    alignment = make_forced_alignment()
    verification = SpeechVerification(
        policy_fingerprint=SHA_A,
        consensus_fingerprint=SHA_B,
        forced_alignment_fingerprint=alignment.fingerprint,
        signal_evidence_fingerprint=None,
        artifact_digest=SHA_C,
        scope=VerificationScope.CANDIDATE,
        accepted=True,
        reason_codes=(),
    )
    consensus = evaluate_consensus(
        expected_tokens=("wren", "asked"),
        recognitions=(
            _calibrated_recognition("whisper", ("wren", "asked")),
            _calibrated_recognition("parakeet", ("wren", "asked")),
        ),
        clip_class=ClipClass.SENTENCE,
        policy=_policy(),
        calibration=_calibration(),
        equivalences=EquivalenceSet(1, ()),
    ).result
    assert consensus is not None

    reports = (
        ("speech-recognition", recognition_report(recognition)),
        ("speech-forced-alignment", forced_alignment_report(alignment)),
        ("speech-consensus", consensus_report(consensus)),
        ("speech-verification", verification_report(verification)),
    )
    for schema_name, report in reports:
        Draft202012Validator(load_schema(schema_name)).validate(report)


def test_consensus_is_order_independent_and_strict_about_valid_dissent() -> None:
    expected = ("wren", "asked")
    whisper = _calibrated_recognition("whisper", expected)
    parakeet = _calibrated_recognition("parakeet", expected)
    policy = _policy()
    calibration = _calibration()
    equivalences = EquivalenceSet(1, ())

    first = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(whisper, parakeet),
        clip_class=ClipClass.SENTENCE,
        policy=policy,
        calibration=calibration,
        equivalences=equivalences,
    )
    second = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(parakeet, whisper),
        clip_class=ClipClass.SENTENCE,
        policy=policy,
        calibration=calibration,
        equivalences=equivalences,
    )

    assert first.result == second.result
    assert first.result is not None
    assert first.result.outcome is ConsensusOutcome.ACCEPTED
    assert all(vote.recognized_token_hash for vote in first.result.votes)

    dissent = _calibrated_recognition("parakeet", ("wren", "acts"))
    escalation = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(whisper, dissent),
        clip_class=ClipClass.SENTENCE,
        policy=policy,
        calibration=calibration,
        equivalences=equivalences,
    )
    assert escalation.result is None
    assert escalation.escalation is not None
    assert escalation.escalation.reason_codes == ("baseline_disagreement",)

    rejected = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(
            whisper,
            dissent,
            _calibrated_recognition("qwen", expected),
        ),
        clip_class=ClipClass.SENTENCE,
        policy=policy,
        calibration=calibration,
        equivalences=equivalences,
    )
    assert rejected.result is not None
    assert rejected.result.outcome is ConsensusOutcome.REJECTED
    assert rejected.result.reason_codes == ("persistent_valid_dissent",)

    invalid = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(
            whisper,
            _calibrated_recognition(
                "parakeet", expected, issues=("invalid_engine_result",)
            ),
            _calibrated_recognition(
                "qwen", expected, issues=("invalid_engine_result",)
            ),
        ),
        clip_class=ClipClass.SENTENCE,
        policy=policy,
        calibration=calibration,
        equivalences=equivalences,
    )
    assert invalid.result is not None
    assert invalid.result.reason_codes == ("missing_required_engine",)
    assert invalid.result.rejected_spans[0].reason_codes == ("engine_decode_invalid",)


@given(
    st.lists(
        st.sampled_from(("alpha", "bravo", "charlie", "delta")),
        min_size=1,
        max_size=8,
    )
)
def test_sequence_consensus_is_order_independent_for_normalized_tokens(
    values: list[str],
) -> None:
    expected = tuple(values)
    whisper = _calibrated_recognition("whisper", expected)
    parakeet = _calibrated_recognition("parakeet", expected)

    forward = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(whisper, parakeet),
        clip_class=ClipClass.SENTENCE,
        policy=_policy(),
        calibration=_calibration(),
        equivalences=EquivalenceSet(1, ()),
    )
    reverse = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(parakeet, whisper),
        clip_class=ClipClass.SENTENCE,
        policy=_policy(),
        calibration=_calibration(),
        equivalences=EquivalenceSet(1, ()),
    )

    assert forward == reverse
    assert forward.result is not None
    assert forward.result.outcome is ConsensusOutcome.ACCEPTED


@given(
    st.lists(
        st.sampled_from(("Alpha", "BRAVO", "café", "twenty-one")),
        min_size=0,
        max_size=20,
    )
)
def test_english_normalization_is_lexically_idempotent(values: list[str]) -> None:
    source = " — ".join(values)
    first = normalize_english(source)
    second = normalize_english(" ".join(item.text for item in first.tokens))

    assert tuple(item.text for item in second.tokens) == tuple(
        item.text for item in first.tokens
    )


@given(
    st.lists(st.sampled_from(("a", "b", "c")), max_size=10),
    st.lists(st.sampled_from(("a", "b", "c")), max_size=10),
)
def test_sequence_alignment_ties_are_deterministic_and_bounded(
    expected_values: list[str],
    recognized_values: list[str],
) -> None:
    expected = tuple(expected_values)
    recognized = tuple(recognized_values)
    equivalences = EquivalenceSet(1, ())

    first = align_token_sequences(expected, recognized, equivalences)
    second = align_token_sequences(expected, recognized, equivalences)

    assert first == second
    assert all(
        0 <= item.expected_start <= item.expected_end <= len(expected)
        and 0 <= item.recognized_start <= item.recognized_end <= len(recognized)
        for item in first
    )


def test_equivalence_rules_reject_cycles_oversized_forms_and_adversarial_counts() -> (
    None
):
    with pytest.raises(ValidationError, match="directional chains"):
        EquivalenceSet(
            1,
            (
                DirectionalEquivalence(("a",), ("b",), "spelling"),
                DirectionalEquivalence(("b",), ("a",), "spelling"),
            ),
        )
    with pytest.raises(ValidationError, match="token limit"):
        DirectionalEquivalence(tuple("abcdefghi"), ("alias",), "spelling")
    with pytest.raises(ValidationError, match="rule limit"):
        EquivalenceSet(
            1,
            tuple(
                DirectionalEquivalence(
                    (f"expected-{index}",),
                    (f"recognized-{index}",),
                    "spelling",
                )
                for index in range(MAXIMUM_EQUIVALENCE_RULES + 1)
            ),
        )


def test_multi_token_equivalence_applies_once_and_ambiguous_occurrences_do_not() -> (
    None
):
    equivalences = EquivalenceSet(
        1,
        (
            DirectionalEquivalence(
                ("twenty", "one"),
                ("twenty-one",),
                "number_form",
            ),
        ),
    )

    unique = align_token_sequences(
        ("chapter", "twenty", "one"),
        ("chapter", "twenty-one"),
        equivalences,
    )
    ambiguous = align_token_sequences(
        ("twenty", "one", "then", "twenty", "one"),
        ("twenty-one", "then", "twenty-one"),
        equivalences,
    )

    assert any(item.operation == "equivalent" for item in unique)
    assert all(item.operation != "equivalent" for item in ambiguous)


def test_calibration_is_fitted_independently_per_engine_and_clip_class() -> None:
    clip_class = ClipClass.SHORT_PHRASE
    good_whisper = make_recognition("whisper", ("wren", "asked"))
    bad_whisper = replace(
        good_whisper,
        evidence=WhisperEvidence(-2.0, 1.0, 0.01, 0.0),
    )
    good_parakeet = make_recognition("parakeet", ("wren", "asked"))
    bad_parakeet = replace(
        good_parakeet,
        evidence=ParakeetEvidence(0.25, "greedy", 1_920_000, 240_000),
    )
    good_qwen = make_recognition("qwen", ("wren", "asked"))
    bad_qwen = replace(good_qwen, evidence=QwenEvidence("length", 0, 100))
    observations = tuple(
        CalibrationObservation(identifier, clip_class, result, usable)
        for identifier, result, usable in (
            ("whisper-good", good_whisper, True),
            ("whisper-bad", bad_whisper, False),
            ("parakeet-good", good_parakeet, True),
            ("parakeet-bad", bad_parakeet, False),
            ("qwen-good", good_qwen, True),
            ("qwen-bad", bad_qwen, False),
        )
    )

    table = fit_calibration_table(
        observations,
        corpus_fingerprint=SHA_A,
        required_keys=tuple(
            (engine, clip_class) for engine in ("whisper", "parakeet", "qwen")
        ),
    )

    assert table.approved is False
    assert (
        table.threshold("whisper", clip_class).minimum_average_log_probability == -0.1
    )
    assert table.threshold("parakeet", clip_class).minimum_sentence_score == 0.99
    assert table.threshold("qwen", clip_class).allowed_finish_reasons == ("stop",)
    assert all(
        threshold.score_calibration_fingerprint == SHA_C
        for threshold in table.thresholds
    )
    decision = evaluate_consensus(
        expected_tokens=("wren", "asked"),
        recognitions=(good_whisper, good_parakeet),
        clip_class=clip_class,
        policy=_policy(),
        calibration=table,
        equivalences=EquivalenceSet(1, ()),
    )
    assert decision.result is not None
    assert decision.result.outcome is ConsensusOutcome.ACCEPTED


def test_calibration_fails_when_decode_evidence_is_not_separable() -> None:
    result = make_recognition("qwen", ("wren", "asked"))
    observations = (
        CalibrationObservation("usable", ClipClass.SENTENCE, result, True),
        CalibrationObservation("unusable", ClipClass.SENTENCE, result, False),
    )

    with pytest.raises(ValidationError, match="cannot separate"):
        fit_calibration_table(
            observations,
            corpus_fingerprint=SHA_A,
            required_keys=(("qwen", ClipClass.SENTENCE),),
        )


def test_calibration_rejects_mixed_score_provenance() -> None:
    usable = make_recognition("qwen", ("wren", "asked"))
    unusable = replace(
        usable,
        score_calibration_fingerprint=SHA_B,
        tokens=tuple(
            replace(token, calibration_fingerprint=SHA_B) for token in usable.tokens
        ),
        evidence=QwenEvidence("length", 0, 100),
    )

    with pytest.raises(ValidationError, match="score calibration identities"):
        fit_calibration_table(
            (
                CalibrationObservation("usable", ClipClass.SENTENCE, usable, True),
                CalibrationObservation("unusable", ClipClass.SENTENCE, unusable, False),
            ),
            corpus_fingerprint=SHA_A,
            required_keys=(("qwen", ClipClass.SENTENCE),),
        )


def test_consensus_records_bounded_directional_equivalences() -> None:
    expected = ("room", "609")
    equivalences = EquivalenceSet(
        1,
        (
            DirectionalEquivalence(
                expected=("609",),
                recognized=("six", "oh", "nine"),
                reason_code="spoken_room_number",
            ),
        ),
    )
    result = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(
            _calibrated_recognition("whisper", ("room", "six", "oh", "nine")),
            _calibrated_recognition("parakeet", expected),
        ),
        clip_class=ClipClass.SENTENCE,
        policy=_policy(),
        calibration=_calibration(),
        equivalences=equivalences,
    ).result

    assert result is not None
    assert result.outcome is ConsensusOutcome.ACCEPTED
    assert result.equivalence_set_fingerprint == equivalences.fingerprint
    assert len(result.applied_equivalences) == 1
    assert consensus_from_report(consensus_report(result)) == result
    application = result.applied_equivalences[0]
    assert application.engine == "whisper"
    assert (application.expected_start, application.expected_end) == (1, 2)
    assert (application.recognized_start, application.recognized_end) == (1, 4)
    assert application.reason_code == "spoken_room_number"
    Draft202012Validator(load_schema("speech-consensus")).validate(
        consensus_report(result)
    )


def test_invalid_decode_can_be_outvoted_but_forced_alignment_cannot_vote() -> None:
    expected = ("wren", "asked")
    result = evaluate_consensus(
        expected_tokens=expected,
        recognitions=(
            _calibrated_recognition("whisper", expected),
            _calibrated_recognition(
                "parakeet", expected, issues=("engine_decode_invalid",)
            ),
            _calibrated_recognition("qwen", expected),
        ),
        clip_class=ClipClass.SENTENCE,
        policy=_policy(),
        calibration=_calibration(),
        equivalences=EquivalenceSet(1, ()),
    ).result
    assert result is not None
    assert result.outcome is ConsensusOutcome.ACCEPTED

    forced_vote = cast(tuple[RecognitionResult, ...], (make_forced_alignment(),))
    with pytest.raises(TypeError, match="RecognitionResult"):
        evaluate_consensus(
            expected_tokens=expected,
            recognitions=forced_vote,
            clip_class=ClipClass.SENTENCE,
            policy=_policy(),
            calibration=_calibration(),
            equivalences=EquivalenceSet(1, ()),
        )


def test_shadow_classifies_known_defects_without_changing_baseline() -> None:
    consensus = evaluate_consensus(
        expected_tokens=("no",),
        recognitions=(
            _calibrated_recognition("whisper", ("no",)),
            _calibrated_recognition("parakeet", ("now",)),
            _calibrated_recognition("qwen", ("no",)),
        ),
        clip_class=ClipClass.ONE_WORD,
        policy=_policy(),
        calibration=_calibration(),
        equivalences=EquivalenceSet(1, ()),
    ).result
    assert consensus is not None
    assert consensus.outcome is ConsensusOutcome.REJECTED

    caught = compare_shadow_decision(
        audio_digest=SHA_A,
        baseline_accepted=True,
        baseline_reason_codes=(),
        consensus=consensus,
        ground_truth=ShadowGroundTruth.KNOWN_DEFECTIVE,
    )
    unknown = compare_shadow_decision(
        audio_digest=SHA_A,
        baseline_accepted=True,
        baseline_reason_codes=(),
        consensus=consensus,
    )

    assert caught.classification is ShadowClassification.ADDITIONAL_DEFECT
    assert unknown.classification is ShadowClassification.FALSE_REJECTION_CANDIDATE
    Draft202012Validator(load_schema("speech-analysis-shadow")).validate(
        caught.to_dict()
    )


@pytest.mark.parametrize(
    ("report_kind", "field", "value", "message"),
    [
        ("recognition", "evidence.kind", "other", "evidence kind"),
        ("recognition", "tokens", {}, "array"),
        ("recognition", "tokens.0.score_kind", "other", "score kind"),
        ("recognition", "engine", 5, "text"),
        ("recognition", "span.start_frame", False, "integer"),
        ("recognition", "detected_language", False, "text or null"),
        ("recognition", "issues", [None], "entries must be text"),
        ("recognition", "fingerprint", SHA_B, "fingerprint"),
        ("alignment", "purpose", "unregistered", "purpose"),
        ("alignment", "coverage_ratio", "0.5", "numeric"),
        ("alignment", "fingerprint", SHA_B, "fingerprint"),
        ("verification", "scope", "invalid", "scope"),
        ("verification", "accepted", 1, "boolean"),
        ("verification", "fingerprint", SHA_B, "fingerprint"),
    ],
)
def test_evidence_report_readers_reject_corrupted_fields(
    report_kind: str, field: str, value: object, message: str, tmp_path: Path
) -> None:
    report, reader = {
        "recognition": (
            recognition_report(make_recognition("whisper", ("hello",))),
            recognition_from_report,
        ),
        "alignment": (
            forced_alignment_report(make_forced_alignment()),
            forced_alignment_from_report,
        ),
        "verification": (
            verification_report(
                SpeechVerification(
                    SHA_A,
                    SHA_B,
                    None,
                    None,
                    SHA_C,
                    VerificationScope.CANDIDATE,
                    True,
                    (),
                )
            ),
            verification_from_report,
        ),
    }[report_kind]
    path = tmp_path / "result.json"
    path.write_text(json.dumps(report))
    change_json_field(path, field, value)
    with pytest.raises(WorkerProtocolError, match=message):
        reader(json.loads(path.read_bytes()))


def test_calibration_requires_unique_cases_and_both_outcomes_for_each_key() -> None:
    observation = CalibrationObservation(
        "original", ClipClass.SENTENCE, make_recognition("whisper", ("hello",)), True
    )
    key = ("whisper", ClipClass.SENTENCE)
    with pytest.raises(ValidationError, match="case ID"):
        replace(observation, case_id="")
    for observations, keys, message in (
        ((), (key,), "observations and keys"),
        ((observation,), (key, key), "keys must be unique"),
        ((observation, observation), (key,), "case IDs must be unique"),
        ((observation,), (("parakeet", ClipClass.SENTENCE),), "do not match"),
        ((observation,), (key,), "usable and unusable"),
    ):
        with pytest.raises(ValidationError, match=message):
            fit_calibration_table(
                observations, corpus_fingerprint=SHA_A, required_keys=keys
            )
