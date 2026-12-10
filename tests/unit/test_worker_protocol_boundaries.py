from __future__ import annotations

import json
from dataclasses import replace

import pytest
from tests.support.speech_analysis import make_forced_alignment

from yakbox.errors import ValidationError, WorkerProtocolError
from yakbox.speech.analysis_models import AlignmentPurpose, AudioSpan, VerifiedTextSpan
from yakbox.speech.analysis_protocol import (
    ForcedAlignmentBatchItem,
    ForcedAlignmentManyWorkerRequest,
    ForcedAlignmentWorkerRequest,
    UnloadWorkerRequest,
    WorkerErrorCode,
    WorkerFailure,
    WorkerItemFailure,
    WorkerItemSuccess,
    WorkerModelLoad,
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
    OperationTerminalStatus,
    build_worker_handshake,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _request(
    purpose: AlignmentPurpose = AlignmentPurpose.VERIFIED_TARGET,
) -> ForcedAlignmentWorkerRequest:
    return ForcedAlignmentWorkerRequest(
        "request-1",
        "qwen-forced",
        SHA_B,
        "window.wav",
        SHA_A,
        "hello",
        "en",
        purpose,
        AudioSpan(SHA_A, 0, 1600, 16000),
        VerifiedTextSpan(SHA_B, 0, 1, SHA_A)
        if purpose is not AlignmentPurpose.NON_AUTHORITATIVE
        else None,
    )


def _batch() -> ForcedAlignmentManyWorkerRequest:
    request = _request()
    item = ForcedAlignmentBatchItem(
        0,
        SHA_B,
        request.relative_audio_path,
        request.audio_digest,
        request.expected_text,
        request.language,
        request.purpose,
        request.verified_span,
        request.span,
    )
    return ForcedAlignmentManyWorkerRequest(
        "request-1", "batch-1", "qwen-forced", SHA_B, 1000, (item,)
    )


@pytest.mark.parametrize("purpose", list(AlignmentPurpose))
def test_forced_alignment_frames_preserve_lexical_authority(
    purpose: AlignmentPurpose,
) -> None:
    request = _request(purpose)
    assert parse_worker_request(encode_worker_request(request)) == request
    batch = _batch()
    batch = replace(
        batch,
        items=(
            replace(
                batch.items[0], purpose=purpose, verified_span=request.verified_span
            ),
        ),
    )
    assert parse_worker_request(encode_worker_request(batch)) == batch


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_text", "x" * (64 * 1024 + 1)),
        ("purpose", "unsupported"),
        ("verified_span", None),
        ("verified_span", []),
        (
            "verified_span",
            {
                "consensus_fingerprint": SHA_B,
                "token_start": 1,
                "token_end": 0,
                "lexical_span_hash": SHA_A,
            },
        ),
        ("relative_audio_path", "../outside.wav"),
        ("relative_audio_path", "C:\\outside.wav"),
        ("audio_digest", "invalid"),
        ("language", ""),
        ("language", "x" * 100),
        ("span", None),
        (
            "span",
            {
                "audio_digest": SHA_B,
                "start_frame": 0,
                "end_frame": 1600,
                "sample_rate": 16000,
            },
        ),
        ("unexpected", True),
    ],
)
@pytest.mark.parametrize("batched", [False, True])
def test_forced_alignment_rejects_untrusted_item_fields(
    field: str, value: object, batched: bool
) -> None:
    raw = json.loads(encode_worker_request(_batch() if batched else _request()))
    item = raw["items"][0] if batched else raw
    item[field] = value
    with pytest.raises((WorkerProtocolError, ValidationError)):
        parse_worker_request(json.dumps(raw).encode())


@pytest.mark.parametrize("items", [[], None, [False], [{"index": -1}], "invalid"])
def test_forced_alignment_batch_requires_a_nonempty_typed_item_array(
    items: object,
) -> None:
    raw = json.loads(encode_worker_request(_batch()))
    raw["items"] = items
    with pytest.raises((WorkerProtocolError, ValidationError)):
        parse_worker_request(json.dumps(raw).encode())


def test_forced_alignment_batch_rejects_duplicate_and_negative_indices() -> None:
    batch = _batch()
    for items in [
        (batch.items[0], batch.items[0]),
        (replace(batch.items[0], index=-1),),
    ]:
        with pytest.raises((WorkerProtocolError, ValidationError)):
            parse_worker_request(encode_worker_request(replace(batch, items=items)))


@pytest.mark.parametrize("code", list(WorkerErrorCode))
def test_worker_error_frames_roundtrip_all_stable_codes(code: WorkerErrorCode) -> None:
    response = WorkerFailure("request-1", code, "Bounded failure", False)
    assert parse_worker_response(encode_worker_response(response)) == response
    item = WorkerItemFailure(
        "request-1",
        "batch-1",
        0,
        SHA_A,
        code,
        "Bounded failure",
        False,
        OperationMetrics(0, 0, 0, 0, None, False, 0),
        OperationTerminalStatus.INVALID_RESULT,
    )
    assert parse_worker_response(encode_worker_response(item)) == item


@pytest.mark.parametrize(
    "field,value",
    [
        ("code", "unsupported"),
        ("retryable", 1),
        ("terminal_status", "completed"),
        ("detail", "unsafe\nline"),
        ("detail", "x" * 513),
        ("index", True),
        ("request_fingerprint", "invalid"),
    ],
)
def test_batch_item_failure_frames_reject_invalid_contracts(
    field: str, value: object
) -> None:
    item = WorkerItemFailure(
        "request-1",
        "batch-1",
        0,
        SHA_A,
        WorkerErrorCode.TIMEOUT,
        "Bounded failure",
        True,
        OperationMetrics(0, 0, 0, 0, None, False, 0),
        OperationTerminalStatus.INVALID_RESULT,
    )
    raw = json.loads(encode_worker_response(item))
    raw[field] = value
    with pytest.raises((WorkerProtocolError, ValidationError)):
        parse_worker_response(json.dumps(raw).encode())


def _status() -> WorkerStatus:
    return WorkerStatus(
        123, "qwen", "3.14", SHA_A, True, (), None, 0, 0, (), 0, None, None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("ready", "true"),
        ("active_request_id", 10),
        ("loaded_engines", [1]),
        ("model_loads", {}),
        ("model_loads", [{"engine": "qwen", "count": -1}]),
        ("pid", 0),
        ("completed_requests", -1),
        ("failed_requests", -1),
        ("peak_resident_memory_bytes", -1),
        ("resident_memory_bytes", -1),
        ("metal_active_memory_bytes", -1),
        ("metal_peak_memory_bytes", -1),
    ],
)
def test_status_frames_validate_process_identity_counters_and_memory(
    field: str, value: object
) -> None:
    raw = json.loads(encode_worker_response(WorkerSuccess("status-1", _status())))
    raw["result"][field] = value
    with pytest.raises((WorkerProtocolError, ValidationError)):
        parse_worker_response(json.dumps(raw).encode())


@pytest.mark.parametrize(
    "field,value",
    [
        ("cache_hit", 1),
        ("cache_miss_reason", 42),
        ("model_loads", -1),
        ("peak_accelerator_memory_bytes", -1),
        ("requested_audio_frames", True),
        ("stage_timings", []),
        ("stage_timings", {"unexpected": 1}),
    ],
)
def test_worker_metrics_reject_invalid_types_and_negative_values(
    field: str, value: object
) -> None:
    raw = json.loads(encode_worker_response(WorkerSuccess("status-1", _status())))
    raw["metrics"][field] = value
    with pytest.raises((WorkerProtocolError, ValidationError)):
        parse_worker_response(json.dumps(raw).encode())


def test_forced_alignment_result_roundtrips_as_an_independently_committable_item() -> (
    None
):
    item = WorkerItemSuccess(
        "request-1",
        "batch-1",
        0,
        SHA_A,
        make_forced_alignment(),
        OperationMetrics(16000, 16000, 100, 100, 0, False, 1),
    )
    assert parse_worker_response(encode_worker_response(item)) == item


@pytest.mark.parametrize("payload", [b"", b"[]", b"not-json", b"\xff"])
def test_frame_readers_reject_invalid_envelopes(payload: bytes) -> None:
    for reader in (parse_worker_request, parse_worker_handshake, parse_worker_response):
        with pytest.raises(WorkerProtocolError):
            reader(payload)


@pytest.mark.parametrize(
    ("frame", "key", "value", "message"),
    [
        ("request", "protocol_version", -1, "version"),
        ("request", "operation", "unknown", "operation"),
        ("request", "request_id", "bad id", "request_id"),
        ("request", "timeout_milliseconds", 0, "timeout"),
        ("handshake", "event", "status", "handshake"),
        ("failure", "code", "unknown", "code"),
        ("failure", "retryable", 1, "retryable"),
        ("failure", "terminal_status", "completed", "terminal"),
        ("success", "terminal_status", "unknown", "terminal"),
        ("success", "terminal_status", "invalid_result", "completed"),
        ("success", "result_type", "unknown", "result type"),
        ("success", "event", "ack", "event"),
        ("success", "protocol_version", -1, "version"),
        ("success", "result", {"unexpected": True}, "result type"),
        ("item", "result_type", "unknown", "result type"),
    ],
)
def test_worker_readers_reject_inconsistent_frames(
    frame: str, key: str, value: object, message: str
) -> None:
    handshake = build_worker_handshake(
        family="whisper",
        engines=("whisper",),
        worker_artifact_fingerprint=SHA_A,
        environment_lock_fingerprint=SHA_B,
        adapter_fingerprint=SHA_A,
    )
    frames = {
        "request": (encode_worker_request(_request()), parse_worker_request),
        "handshake": (encode_worker_handshake(handshake), parse_worker_handshake),
        "failure": (
            encode_worker_response(
                WorkerFailure("req", WorkerErrorCode.TIMEOUT, "timeout", True)
            ),
            parse_worker_response,
        ),
        "success": (
            encode_worker_response(WorkerSuccess("req", None)),
            parse_worker_response,
        ),
        "item": (
            encode_worker_response(
                WorkerItemSuccess(
                    "req",
                    "batch",
                    0,
                    SHA_A,
                    make_forced_alignment(),
                    OperationMetrics(0, 0, 0, 0, None, False, 0),
                )
            ),
            parse_worker_response,
        ),
    }
    payload, parse = frames[frame]
    raw = json.loads(payload)
    raw[key] = value
    with pytest.raises(WorkerProtocolError, match=message):
        parse(json.dumps(raw).encode())


def test_all_frame_writers_bound_encoded_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    handshake = build_worker_handshake(
        family="whisper",
        engines=("whisper",),
        worker_artifact_fingerprint=SHA_A,
        environment_lock_fingerprint=SHA_B,
        adapter_fingerprint=SHA_A,
    )
    monkeypatch.setattr("yakbox.speech.analysis_protocol.MAXIMUM_WORKER_FRAME_BYTES", 4)
    with pytest.raises(WorkerProtocolError, match="too large"):
        encode_worker_response(WorkerSuccess("req", None))
    with pytest.raises(WorkerProtocolError, match="too large"):
        encode_worker_request(_request())
    with pytest.raises(WorkerProtocolError, match="too large"):
        encode_worker_handshake(handshake)


def test_unload_preserves_target_engine() -> None:
    request = UnloadWorkerRequest("unload-1", "parakeet")
    assert parse_worker_request(encode_worker_request(request)) == request


@pytest.mark.parametrize("detail", ["é" * 257, "line\ranother"])
def test_worker_failures_require_single_line_bounded_by_utf8_bytes(detail: str) -> None:
    with pytest.raises(WorkerProtocolError, match="detail"):
        WorkerFailure("req", WorkerErrorCode.TIMEOUT, detail, True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("family", "", "environment identity"),
        ("environment_fingerprint", "a", "fingerprint"),
        (
            "model_loads",
            (WorkerModelLoad("qwen", 1), WorkerModelLoad("qwen", 2)),
            "stable",
        ),
    ],
)
def test_status_requires_useful_environment_and_unique_load_counts(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(WorkerProtocolError, match=message):
        replace(_status(), **{field: value})
