from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from tests.support.speech_analysis import (
    SHA_A,
    SHA_B,
    SHA_C,
    make_forced_alignment,
    make_recognition,
    write_audio_span,
)

from yakbox.errors import SpeechAnalysisError, ValidationError, WorkerProtocolError
from yakbox.speech.analysis_models import AlignmentPurpose
from yakbox.speech.analysis_protocol import (
    AnalysisWorkerResponse,
    RecognitionBatchItem,
    RecognitionManyWorkerRequest,
    StatusWorkerRequest,
    WorkerBatchFinished,
    WorkerErrorCode,
    WorkerFailure,
    WorkerItemFailure,
    WorkerItemSuccess,
    WorkerSuccess,
)
from yakbox.speech.analysis_runtime import (
    BUILT_IN_WORKERS,
    AnalysisWorkerPool,
    IsolatedAnalysisWorker,
    WorkerBackedForcedAligner,
    WorkerBackedSpeechRecognizer,
)
from yakbox.speech.analysis_scheduler import OperationMetrics, WorkerHandshake


def _worker(root: Path, family: str = "whisper") -> IsolatedAnalysisWorker:
    return IsolatedAnalysisWorker(
        BUILT_IN_WORKERS[family],
        audio_root=root,
        model_root=root,
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=SHA_B,
        lock_digest=SHA_C,
    )


def _request() -> RecognitionManyWorkerRequest:
    item = RecognitionBatchItem(
        0,
        SHA_C,
        "window.wav",
        SHA_A,
        "en",
        make_recognition("whisper", ("hello",)).span,
    )
    return RecognitionManyWorkerRequest(
        "request-1", "batch-1", "whisper", SHA_B, 1000, (item,)
    )


def _success() -> WorkerItemSuccess:
    return WorkerItemSuccess(
        "request-1",
        "batch-1",
        0,
        SHA_C,
        make_recognition("whisper", ("hello",)),
        OperationMetrics(16000, 16000, 1, 1, None, False, 1),
    )


@pytest.mark.asyncio
async def test_analysis_batch_streams_verified_items_and_keeps_worker_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path)
    process = SimpleNamespace(stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()))
    monkeypatch.setattr(worker, "_ensure_process", AsyncMock(return_value=process))
    monkeypatch.setattr(
        worker,
        "_read_response",
        AsyncMock(
            side_effect=[_success(), WorkerBatchFinished("request-1", "batch-1", 1)]
        ),
    )
    terminate = AsyncMock()
    monkeypatch.setattr(worker, "_terminate", terminate)
    responses = [
        item async for item in worker.request_many(_request(), timeout_seconds=1)
    ]
    assert responses == [_success()]
    assert b'"recognize_many"' in process.stdin.write.call_args.args[0]
    assert worker._active_request_id is None
    await worker.wait_idle()
    terminate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        WorkerBatchFinished("request-1", "batch-1", 1),
        WorkerBatchFinished("wrong", "batch-1", 1),
        WorkerSuccess("request-1", None),
        replace(_success(), request_fingerprint=SHA_B),
        replace(_success(), batch_id="wrong"),
    ],
)
async def test_analysis_batch_discards_workers_after_invalid_or_incomplete_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: AnalysisWorkerResponse
) -> None:
    worker = _worker(tmp_path)
    monkeypatch.setattr(worker, "_start_batch", AsyncMock(return_value=object()))
    monkeypatch.setattr(worker, "_read_response", AsyncMock(return_value=response))
    terminate = AsyncMock()
    monkeypatch.setattr(worker, "_terminate", terminate)
    with pytest.raises(WorkerProtocolError):
        _ = [item async for item in worker.request_many(_request(), timeout_seconds=1)]
    terminate.assert_awaited_once()
    assert worker._active_request_id is None
    await worker.wait_idle()


@pytest.mark.asyncio
async def test_analysis_batch_deadline_includes_stalled_request_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path)

    async def stalled(_request: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, "_start_batch", stalled)
    terminate = AsyncMock()
    monkeypatch.setattr(worker, "_terminate", terminate)
    with pytest.raises(TimeoutError):
        _ = [
            item async for item in worker.request_many(_request(), timeout_seconds=0.01)
        ]
    terminate.assert_awaited_once()
    with pytest.raises(ValidationError):
        _ = [item async for item in worker.request_many(_request(), timeout_seconds=0)]


@pytest.mark.asyncio
async def test_closing_a_partially_consumed_analysis_batch_terminates_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path)
    monkeypatch.setattr(worker, "_start_batch", AsyncMock(return_value=object()))
    monkeypatch.setattr(worker, "_read_response", AsyncMock(return_value=_success()))
    terminate = AsyncMock()
    monkeypatch.setattr(worker, "_terminate", terminate)
    stream = cast(
        AsyncGenerator[WorkerItemSuccess | WorkerItemFailure],
        worker.request_many(_request(), timeout_seconds=1),
    )
    assert await anext(stream) == _success()
    await stream.aclose()
    terminate.assert_awaited_once()
    assert worker._active_request_id is None


@pytest.mark.asyncio
async def test_analysis_soft_cancel_sends_protocol_request_without_killing_worker(
    tmp_path: Path,
) -> None:
    worker = _worker(tmp_path)
    assert (await worker.soft_cancel("unknown")).code is WorkerErrorCode.INVALID_REQUEST
    process = SimpleNamespace(
        returncode=None, stdin=SimpleNamespace(write=Mock(), drain=AsyncMock())
    )
    worker._process = cast(asyncio.subprocess.Process, process)
    worker._active_request_id = "request-1"
    assert (await worker.soft_cancel("request-1")).code is WorkerErrorCode.CANCELLED
    assert b'"cancel"' in process.stdin.write.call_args.args[0]
    assert "request-1" in worker._cancelled_request_ids
    process.stdin.drain.side_effect = BrokenPipeError
    assert (await worker.soft_cancel("request-1")).code is WorkerErrorCode.CANCELLED


@pytest.mark.asyncio
async def test_forced_aligner_client_preserves_exact_materialized_audio_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "window.wav"
    span = write_audio_span(audio)
    worker = _worker(tmp_path, "qwen")
    evidence = make_forced_alignment(span)
    request = AsyncMock(return_value=WorkerSuccess("force-align-1", evidence))
    monkeypatch.setattr(worker, "request", request)
    aligner = WorkerBackedForcedAligner(
        engine="qwen-forced",
        worker=worker,
        audio_root=tmp_path,
        adapter_fingerprint=SHA_B,
        timeout_seconds=2,
    )
    assert aligner.fingerprint
    result = await aligner.force_align(
        audio,
        "hello",
        language="en",
        purpose=AlignmentPurpose.NON_AUTHORITATIVE,
        span=span,
    )
    assert result == evidence
    actual = request.call_args.args[0]
    assert actual.audio_digest == span.audio_digest
    assert actual.relative_audio_path == "window.wav"
    assert actual.expected_text == "hello"
    assert actual.timeout_milliseconds == 2000
    with pytest.raises(ValidationError, match="exact span"):
        await aligner.force_align(
            audio,
            "hello",
            language="en",
            purpose=AlignmentPurpose.NON_AUTHORITATIVE,
            span=replace(span, end_frame=100),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        WorkerFailure(
            "failure", WorkerErrorCode.MODEL_UNAVAILABLE, "Unavailable", False
        ),
        WorkerBatchFinished("request-1", "batch-1", 0),
        WorkerSuccess("success", None),
    ],
)
async def test_forced_aligner_client_rejects_failures_and_wrong_evidence_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: AnalysisWorkerResponse
) -> None:
    audio = tmp_path / "window.wav"
    write_audio_span(audio)
    worker = _worker(tmp_path, "qwen")
    monkeypatch.setattr(worker, "request", AsyncMock(return_value=response))
    aligner = WorkerBackedForcedAligner(
        engine="qwen-forced",
        worker=worker,
        audio_root=tmp_path,
        adapter_fingerprint=SHA_B,
        timeout_seconds=2,
    )
    with pytest.raises((SpeechAnalysisError, WorkerProtocolError)):
        await aligner.force_align(
            audio, "hello", language="en", purpose=AlignmentPurpose.NON_AUTHORITATIVE
        )


@pytest.mark.asyncio
async def test_pool_routes_all_engine_roles_and_closes_each_resident_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workers = {name: _worker(tmp_path, name) for name in BUILT_IN_WORKERS}
    with pytest.raises(ValidationError, match="every built-in family"):
        AnalysisWorkerPool({"qwen": workers["qwen"]})
    pool = AnalysisWorkerPool(workers)
    assert pool.for_engine("qwen-forced") is pool.for_engine("qwen") is workers["qwen"]
    with pytest.raises(ValidationError, match="Unknown"):
        pool.for_engine("unknown")
    closes = [AsyncMock() for _ in workers]
    for worker, close in zip(workers.values(), closes, strict=True):
        monkeypatch.setattr(worker, "close", close)
    await pool.close()
    for close in closes:
        close.assert_awaited_once()


@pytest.mark.parametrize(
    ("frame", "message"), [(b"", "incomplete"), (b"{}\n", "field"), (b"bad\n", "JSON")]
)
@pytest.mark.asyncio
async def test_handshake_failure_discards_child_and_never_marks_it_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frame: bytes, message: str
) -> None:
    worker = _worker(tmp_path)
    stdout = asyncio.StreamReader()
    stdout.feed_data(frame)
    stdout.feed_eof()
    process = Mock(stdout=stdout, returncode=None, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=process)
    )
    with pytest.raises(WorkerProtocolError, match=message):
        await worker.start()
    process.terminate.assert_called_once()
    assert worker.generation == 1 and worker.handshake is None and worker.pid is None


@pytest.mark.asyncio
async def test_single_request_boundary_rejects_batches_and_invalid_timeout_before_start(
    tmp_path: Path,
) -> None:
    worker = _worker(tmp_path)
    with pytest.raises(ValidationError, match="timeout"):
        await worker.request(StatusWorkerRequest("status"), timeout_seconds=0)
    with pytest.raises(WorkerProtocolError, match="request_many"):
        await worker.request(_request(), timeout_seconds=5)
    assert worker.generation == 0


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (WorkerFailure("req", WorkerErrorCode.TIMEOUT, "timeout", True), "timeout"),
        (_success(), "batch frame"),
        (WorkerSuccess("req", None), "recognition evidence"),
    ],
)
@pytest.mark.asyncio
async def test_recognizer_client_cannot_use_missing_or_incorrect_worker_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: AnalysisWorkerResponse,
    message: str,
) -> None:
    audio = tmp_path / "audio.wav"
    span = write_audio_span(audio)
    worker = _worker(tmp_path)
    monkeypatch.setattr(worker, "request", AsyncMock(return_value=result))

    def client(timeout: float, engine: str) -> WorkerBackedSpeechRecognizer:
        return WorkerBackedSpeechRecognizer(
            engine=engine,
            worker=worker,
            audio_root=tmp_path,
            adapter_fingerprint=SHA_B,
            timeout_seconds=timeout,
        )

    with pytest.raises(ValidationError, match="timeout"):
        client(0, "whisper")
    with pytest.raises(ValidationError, match="family"):
        client(5, "parakeet")
    with pytest.raises((SpeechAnalysisError, WorkerProtocolError), match=message):
        await client(5, "whisper").recognize(audio, language="en", span=span)


def test_worker_definition_binds_lock_and_requires_unique_packages() -> None:
    definition = BUILT_IN_WORKERS["whisper"]
    assert definition.environment_fingerprint(
        SHA_A
    ) != definition.environment_fingerprint(SHA_B)
    with pytest.raises(ValidationError, match="constraint"):
        replace(definition.packages[0], version="")
    for changes, message in [
        ({"family": ""}, "incomplete"),
        ({"packages": definition.packages * 2}, "unique"),
        ({"python_version": "3.13"}, "3.14"),
    ]:
        with pytest.raises(ValidationError, match=message):
            replace(definition, **changes)


def test_forced_aligner_rejects_incompatible_worker_family(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="family"):
        WorkerBackedForcedAligner(
            engine="qwen-forced",
            worker=_worker(tmp_path),
            audio_root=tmp_path,
            adapter_fingerprint=SHA_A,
            timeout_seconds=1,
        )


@pytest.mark.parametrize(
    ("problem", "message"), [("missing stdin", "pipes"), ("wrong id", "request ID")]
)
@pytest.mark.asyncio
async def test_worker_discards_protocol_violations_in_single_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str, message: str
) -> None:
    worker = _worker(tmp_path)
    process = Mock(
        stdout=Mock(),
        stdin=None if problem == "missing stdin" else Mock(drain=AsyncMock()),
    )
    monkeypatch.setattr(worker, "_ensure_process", AsyncMock(return_value=process))
    monkeypatch.setattr(
        worker, "_read_response", AsyncMock(return_value=WorkerSuccess("other", None))
    )
    with pytest.raises(WorkerProtocolError, match=message):
        await worker.request(StatusWorkerRequest("this"), timeout_seconds=1)
    await worker.wait_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_during_start", [False, True])
async def test_concurrent_starts_share_one_child_and_reap_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_during_start: bool
) -> None:
    worker = _worker(tmp_path)
    spawned: list[asyncio.subprocess.Process] = []
    entered = asyncio.Event()
    release = asyncio.Event()
    read_handshake = worker._read_handshake

    async def delayed_handshake(process: asyncio.subprocess.Process) -> WorkerHandshake:
        spawned.append(process)
        entered.set()
        await release.wait()
        return await read_handshake(process)

    monkeypatch.setattr(worker, "_read_handshake", delayed_handshake)
    async with asyncio.timeout(10):
        starts = [asyncio.create_task(worker.start()) for _ in range(3)]
        try:
            await entered.wait()
            starts[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await starts[0]
            if close_during_start:
                await worker.close()
                results = await asyncio.gather(*starts[1:], return_exceptions=True)
                assert all(
                    isinstance(result, asyncio.CancelledError) for result in results
                )
            else:
                release.set()
                first, second = await asyncio.gather(*starts[1:])
                assert first == second == worker.handshake
                assert (
                    await worker.request(
                        StatusWorkerRequest("status"), timeout_seconds=2
                    )
                ).request_id == "status"
        finally:
            release.set()
            await worker.close()
            await asyncio.gather(*starts, return_exceptions=True)
    assert len(spawned) == worker.generation == 1
    assert spawned[0].returncode is not None
    assert worker.pid is None and worker.handshake is None
