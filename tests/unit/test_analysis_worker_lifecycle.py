from __future__ import annotations

import asyncio
import hashlib
import queue
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import pytest
from tests.support.speech_analysis import (
    SHA_A,
    SHA_B,
    SHA_C,
    FakeEngineFactory,
    make_forced_alignment,
    make_recognition,
    write_audio_span,
)

from yakbox.errors import ModelIntegrityError, WorkerProtocolError
from yakbox.speech.analysis_models import (
    AudioSpan,
    RecognitionResult,
)
from yakbox.speech.analysis_protocol import (
    AnalysisWorkerRequest,
    AnalysisWorkerResponse,
    CancellationWorkerRequest,
    RecognitionBatchItem,
    RecognitionManyWorkerRequest,
    RecognitionWorkerRequest,
    ShutdownWorkerRequest,
    StatusWorkerRequest,
    UnloadWorkerRequest,
    WorkerBatchFinished,
    WorkerErrorCode,
    WorkerFailure,
    WorkerItemSuccess,
    WorkerModelLoad,
    WorkerStatus,
    WorkerSuccess,
    encode_worker_handshake,
    encode_worker_request,
    parse_worker_handshake,
    parse_worker_response,
)
from yakbox.speech.analysis_runtime import (
    BUILT_IN_WORKERS,
    IsolatedAnalysisWorker,
    ProtocolSupervisedWorker,
)
from yakbox.speech.analysis_scheduler import (
    BatchOperation,
    BatchWorkItem,
    OperationMetrics,
    OperationTerminalStatus,
    build_worker_handshake,
)
from yakbox.speech.analysis_services import (
    FakeForcedAligner,
    FakeSpeechRecognizer,
)
from yakbox.speech.analysis_worker import (
    AnalysisWorkerApplication,
    _serve,
)


@pytest.mark.asyncio
async def test_worker_application_matches_direct_fake_adapter_and_unloads(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "window.wav"
    span = write_audio_span(audio)
    recognizer = FakeSpeechRecognizer(
        SHA_B,
        lambda _path, _language, actual_span: make_recognition(
            "whisper", ("wren", "asked"), span=actual_span
        ),
    )
    aligner = FakeForcedAligner(
        SHA_C,
        lambda _path, _text, _language, _purpose, _verified, actual_span: (
            make_forced_alignment(actual_span)
        ),
    )
    application = AnalysisWorkerApplication(
        family="whisper",
        audio_root=tmp_path,
        factory=FakeEngineFactory(recognizer, aligner),
        pid=42,
    )
    request = RecognitionWorkerRequest(
        "recognize-1",
        "whisper",
        recognizer.fingerprint,
        audio.name,
        span.audio_digest,
        "en",
        span,
    )

    direct = await recognizer.recognize(audio, language="en", span=span)
    response = await application.handle(request)
    assert response.result == direct
    assert application.status().loaded_engines == ("whisper",)
    assert application.status().model_loads == (WorkerModelLoad("whisper", 1),)

    await application.handle(UnloadWorkerRequest("unload-1", "whisper"))
    assert application.status().loaded_engines == ()

    with pytest.raises(ModelIntegrityError, match="digest"):
        await application.handle(
            RecognitionWorkerRequest(
                "recognize-2",
                "whisper",
                recognizer.fingerprint,
                audio.name,
                SHA_A,
                "en",
                span,
            )
        )


@pytest.mark.asyncio
async def test_worker_batch_yields_committable_items_and_one_model_load(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "window.wav"
    span = write_audio_span(audio)
    recognizer = FakeSpeechRecognizer(
        SHA_B,
        lambda _path, _language, actual_span: make_recognition(
            "whisper", ("wren", "asked"), span=actual_span
        ),
    )
    application = AnalysisWorkerApplication(
        family="whisper",
        audio_root=tmp_path,
        factory=FakeEngineFactory(
            recognizer,
            FakeForcedAligner(
                SHA_C,
                lambda _path, _text, _language, _purpose, _verified, actual_span: (
                    make_forced_alignment(actual_span)
                ),
            ),
        ),
        pid=42,
    )
    request = RecognitionManyWorkerRequest(
        request_id="operation-1",
        batch_id="batch-1",
        engine="whisper",
        engine_fingerprint=SHA_B,
        timeout_milliseconds=10_000,
        items=tuple(
            RecognitionBatchItem(
                index=index,
                request_fingerprint=f"{index + 1:064x}",
                relative_audio_path=audio.name,
                audio_digest=span.audio_digest,
                language="en",
                span=span,
            )
            for index in range(2)
        ),
    )

    frames = [frame async for frame in application.handle_batch(request)]

    completions = [frame for frame in frames if isinstance(frame, WorkerItemSuccess)]
    assert [frame.index for frame in completions] == [0, 1]
    assert all(
        frame.terminal_status is OperationTerminalStatus.COMPLETED
        for frame in completions
    )
    assert [frame.metrics.model_loads for frame in completions] == [1, 0]
    assert frames[-1] == WorkerBatchFinished("operation-1", "batch-1", 2)
    assert application.status().model_loads == (WorkerModelLoad("whisper", 1),)


class _ProtocolWorkerDouble:
    def __init__(self, span: AudioSpan) -> None:
        self.span = span
        self.batch: RecognitionManyWorkerRequest | None = None
        self.soft_cancelled: str | None = None
        self.closed = False

    async def start(self) -> object:
        return build_worker_handshake(
            family="whisper",
            engines=("whisper",),
            worker_artifact_fingerprint=SHA_A,
            environment_lock_fingerprint=SHA_B,
            adapter_fingerprint=SHA_C,
        )

    async def request_many(
        self,
        request: RecognitionManyWorkerRequest,
        *,
        timeout_seconds: float,
    ) -> AsyncIterator[WorkerItemSuccess]:
        assert timeout_seconds > 0
        self.batch = request
        for item in request.items:
            yield WorkerItemSuccess(
                request.request_id,
                request.batch_id,
                item.index,
                item.request_fingerprint,
                make_recognition("whisper", ("wren", "asked"), span=self.span),
                OperationMetrics(1_600, 1_600, 10, 20, 30, False, 1),
            )

    async def soft_cancel(self, request_id: str) -> WorkerFailure:
        self.soft_cancelled = request_id
        return WorkerFailure(
            request_id,
            WorkerErrorCode.CANCELLED,
            "Analysis worker request was cancelled",
            True,
        )

    async def wait_idle(self) -> None:
        return

    async def close(self) -> None:
        self.closed = True

    async def request(
        self,
        request: AnalysisWorkerRequest,
        *,
        timeout_seconds: float,
        restart_once: bool,
    ) -> AnalysisWorkerResponse:
        del timeout_seconds, restart_once
        if isinstance(request, UnloadWorkerRequest):
            return WorkerSuccess(request.request_id, None)
        return WorkerSuccess(
            request.request_id,
            WorkerStatus(
                pid=1,
                family="whisper",
                python_version="3.14.4",
                environment_fingerprint=SHA_A,
                ready=True,
                loaded_engines=(),
                active_request_id=None,
                completed_requests=1,
                failed_requests=0,
                model_loads=(),
                peak_resident_memory_bytes=100,
                metal_active_memory_bytes=20,
                metal_peak_memory_bytes=30,
                resident_memory_bytes=40,
            ),
        )


@pytest.mark.asyncio
async def test_protocol_supervisor_bridge_executes_and_reports_current_unload_memory(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "window.wav"
    span = write_audio_span(audio)
    worker_double = _ProtocolWorkerDouble(span)

    def request_factory(operation: BatchOperation) -> RecognitionManyWorkerRequest:
        return RecognitionManyWorkerRequest(
            "placeholder",
            "placeholder",
            "placeholder",
            SHA_C,
            30_000,
            tuple(
                RecognitionBatchItem(
                    item.index,
                    item.request_fingerprint,
                    audio.name,
                    span.audio_digest,
                    "en",
                    span,
                )
                for item in operation.items
            ),
        )

    bridge = ProtocolSupervisedWorker(
        cast(IsolatedAnalysisWorker, worker_double),
        request_factory=request_factory,
    )
    operation = BatchOperation(
        "operation-1",
        "batch-1",
        "whisper",
        SHA_B,
        "recognize_many",
        time.monotonic_ns() + 10_000_000_000,
        (BatchWorkItem(0, SHA_C, audio.name, 0, 1_600),),
    )

    completions = [item async for item in bridge.execute(operation)]
    watermark = await bridge.unload("whisper")

    assert await bridge.handshake() == await worker_double.start()
    assert len(completions) == 1
    assert completions[0].terminal_status is OperationTerminalStatus.COMPLETED
    assert completions[0].evidence_fingerprint is not None
    assert worker_double.batch is not None
    assert worker_double.batch.request_id == "operation-1"
    assert worker_double.batch.batch_id == "batch-1"
    assert worker_double.batch.engine_fingerprint == SHA_B
    assert watermark.resident_bytes == 40
    assert watermark.accelerator_bytes == 20


class _BlockingRecognizer:
    fingerprint = SHA_B

    def __init__(self, span: AudioSpan) -> None:
        self.span = span
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def recognize(
        self,
        audio: Path,
        *,
        language: str,
        span: AudioSpan | None = None,
    ) -> RecognitionResult:
        del audio
        assert language == "en"
        assert span == self.span
        self.started.set()
        await self.release.wait()
        return make_recognition("whisper", ("wren", "asked"), span=span)


@pytest.mark.asyncio
async def test_worker_serves_status_and_cancellation_while_inference_is_active(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "window.wav"
    span = write_audio_span(audio)
    recognizer = _BlockingRecognizer(span)
    application = AnalysisWorkerApplication(
        family="whisper",
        audio_root=tmp_path,
        factory=FakeEngineFactory(
            recognizer,
            FakeForcedAligner(
                SHA_C,
                lambda _path, _text, _language, _purpose, _verified, actual_span: (
                    make_forced_alignment(actual_span)
                ),
            ),
        ),
        pid=42,
    )
    inputs: queue.Queue[bytes] = queue.Queue()
    outputs: list[bytes] = []

    def reader(_maximum: int) -> bytes:
        return inputs.get(timeout=5)

    def writer(value: bytes) -> None:
        outputs.append(value)

    handshake = build_worker_handshake(
        family="whisper",
        engines=("whisper",),
        worker_artifact_fingerprint=SHA_A,
        environment_lock_fingerprint=SHA_B,
        adapter_fingerprint=SHA_C,
    )
    serving = asyncio.create_task(_serve(application, handshake, reader, writer))
    inputs.put(
        encode_worker_request(
            RecognitionWorkerRequest(
                "recognize-1",
                "whisper",
                SHA_B,
                audio.name,
                span.audio_digest,
                "en",
                span,
            )
        )
        + b"\n"
    )
    await recognizer.started.wait()
    inputs.put(encode_worker_request(StatusWorkerRequest("status-1")) + b"\n")
    inputs.put(
        encode_worker_request(CancellationWorkerRequest("cancel-1", "recognize-1"))
        + b"\n"
    )
    await _wait_for_output_count(outputs, 3)

    status = parse_worker_response(outputs[1].rstrip(b"\n"))
    cancellation = parse_worker_response(outputs[2].rstrip(b"\n"))
    assert isinstance(status, WorkerSuccess)
    assert isinstance(status.result, WorkerStatus)
    assert status.result.active_request_id == "recognize-1"
    assert cancellation == WorkerSuccess("cancel-1", None)

    recognizer.release.set()
    await _wait_for_output_count(outputs, 4)
    inputs.put(encode_worker_request(ShutdownWorkerRequest("shutdown-1")) + b"\n")
    assert await asyncio.wait_for(serving, timeout=5) == 0
    inference = parse_worker_response(outputs[3].rstrip(b"\n"))
    assert isinstance(inference, WorkerSuccess)
    assert isinstance(inference.result, RecognitionResult)


async def _wait_for_output_count(outputs: list[bytes], count: int) -> None:
    for _attempt in range(1_000):
        if len(outputs) >= count:
            return
        await asyncio.sleep(0.001)
    raise AssertionError("Worker did not emit the expected control response")


class _BlockingSupervisorWorker(IsolatedAnalysisWorker):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(
            BUILT_IN_WORKERS["whisper"],
            audio_root=tmp_path / "audio",
            model_root=tmp_path / "models",
            calibration_fingerprint=SHA_A,
            worker_artifact_digest=SHA_B,
            lock_digest=SHA_C,
        )
        self.started = asyncio.Event()
        self.terminated = asyncio.Event()

    @override
    async def _exchange(self, request: AnalysisWorkerRequest) -> AnalysisWorkerResponse:
        del request
        self.started.set()
        await self.terminated.wait()
        raise EOFError

    @override
    async def _terminate(self) -> None:
        self.terminated.set()


class _TerminatedSupervisorWorker(_BlockingSupervisorWorker):
    @override
    async def _exchange(self, request: AnalysisWorkerRequest) -> AnalysisWorkerResponse:
        del request
        raise EOFError

    @override
    async def _terminate(self) -> None:
        return


@pytest.mark.asyncio
async def test_unexpected_worker_exit_is_not_misreported_as_timeout(
    tmp_path: Path,
) -> None:
    worker = _TerminatedSupervisorWorker(tmp_path)

    response = await worker.request(
        StatusWorkerRequest("terminated-request"),
        timeout_seconds=10,
    )

    assert isinstance(response, WorkerFailure)
    assert response.code.value == "worker_terminated"
    assert response.retryable is True


@pytest.mark.asyncio
async def test_active_cancellation_is_not_replayed_by_restart(
    tmp_path: Path,
) -> None:
    worker = _BlockingSupervisorWorker(tmp_path)
    request = StatusWorkerRequest("active-request")
    pending = asyncio.create_task(worker.request(request, timeout_seconds=10))
    await worker.started.wait()

    wrong = await worker.cancel("different-request")
    assert wrong.code.value == "invalid_request"
    cancelled = await worker.cancel(request.request_id)
    response = await pending

    assert cancelled.code.value == "cancelled"
    assert isinstance(response, WorkerFailure)
    assert response.code.value == "cancelled"


@pytest.mark.asyncio
async def test_soft_cancellation_precedes_forced_termination_for_blocked_inference(
    tmp_path: Path,
) -> None:
    worker = _BlockingSupervisorWorker(tmp_path)
    request = StatusWorkerRequest("active-request")
    pending = asyncio.create_task(worker.request(request, timeout_seconds=10))
    await worker.started.wait()

    soft = await worker.soft_cancel(request.request_id)
    idle = asyncio.create_task(worker.wait_idle())
    await asyncio.sleep(0)

    assert soft.code.value == "cancelled"
    assert not idle.done()
    await worker.cancel(request.request_id)
    response = await pending
    await idle
    assert isinstance(response, WorkerFailure)
    assert response.code.value == "cancelled"


@pytest.mark.asyncio
async def test_cancellation_during_handshake_returns_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def interrupted_handshake(
        _self: IsolatedAnalysisWorker,
        _request: AnalysisWorkerRequest,
    ) -> AnalysisWorkerResponse:
        started.set()
        await release.wait()
        raise WorkerProtocolError("Analysis worker handshake is incomplete")

    worker = IsolatedAnalysisWorker(
        BUILT_IN_WORKERS["whisper"],
        audio_root=tmp_path / "audio",
        model_root=tmp_path / "models",
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=SHA_B,
        lock_digest=SHA_C,
    )
    monkeypatch.setattr(worker, "_exchange", interrupted_handshake.__get__(worker))
    request = StatusWorkerRequest("handshake-cancellation")
    pending = asyncio.create_task(worker.request(request, timeout_seconds=10))
    await started.wait()

    cancellation = await worker.cancel(request.request_id)
    release.set()
    response = await pending

    assert cancellation.code.value == "cancelled"
    assert isinstance(response, WorkerFailure)
    assert response.code.value == "cancelled"


@pytest.mark.asyncio
async def test_framed_transport_rejects_truncated_unexpected_and_oversized_stdout(
    tmp_path: Path,
) -> None:
    worker = IsolatedAnalysisWorker(
        BUILT_IN_WORKERS["whisper"],
        audio_root=tmp_path / "audio",
        model_root=tmp_path / "models",
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=SHA_B,
        lock_digest=SHA_C,
    )

    truncated = asyncio.StreamReader()
    truncated.feed_data(b'{"protocol_version":2')
    truncated.feed_eof()
    with pytest.raises(EOFError):
        await worker._read_response(
            cast(asyncio.subprocess.Process, SimpleNamespace(stdout=truncated))
        )

    unexpected = asyncio.StreamReader()
    unexpected.feed_data(b"upstream debug output\n")
    with pytest.raises(WorkerProtocolError):
        await worker._read_response(
            cast(asyncio.subprocess.Process, SimpleNamespace(stdout=unexpected))
        )

    oversized = asyncio.StreamReader(limit=64)
    oversized.feed_data((b"x" * 128) + b"\n")
    with pytest.raises(WorkerProtocolError, match="too large"):
        await worker._read_response(
            cast(asyncio.subprocess.Process, SimpleNamespace(stdout=oversized))
        )


@pytest.mark.asyncio
async def test_worker_discards_stderr_instead_of_buffering_unbounded_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    definition = BUILT_IN_WORKERS["whisper"]
    handshake = build_worker_handshake(
        family=definition.family,
        engines=definition.engines,
        worker_artifact_fingerprint=SHA_B,
        environment_lock_fingerprint=SHA_C,
        adapter_fingerprint=definition.fingerprint,
    )
    stdout = asyncio.StreamReader()
    stdout.feed_data(encode_worker_handshake(handshake) + b"\n")
    stopped = asyncio.Event()

    class Stdin:
        def write(self, _value: bytes) -> None:
            return

        async def drain(self) -> None:
            return

    class Process:
        stdin = Stdin()
        returncode: int | None = None
        pid = 42

        def __init__(self) -> None:
            self.stdout = stdout

        def terminate(self) -> None:
            self.returncode = -15
            stopped.set()

        def kill(self) -> None:
            self.returncode = -9
            stopped.set()

        async def wait(self) -> int:
            await stopped.wait()
            return self.returncode or 0

    options: dict[str, object] = {}

    async def spawn(*_arguments: object, **kwargs: object) -> Process:
        options.update(kwargs)
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    worker = IsolatedAnalysisWorker(
        definition,
        audio_root=tmp_path / "audio",
        model_root=tmp_path / "models",
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=SHA_B,
        lock_digest=SHA_C,
    )

    await worker.start()
    await worker._terminate()

    assert options["stderr"] is asyncio.subprocess.DEVNULL


def test_worker_uses_only_a_digest_bound_explicit_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "analysis-worker.pyz"
    artifact.write_bytes(b"worker")
    digest = hashlib.sha256(b"worker").hexdigest()
    worker = IsolatedAnalysisWorker(
        BUILT_IN_WORKERS["whisper"],
        audio_root=tmp_path / "audio",
        model_root=tmp_path / "models",
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=digest,
        lock_digest=SHA_C,
        worker_artifact_path=artifact,
    )

    assert worker._worker_entrypoint() == (str(artifact),)

    artifact.write_bytes(b"changed")
    with pytest.raises(WorkerProtocolError, match="digest differs"):
        worker._worker_entrypoint()


@pytest.mark.asyncio
async def test_graceful_close_terminates_child_that_never_closes_its_pipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped = asyncio.Event()

    class Process:
        returncode: int | None = None

        def terminate(self) -> None:
            self.returncode = -15
            stopped.set()

        def kill(self) -> None:
            self.returncode = -9
            stopped.set()

        async def wait(self) -> int:
            await stopped.wait()
            return self.returncode or 0

    async def successful_shutdown(
        _self: IsolatedAnalysisWorker,
        _process: asyncio.subprocess.Process,
        request: AnalysisWorkerRequest,
    ) -> AnalysisWorkerResponse:
        return WorkerSuccess(request.request_id, None)

    monkeypatch.setattr(
        "yakbox.speech.analysis_runtime._GRACEFUL_SHUTDOWN_SECONDS", 0.001
    )
    monkeypatch.setattr(IsolatedAnalysisWorker, "_exchange_on", successful_shutdown)
    worker = IsolatedAnalysisWorker(
        BUILT_IN_WORKERS["whisper"],
        audio_root=tmp_path / "audio",
        model_root=tmp_path / "models",
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=SHA_B,
        lock_digest=SHA_C,
    )
    process = Process()
    worker._process = cast(asyncio.subprocess.Process, process)

    await asyncio.wait_for(worker.close(), timeout=1)

    assert stopped.is_set()
    assert worker.pid is None


def test_worker_environment_drops_credentials_proxies_indexes_and_python_paths(
    tmp_path: Path,
) -> None:
    source = {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "TMPDIR": str(tmp_path),
        "AWS_SECRET_ACCESS_KEY": "secret",
        "HF_TOKEN": "secret",
        "HTTP_PROXY": "https://proxy.invalid",
        "HTTPS_PROXY": "https://proxy.invalid",
        "PIP_INDEX_URL": "https://index.invalid",
        "UV_INDEX": "https://index.invalid",
        "PYTHONPATH": "/untrusted",
        "UNRELATED_PARENT_VALUE": "private",
    }

    worker = IsolatedAnalysisWorker(
        BUILT_IN_WORKERS["whisper"],
        audio_root=tmp_path / "audio",
        model_root=tmp_path / "models",
        calibration_fingerprint=SHA_A,
        worker_artifact_digest=SHA_B,
        lock_digest=SHA_C,
        environment=source,
    )

    assert worker.environment == {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "TMPDIR": str(tmp_path),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def test_worker_entrypoint_serves_lifecycle_over_standard_streams(
    tmp_path: Path,
) -> None:
    requests = (
        StatusWorkerRequest("initial"),
        UnloadWorkerRequest("unload", "whisper"),
        ShutdownWorkerRequest("shutdown"),
    )
    run = subprocess.run(  # noqa: S603 - fixed local worker command and arguments
        [
            sys.executable,
            "-m",
            "yakbox.speech.analysis_worker",
            "--family",
            "whisper",
            "--audio-root",
            str(tmp_path),
            "--model-root",
            str(tmp_path / "models"),
            "--calibration-fingerprint",
            SHA_A,
            "--worker-artifact-digest",
            SHA_B,
            "--lock-digest",
            SHA_C,
            "--definition-fingerprint",
            SHA_A,
        ],
        input=b"".join(encode_worker_request(request) + b"\n" for request in requests),
        timeout=15,
        capture_output=True,
        check=True,
    )
    first, *results = run.stdout.splitlines()
    handshake = parse_worker_handshake(first)
    assert handshake.worker_artifact_fingerprint == SHA_B
    assert handshake.environment_lock_fingerprint == SHA_C
    initial, unload, shutdown = map(parse_worker_response, results)
    assert isinstance(initial, WorkerSuccess)
    assert isinstance(initial.result, WorkerStatus)
    assert initial.result.family == "whisper"
    assert initial.result.ready and initial.result.loaded_engines == ()
    assert unload == WorkerSuccess("unload", None)
    assert shutdown == WorkerSuccess("shutdown", None)
