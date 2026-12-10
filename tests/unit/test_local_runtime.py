from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Coroutine
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from yakbox import local_runtime
from yakbox.audio.crop import SpeechRegion
from yakbox.contracts import schema_uri
from yakbox.errors import BuildError, ValidationError
from yakbox.local_runtime import (
    _MAXIMUM_MESSAGE_BYTES,
    RUNTIME_PROTOCOL_VERSION,
    LocalRuntimeOptions,
    LocalRuntimeStatus,
    PersistentLocalSpeechService,
    PersistentMlxWhisperAligner,
    _artifact_from_runtime,
    _runtime_error,
    _RuntimeMemoryLimitError,
    _RuntimeServer,
    _send_endpoint,
    _stale_start_lock,
    _wait_for_runtime,
    ensure_local_runtime,
    local_runtime_status,
    runtime_request,
    stop_local_runtime,
)
from yakbox.speech.alignment import AlignmentResult, AlignmentToken
from yakbox.speech.models import AudioFormat, SpeechArtifact, SpeechSynthesisRequest
from yakbox.speech.services import FakeSpeechService
from yakbox.speech.workers import IsolatedLocalSpeechService


def test_runtime_starts_without_loading_models(tmp_path: Path) -> None:
    server = _RuntimeServer(
        tmp_path,
        LocalRuntimeOptions(idle_timeout_seconds=30),
    )

    status = server.status()

    assert status["running"] is True
    assert status["tts_model_loaded"] is False
    assert status["whisper_models"] == 0
    assert status["conditioning_cache_entries"] == 0


@pytest.mark.asyncio
async def test_runtime_rejects_mp3_before_contacting_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = PersistentLocalSpeechService(
        tmp_path,
        device="cpu",
        options=LocalRuntimeOptions(),
        request_timeout_seconds=5,
    )
    exchange = AsyncMock()
    monkeypatch.setattr("yakbox.local_runtime.runtime_request", exchange)
    destination = tmp_path / "not-created" / "speech.mp3"
    with pytest.raises(ValidationError, match="writes WAV"):
        await service.synthesize_to_file(
            SpeechSynthesisRequest("Hi.", "narrator", output_format=AudioFormat.MP3),
            destination,
        )
    exchange.assert_not_called()
    assert not destination.parent.exists()


def test_runtime_options_reject_unbounded_values() -> None:
    with pytest.raises(ValidationError, match="idle timeout"):
        LocalRuntimeOptions(idle_timeout_seconds=0)
    with pytest.raises(ValidationError, match="cache size"):
        LocalRuntimeOptions(conditioning_cache_size=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_runtime_idle_timeout_rejects_nonfinite_values(value: float) -> None:
    with pytest.raises(ValidationError, match="positive and finite"):
        LocalRuntimeOptions(idle_timeout_seconds=value)


def _endpoint_fixture(workspace: Path, port: object) -> bytes:
    return json.dumps(
        {
            "$schema": schema_uri("local-runtime-endpoint"),
            "workspace": str(workspace),
            "protocol_version": RUNTIME_PROTOCOL_VERSION,
            "token": "local-test",
            "port": port,
        },
    ).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("port", [True, 0, -1, 65_536, None])
async def test_bad_runtime_endpoint_port_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: object
) -> None:
    path = tmp_path / ".yakbox/runtime/endpoint.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(_endpoint_fixture(tmp_path, port))
    exchange = AsyncMock(return_value={"running": True})
    monkeypatch.setattr("yakbox.local_runtime._send_endpoint", exchange)
    assert not (await local_runtime_status(tmp_path)).running
    exchange.assert_not_called()


@pytest.mark.asyncio
async def test_non_utf8_runtime_endpoint_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / ".yakbox/runtime/endpoint.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff")
    assert not (await local_runtime_status(tmp_path)).running
    assert not await stop_local_runtime(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response", [{"running": "false"}, {"running": True, "whisper_models": []}]
)
async def test_invalid_runtime_health_reply_reports_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: dict[str, object]
) -> None:
    path = tmp_path / ".yakbox/runtime/endpoint.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(_endpoint_fixture(tmp_path, 12345))
    monkeypatch.setattr(
        "yakbox.local_runtime._send_endpoint", AsyncMock(return_value=response)
    )
    assert not (await local_runtime_status(tmp_path)).running


@pytest.mark.parametrize("pid", [0, -1, 2**63])
def test_runtime_start_lock_with_invalid_pid_is_stale(tmp_path: Path, pid: int) -> None:
    lock = tmp_path / "starting.lock"
    lock.write_text(str(pid))
    assert _stale_start_lock(lock)


@pytest.mark.asyncio
async def test_runtime_startup_deadline_includes_the_inflight_health_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stalled(_workspace: Path) -> LocalRuntimeStatus:
        await asyncio.Future[None]()
        raise AssertionError

    monkeypatch.setattr("yakbox.local_runtime.local_runtime_status", stalled)
    with pytest.raises(BuildError, match="did not become healthy"):
        async with asyncio.timeout(0.5):
            await _wait_for_runtime(tmp_path, timeout_seconds=0.01)


@pytest.mark.asyncio
async def test_runtime_closes_listener_if_endpoint_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    socket = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 12345))
    listener = SimpleNamespace(sockets=[socket], close=Mock(), wait_closed=AsyncMock())
    monkeypatch.setattr(asyncio, "start_server", AsyncMock(return_value=listener))
    monkeypatch.setattr(
        "yakbox.local_runtime.atomic_write_json", Mock(side_effect=OSError("disk full"))
    )
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    with pytest.raises(OSError, match="disk full"):
        await server.serve()
    listener.close.assert_called_once()
    listener.wait_closed.assert_awaited_once()


@pytest.mark.asyncio
async def test_runtime_shutdown_keeps_another_servers_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".yakbox/runtime/endpoint.json"
    first = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    second = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    second.port = 12346
    socket = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 12345))
    listener = SimpleNamespace(sockets=[socket], close=Mock(), wait_closed=AsyncMock())
    monkeypatch.setattr(asyncio, "start_server", AsyncMock(return_value=listener))

    async def another_runtime_takes_over() -> None:
        second._publish_endpoint(path)
        first.stop_event.set()

    monkeypatch.setattr(
        first, "_wait_until_idle", another_runtime_takes_over, raising=False
    )
    async with asyncio.timeout(0.5):
        await first.serve()
    assert json.loads(path.read_bytes())["token"] == second.token


@pytest.mark.asyncio
async def test_runtime_disconnects_a_client_that_never_sends_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    reader = asyncio.StreamReader()
    writer = Mock(spec=asyncio.StreamWriter)
    monkeypatch.setattr("yakbox.local_runtime._CONNECT_TIMEOUT_SECONDS", 0.01)
    await asyncio.wait_for(server.handle(reader, writer), timeout=0.5)
    writer.close.assert_called_once()
    writer.wait_closed.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("activity", ["recent", "busy", "idle"])
async def test_runtime_idle_timer_rechecks_recent_activity_and_active_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activity: str
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "yakbox.local_runtime.time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions(idle_timeout_seconds=10))
    if activity == "busy":
        await server.operation_lock.acquire()
    closed: list[bool] = []

    async def wait_closed() -> None:
        pass

    async def start_server(*_arguments: object, **_options: object) -> object:
        return SimpleNamespace(
            sockets=[SimpleNamespace(getsockname=lambda: ("127.0.0.1", 12345))],
            close=lambda: closed.append(True),
            wait_closed=wait_closed,
        )

    waits: list[float] = []

    async def wait_for(
        awaitable: Coroutine[object, object, bool],
        *,
        timeout: float,  # noqa: ASYNC109 - matches the mocked asyncio.wait_for boundary
    ) -> bool:
        awaitable.close()
        waits.append(timeout)
        if len(waits) == 1:
            clock.now = 10.0
            if activity == "recent":
                server.last_activity = 9.0
            raise TimeoutError
        assert (tmp_path / ".yakbox/runtime/endpoint.json").is_file()
        server.stop_event.set()
        return True

    monkeypatch.setattr("yakbox.local_runtime.asyncio.start_server", start_server)
    monkeypatch.setattr("yakbox.local_runtime.asyncio.wait_for", wait_for)

    await server.serve()

    expected = [10] if activity == "idle" else [10, 10 if activity == "busy" else 9]
    assert waits == expected
    assert closed == [True]
    assert not (tmp_path / ".yakbox/runtime/endpoint.json").exists()


@pytest_asyncio.fixture
async def running_runtime(tmp_path: Path) -> AsyncIterator[_RuntimeServer]:
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions(idle_timeout_seconds=30))
    task = asyncio.create_task(server.serve())
    try:
        await _wait_for_runtime(tmp_path, timeout_seconds=5)
        yield server
    finally:
        server.stop_event.set()
        await asyncio.wait_for(task, timeout=5)


def _sized_payload(payload: dict[str, object], frame_bytes: int) -> dict[str, object]:
    payload = {**payload, "padding": ""}
    overhead = len(json.dumps(payload, ensure_ascii=False).encode()) + 1
    return {**payload, "padding": "x" * (frame_bytes - overhead)}


@pytest.mark.asyncio
async def test_runtime_synthesizes_132_chunks_above_default_stream_limit(
    running_runtime: _RuntimeServer,
) -> None:
    fake = FakeSpeechService()

    async def render_batch(
        items: tuple[tuple[SpeechSynthesisRequest, Path], ...], *, overwrite: bool
    ) -> tuple[SpeechArtifact, ...]:
        return tuple(
            [
                await fake.synthesize_to_file(request, path, overwrite=overwrite)
                for request, path in items
            ]
        )

    worker = Mock(
        wraps=fake,
        spec=["synthesize_to_file", "synthesize_many_to_files", "capabilities"],
    )
    worker.synthesize_many_to_files = AsyncMock(side_effect=render_batch)
    running_runtime.tts_services["cpu"] = worker
    service = PersistentLocalSpeechService(
        running_runtime.workspace,
        device="cpu",
        options=running_runtime.options,
        request_timeout_seconds=5,
    )
    requests = tuple(
        (
            SpeechSynthesisRequest(
                text=f"Chunk {index}. " + "A sentence. " * 60, voice="narrator"
            ),
            running_runtime.workspace / f"chunk-{index:03d}.wav",
        )
        for index in range(132)
    )

    artifacts = await service.synthesize_many_to_files(requests)

    assert tuple(artifact.path for artifact in artifacts) == tuple(
        destination for _, destination in requests
    )
    assert all(artifact.path.is_file() for artifact in artifacts)
    worker.synthesize_many_to_files.assert_awaited_once()
    call = worker.synthesize_many_to_files.await_args
    assert call is not None and len(call.args[0]) == len(requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame_bytes",
    [
        65_538,
        _MAXIMUM_MESSAGE_BYTES,
        _MAXIMUM_MESSAGE_BYTES + 1,
        _MAXIMUM_MESSAGE_BYTES + 2,
    ],
)
async def test_runtime_request_message_limit(
    running_runtime: _RuntimeServer, frame_bytes: int
) -> None:
    endpoint: dict[str, object] = {
        "port": running_runtime.port,
        "token": running_runtime.token,
    }
    request = _sized_payload(
        {
            "protocol_version": RUNTIME_PROTOCOL_VERSION,
            "token": running_runtime.token,
            "operation": "status",
        },
        frame_bytes,
    )
    if frame_bytes > _MAXIMUM_MESSAGE_BYTES:
        with pytest.raises(BuildError, match="runtime failed"):
            await _send_endpoint(endpoint, request, timeout_seconds=5)
    else:
        response = await _send_endpoint(endpoint, request, timeout_seconds=5)
        assert response["running"] is True
    healthy = await _send_endpoint(endpoint, {"operation": "status"}, timeout_seconds=5)
    assert healthy["running"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame_bytes",
    [
        65_538,
        _MAXIMUM_MESSAGE_BYTES,
        _MAXIMUM_MESSAGE_BYTES + 1,
        _MAXIMUM_MESSAGE_BYTES + 2,
    ],
)
async def test_runtime_response_message_limit(
    running_runtime: _RuntimeServer, monkeypatch: pytest.MonkeyPatch, frame_bytes: int
) -> None:
    response = _sized_payload(
        {"protocol_version": RUNTIME_PROTOCOL_VERSION, "ok": True}, frame_bytes
    )
    monkeypatch.setattr(running_runtime, "status", lambda: response)
    endpoint: dict[str, object] = {
        "port": running_runtime.port,
        "token": running_runtime.token,
    }
    if frame_bytes > _MAXIMUM_MESSAGE_BYTES:
        with pytest.raises(BuildError, match="no valid response"):
            await _send_endpoint(endpoint, {"operation": "status"}, timeout_seconds=5)
    else:
        result = await _send_endpoint(
            endpoint, {"operation": "status"}, timeout_seconds=5
        )
        assert result == response


@pytest.mark.asyncio
async def test_runtime_status_and_stop_are_authenticated_and_idempotent(
    running_runtime: _RuntimeServer,
) -> None:

    last_work = running_runtime.last_activity
    status = await local_runtime_status(running_runtime.workspace)
    assert running_runtime.last_activity == last_work
    assert status.running
    assert status.port == running_runtime.port
    assert "token" not in status.to_dict()
    assert await stop_local_runtime(running_runtime.workspace)
    assert running_runtime.stop_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["status", "stop", "synthesize_many"])
async def test_runtime_wrong_token_never_executes_an_operation(
    running_runtime: _RuntimeServer, operation: str
) -> None:
    endpoint: dict[str, object] = {
        "port": running_runtime.port,
        "token": "incorrect-token",
    }
    with pytest.raises(BuildError, match="runtime failed"):
        await _send_endpoint(endpoint, {"operation": operation}, timeout_seconds=2)
    assert not running_runtime.stop_event.is_set()
    assert not running_runtime.tts_services


@pytest.mark.asyncio
async def test_runtime_rejects_unknown_operations_and_incompatible_protocol(
    running_runtime: _RuntimeServer,
) -> None:
    endpoint: dict[str, object] = {
        "port": running_runtime.port,
        "token": running_runtime.token,
    }
    requests: list[dict[str, object]] = [
        {"operation": "unknown"},
        {"operation": "status", "protocol_version": 99},
    ]
    for request in requests:
        with pytest.raises(BuildError, match="runtime failed"):
            await _send_endpoint(endpoint, request, timeout_seconds=2)
    assert running_runtime.status()["running"]


@pytest.mark.asyncio
async def test_runtime_alignment_reuses_model_and_preserves_window_evidence(
    running_runtime: _RuntimeServer, monkeypatch: pytest.MonkeyPatch
) -> None:

    calls: list[tuple[float | None, float | None]] = []

    class Aligner:
        fingerprint = "test-aligner"

        async def align(
            self, _audio: Path, _text: str, *, language: str
        ) -> AlignmentResult:
            calls.append((None, None))
            return AlignmentResult(
                tokens=(AlignmentToken("Hello", 0.1, 0.3, 0.98),),
                speech_regions=(SpeechRegion(0.1, 0.3),),
                backend="test",
                model="fixture",
                fingerprint=self.fingerprint,
                language=language,
                transcript="Hello",
            )

        async def align_window(
            self,
            audio: Path,
            text: str,
            *,
            language: str,
            start_seconds: float,
            end_seconds: float,
        ) -> AlignmentResult:
            result = await self.align(audio, text, language=language)
            calls[-1] = (start_seconds, end_seconds)
            return result

    loads: list[str] = []

    def load(backend: str, **_options: object) -> Aligner:
        loads.append(backend)
        return Aligner()

    monkeypatch.setattr("yakbox.local_alignment.open_local_aligner", load)
    aligner = PersistentMlxWhisperAligner(
        running_runtime.workspace,
        model="fixture",
        revision="reviewed",
        timeout_seconds=2,
        prompted_timing=False,
        decode_consensus=False,
        prompt_sensitivity=False,
        maximum_consensus_timing_delta_ms=100,
        hallucination_silence_threshold=0.5,
        runtime_options=running_runtime.options,
    )
    assert aligner.fingerprint
    audio = running_runtime.workspace / "speech.wav"
    first = await aligner.align(audio, "Hello", language="en")
    second = await aligner.align_window(
        audio, "Hello", language="en", start_seconds=1, end_seconds=2
    )
    assert first == second
    assert first.transcript == "Hello"
    assert first.tokens[0].confidence == 0.98
    assert calls == [(None, None), (1, 2)]
    assert loads == ["mlx-whisper"]
    assert running_runtime.status()["whisper_models"] == 1


@pytest.mark.asyncio
async def test_runtime_enforces_memory_before_and_after_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    server = _RuntimeServer(tmp_path, LocalRuntimeOptions(maximum_memory_bytes=100))
    operation = AsyncMock(return_value={"items": []})
    monkeypatch.setattr(server, "_synthesize", operation)
    monkeypatch.setattr("yakbox.local_runtime.process_memory_bytes", lambda _pid: 101)
    with pytest.raises(BuildError, match="memory limit"):
        await server.execute({"operation": "synthesize_many"})
    operation.assert_not_called()
    assert server.stop_event.is_set()
    server.stop_event.clear()
    readings = iter([90, 101])
    monkeypatch.setattr(
        "yakbox.local_runtime.process_memory_bytes", lambda _pid: next(readings)
    )
    assert await server.execute({"operation": "synthesize_many"}) == {"items": []}
    operation.assert_awaited_once()
    assert server.stop_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("before_batch", [True, False])
async def test_memory_limited_request_waits_for_retirement_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before_batch: bool
) -> None:
    current = {"token": "retiring-runtime"}
    endpoints = Mock(side_effect=(current, current, None))
    monkeypatch.setattr("yakbox.local_runtime._read_endpoint", endpoints)
    response = {"items": [{"sha256": "completed"}], "retiring_for_memory": True}
    send = AsyncMock(
        side_effect=_RuntimeMemoryLimitError("memory limit") if before_batch else None,
        return_value=response,
    )
    monkeypatch.setattr("yakbox.local_runtime._send_endpoint", send)

    async def request() -> dict[str, object]:
        return await runtime_request(
            tmp_path,
            {"operation": "synthesize_many"},
            options=LocalRuntimeOptions(),
            timeout_seconds=1,
            ensure=False,
        )

    if before_batch:
        with pytest.raises(_RuntimeMemoryLimitError, match="memory limit"):
            await request()
    else:
        assert await request() == response
    assert endpoints.call_count == 3


@pytest.mark.asyncio
async def test_runtime_refuses_a_second_tts_device(tmp_path: Path) -> None:
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    server.tts_services["cpu"] = FakeSpeechService()
    with pytest.raises(ValidationError, match="one resident TTS device"):
        await server.execute({"operation": "synthesize_many", "device": "mps"})
    with pytest.raises(ValidationError, match="must not be empty"):
        await server.execute(
            {"operation": "synthesize_many", "device": "cpu", "items": []}
        )
    with pytest.raises(ValidationError, match="configuration is invalid"):
        await server.execute({"operation": "align"})


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_during_inference", [False, True])
async def test_runtime_control_plane_remains_responsive_during_child_inference(
    running_runtime: _RuntimeServer,
    monkeypatch: pytest.MonkeyPatch,
    stop_during_inference: bool,
) -> None:
    release = running_runtime.workspace / "release-inference"
    processes: list[asyncio.subprocess.Process] = []
    started = asyncio.Event()
    script = """
import json, pathlib, sys, time, wave
request = json.loads(sys.stdin.readline())
item = request["items"][0]
print(json.dumps({"protocol_version": 2, "event": "started", "index": 0}), flush=True)
while not pathlib.Path(sys.argv[1]).exists():
    time.sleep(0.01)
with wave.open(item["destination"], "wb") as writer:
    writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    writer.writeframes(b"\\0\\0" * 1600)
result = {
    "path": item["destination"], "backend": "chatterbox-local", "voice": "narrator",
    "output_format": "wav", "bytes_written": 3244, "sha256": "a" * 64,
    "sample_rate": 16000,
}
print(
    json.dumps({"protocol_version": 2, "event": "result", "index": 0, "item": result}),
    flush=True,
)
print(json.dumps({"protocol_version": 2, "event": "complete", "count": 1}), flush=True)
sys.stdin.readline()
"""

    async def start(service: IsolatedLocalSpeechService) -> asyncio.subprocess.Process:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            "-c",
            script,
            str(release),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        service._process = process
        processes.append(process)
        return process

    monkeypatch.setattr(IsolatedLocalSpeechService, "_ensure_worker", start)
    client = PersistentLocalSpeechService(
        running_runtime.workspace,
        device="cpu",
        options=running_runtime.options,
        request_timeout_seconds=20,
    )
    task = asyncio.create_task(
        client.synthesize_to_file(
            SpeechSynthesisRequest("A line.", "narrator"),
            running_runtime.workspace / "speech.wav",
        )
    )

    def log(_service: IsolatedLocalSpeechService, message: str) -> None:
        if message.startswith("worker_item_started"):
            started.set()

    monkeypatch.setattr(IsolatedLocalSpeechService, "_log", log)
    try:
        async with asyncio.timeout(10):
            await started.wait()
            status = await local_runtime_status(running_runtime.workspace)
            assert status.running and not task.done()
            assert len(processes) == 1
            if stop_during_inference:
                assert await stop_local_runtime(running_runtime.workspace)
                with pytest.raises(BuildError):
                    await task
            else:
                release.touch()
                assert (await task).path.is_file()
                assert running_runtime.status()["tts_model_loaded"] is True
    finally:
        release.touch()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_runtime_starts_under_lock_and_cleans_lock_after_spawn_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    stopped = LocalRuntimeStatus(running=False)
    ready = LocalRuntimeStatus(running=True, pid=123)
    monkeypatch.setattr(
        "yakbox.local_runtime.local_runtime_status", AsyncMock(return_value=stopped)
    )
    wait = AsyncMock(return_value=ready)
    monkeypatch.setattr("yakbox.local_runtime._wait_for_runtime", wait)
    spawn = Mock()
    monkeypatch.setattr("yakbox.local_runtime.subprocess.Popen", spawn)
    assert (
        await ensure_local_runtime(
            tmp_path, options=LocalRuntimeOptions(maximum_memory_bytes=100)
        )
        == ready
    )
    arguments = spawn.call_args.args[0]
    assert arguments[-2:] == ["--maximum-memory-bytes", "100"]
    assert spawn.call_args.kwargs["start_new_session"] is True
    assert not (tmp_path / ".yakbox/runtime/starting.lock").exists()
    spawn.side_effect = OSError("spawn failed")
    with pytest.raises(OSError, match="spawn failed"):
        await ensure_local_runtime(tmp_path)
    assert not (tmp_path / ".yakbox/runtime/starting.lock").exists()


@pytest.mark.asyncio
async def test_runtime_recovers_stale_start_lock_but_respects_an_active_starter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    lock = tmp_path / ".yakbox/runtime/starting.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("broken-pid")
    ready = LocalRuntimeStatus(running=True)
    monkeypatch.setattr(
        "yakbox.local_runtime.local_runtime_status",
        AsyncMock(return_value=LocalRuntimeStatus(running=False)),
    )
    wait = AsyncMock(side_effect=[BuildError("starter timed out"), ready])
    monkeypatch.setattr("yakbox.local_runtime._wait_for_runtime", wait)
    spawn = Mock()
    monkeypatch.setattr("yakbox.local_runtime.subprocess.Popen", spawn)
    assert await ensure_local_runtime(tmp_path) == ready
    assert spawn.call_count == 1
    lock.write_text(str(os.getpid()))
    wait.side_effect = BuildError("starter still active")
    with pytest.raises(BuildError, match="starter still active"):
        await ensure_local_runtime(tmp_path)
    assert lock.exists()
    assert spawn.call_count == 1


@pytest.mark.asyncio
async def test_missing_runtime_endpoint_cannot_be_used_without_ensure(
    tmp_path: Path,
) -> None:

    assert not (await local_runtime_status(tmp_path)).running
    assert not await stop_local_runtime(tmp_path)
    with pytest.raises(BuildError, match="no endpoint"):
        await runtime_request(
            tmp_path,
            {"operation": "status"},
            options=LocalRuntimeOptions(),
            timeout_seconds=1,
            ensure=False,
        )


@pytest.mark.parametrize("value", [None, [], {"output_format": "unknown"}])
def test_runtime_rejects_malformed_synthesis_results(value: object) -> None:

    with pytest.raises(BuildError, match="invalid"):
        _artifact_from_runtime(value)


def test_memory_budget_and_status_include_the_live_synthesis_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions(maximum_memory_bytes=100))
    worker = Mock(spec=IsolatedLocalSpeechService)
    worker.worker_pid = 1234
    worker.conditioning_cache_entries = 0
    server.tts_services["mps"] = worker
    usage = {os.getpid(): 20, 1234: 90}
    monkeypatch.setattr("yakbox.local_runtime.process_memory_bytes", usage.get)
    assert server.status()["memory_usage_bytes"] == 110
    assert server._memory_limit_exceeded()
    usage[1234] = 30
    assert server.status()["memory_usage_bytes"] == 50
    assert not server._memory_limit_exceeded()
    del usage[1234]
    assert server.status()["memory_usage_bytes"] is None


def test_runtime_entry_point_applies_daemon_resource_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[_RuntimeServer] = []

    async def serve(server: _RuntimeServer) -> None:
        seen.append(server)

    monkeypatch.setattr(_RuntimeServer, "serve", serve)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runtime",
            "serve",
            "--workspace",
            str(tmp_path),
            "--idle-timeout",
            "2.5",
            "--conditioning-cache-size",
            "2",
            "--maximum-memory-bytes",
            "1234",
        ],
    )
    local_runtime.main()
    assert len(seen) == 1 and seen[0].workspace == tmp_path
    assert seen[0].options == LocalRuntimeOptions(2.5, 2, 1234)
    with pytest.raises(ValidationError, match="memory limit"):
        LocalRuntimeOptions(maximum_memory_bytes=0)


@pytest.mark.asyncio
async def test_runtime_client_rejects_incomplete_service_replies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exchange = AsyncMock(return_value={"items": None, "alignment": None})
    monkeypatch.setattr("yakbox.local_runtime.runtime_request", exchange)
    service = PersistentLocalSpeechService(
        tmp_path, device="cpu", options=LocalRuntimeOptions(), request_timeout_seconds=2
    )
    assert await service.synthesize_many_to_files(()) == ()
    exchange.assert_not_awaited()
    with pytest.raises(BuildError, match="invalid synthesis batch"):
        await service.synthesize_to_file(
            SpeechSynthesisRequest("hi", "voice"), tmp_path / "out.wav"
        )
    aligner = PersistentMlxWhisperAligner(
        tmp_path,
        model="test",
        revision=None,
        timeout_seconds=2,
        prompted_timing=False,
        decode_consensus=False,
        prompt_sensitivity=False,
        maximum_consensus_timing_delta_ms=180,
        hallucination_silence_threshold=0.8,
        runtime_options=LocalRuntimeOptions(),
    )
    with pytest.raises(BuildError, match="invalid alignment evidence"):
        await aligner.align(tmp_path / "audio.wav", "hi", language="en")


@pytest.mark.asyncio
async def test_runtime_parses_synthesis_options_and_falls_back_to_single_item_service(
    tmp_path: Path,
) -> None:
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    server.tts_services["cpu"] = FakeSpeechService()
    item = {
        "text": "Hi.",
        "voice": "one",
        "destination": str(tmp_path / "one.wav"),
        "chatterbox": {"seed": 23},
    }
    output = await server.execute({"operation": "synthesize_many", "items": [item]})
    assert output["items"] and (tmp_path / "one.wav").read_bytes().startswith(b"RIFF")
    for invalid, detail in [
        (None, "synthesis item"),
        ({**item, "chatterbox": 1}, "Chatterbox options"),
    ]:
        with pytest.raises(ValidationError, match=detail):
            await server.execute({"operation": "synthesize_many", "items": [invalid]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retiring", "message"), [(True, "runtime_memory_limit"), (False, "BuildError")]
)
async def test_stopping_runtime_refuses_new_inference(
    tmp_path: Path, retiring: bool, message: str
) -> None:
    server = _RuntimeServer(tmp_path, LocalRuntimeOptions())
    server.stop_event.set()
    server.retiring_for_memory = retiring
    reader = asyncio.StreamReader()
    reader.feed_data(
        json.dumps(
            {
                "protocol_version": RUNTIME_PROTOCOL_VERSION,
                "token": server.token,
                "operation": "synthesize_many",
            }
        ).encode()
        + b"\n"
    )
    writer = Mock()
    writer.drain = AsyncMock()
    writer.wait_closed = AsyncMock()
    await server.handle(reader, writer)
    response = json.loads(writer.write.call_args.args[0])
    assert not response["ok"] and message in str(response)
    assert not server.tts_services


@pytest.mark.parametrize(
    "code",
    [
        "runtime_memory_limit",
        "synthesis_memory_exhausted",
        "synthesis_worker_interrupted",
    ],
)
def test_runtime_client_preserves_retryable_memory_failure_codes(code: str) -> None:
    assert _runtime_error({"error_code": code}).code == code
