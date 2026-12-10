from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest

from yakbox.errors import BuildError, ValidationError
from yakbox.local_runtime import _artifact_from_runtime
from yakbox.speech import workers
from yakbox.speech.accelerator import AcceleratorLease
from yakbox.speech.artifact_codec import encode_artifact
from yakbox.speech.models import AudioFormat, SpeechArtifact, SpeechSynthesisRequest
from yakbox.speech.workers import (
    WORKER_PROTOCOL_VERSION,
    IsolatedLocalSpeechService,
    LocalWorkerRequest,
    _artifact_from_result,
    _read_request,
    _remove_stale_part_files,
)


@pytest.mark.asyncio
async def test_worker_rejects_mp3_before_starting_an_entire_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = IsolatedLocalSpeechService()
    destination = tmp_path / "not-created"
    start = AsyncMock()
    monkeypatch.setattr(service, "_ensure_worker", start)
    requests = (
        (SpeechSynthesisRequest("Hi.", "narrator"), destination / "first.wav"),
        (
            SpeechSynthesisRequest("Hi.", "narrator", output_format=AudioFormat.MP3),
            destination / "second.mp3",
        ),
    )
    with pytest.raises(ValidationError, match="writes WAV"):
        await service.synthesize_many_to_files(requests)
    start.assert_not_called()
    assert not destination.exists()


class _SilentProcess:
    pid = 1234

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.finished = asyncio.Event()
        self.terminated = False
        self.killed = False
        self.stdin = _Writer(self)
        self.stdout = _Reader()
        self.stderr = _Reader(eof=True)

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15
        self.finished.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self.finished.set()

    async def wait(self) -> int:
        await self.finished.wait()
        return self.returncode or 0


class _TerminatedProcess:
    pid = 5678
    returncode: int | None = None

    def __init__(self) -> None:
        self.stdin = _Writer(self)
        self.stdout = _Reader(eof=True)
        self.stderr = _Reader(b"private manuscript excerpt", eof=True)

    async def wait(self) -> int:
        return self.returncode or 0

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


class _Reader:
    def __init__(self, content: bytes = b"", *, eof: bool = False) -> None:
        self.content = content
        self.eof = eof
        self.released = asyncio.Event()
        self.reading = asyncio.Event()
        self.finished = asyncio.Event()

    async def readline(self) -> bytes:
        if self.eof:
            return b""
        self.reading.set()
        try:
            await self.released.wait()
            return self.content
        finally:
            self.finished.set()

    async def read(self, _size: int = -1) -> bytes:
        content, self.content = self.content, b""
        return content


class _SequenceReader:
    def __init__(self, messages: list[dict[str, object]]) -> None:
        self.lines = [f"{json.dumps(message)}\n".encode() for message in messages]

    async def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""


class _Writer:
    def __init__(self, process: _SilentProcess | _TerminatedProcess) -> None:
        self.process = process
        self.payloads: list[bytes] = []
        self.written = asyncio.Event()

    def write(self, payload: bytes) -> None:
        self.payloads.append(payload)
        self.written.set()
        if b'"operation":"shutdown"' in payload:
            self.process.returncode = 0
            if isinstance(self.process, _SilentProcess):
                self.process.finished.set()

    async def drain(self) -> None:
        return


@pytest.mark.asyncio
async def test_silent_worker_emits_heartbeats_and_is_terminated_at_budget(
    tmp_path: Path,
) -> None:
    log = tmp_path / "worker.log"
    service = IsolatedLocalSpeechService(
        timeout_seconds=0.03,
        heartbeat_seconds=0.005,
        log_path=log,
    )
    process = _SilentProcess()
    service._process = cast(asyncio.subprocess.Process, process)

    with pytest.raises(BuildError, match="exceeded"):
        await service._read_response(
            cast(asyncio.subprocess.Process, process),
        )

    assert process.terminated
    content = log.read_text(encoding="utf-8")
    assert "worker_heartbeat" in content
    assert "worker_timed_out" in content


def test_worker_request_validates_resources_and_typed_controls(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="thread budget"):
        IsolatedLocalSpeechService(threads_per_process=0)

    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "operation": "synthesize_many",
                "device": "cpu",
                "items": [
                    {
                        "text": "Hi.",
                        "voice": "narrator",
                        "destination": str(tmp_path / "out.wav"),
                        "sample_rate": None,
                        "reference_audio": None,
                        "chatterbox": {
                            "cfg_weight": 0.3,
                            "exaggeration": 0.6,
                            "seed": 7,
                        },
                    }
                ],
                "overwrite": False,
            }
        ),
        encoding="utf-8",
    )

    parsed = _read_request(request)
    assert parsed.device == "cpu"
    item = parsed.items[0]
    assert item.chatterbox is not None
    assert item.chatterbox.cfg_weight == 0.3
    assert item.chatterbox.exaggeration == 0.6
    assert item.chatterbox.seed == 7


@pytest.mark.asyncio
async def test_local_worker_process_is_reused_until_service_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _SilentProcess()
    starts = 0

    async def create_process(*_args: object, **_kwargs: object) -> _SilentProcess:
        nonlocal starts
        starts += 1
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    service = IsolatedLocalSpeechService(timeout_seconds=30)

    first = await service._ensure_worker()
    second = await service._ensure_worker()
    await service.aclose()

    assert first is second
    assert starts == 1
    assert process.returncode == 0
    assert process.stdin.payloads[-1] == b'{"operation":"shutdown"}\n'


@pytest.mark.asyncio
async def test_local_accelerator_synthesis_holds_shared_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = AcceleratorLease()
    service = IsolatedLocalSpeechService(device="mps", accelerator_lease=lease)
    observed_owner: str | None = None

    async def run_with_lease(
        _request: LocalWorkerRequest,
    ) -> tuple[dict[str, object], ...]:
        nonlocal observed_owner
        observed_owner = lease.owner
        return ()

    monkeypatch.setattr(service, "_run_worker_with_lease", run_with_lease)
    request = LocalWorkerRequest(1, "synthesize_many", "mps", (), False)

    assert await service._run_worker(request) == ()
    assert observed_owner == "tts:chatterbox"
    assert lease.owner is None


@pytest.mark.asyncio
async def test_worker_batch_protocol_streams_hundreds_of_bounded_results() -> None:
    count = 300
    messages: list[dict[str, object]] = [
        {
            "protocol_version": WORKER_PROTOCOL_VERSION,
            "event": "result",
            "index": index,
            "item": {"path": f"chunk-{index}.wav"},
        }
        for index in range(count)
    ]
    messages.append(
        {
            "protocol_version": WORKER_PROTOCOL_VERSION,
            "event": "complete",
            "count": count,
        }
    )
    process = cast(
        asyncio.subprocess.Process,
        SimpleNamespace(pid=1234, stdout=_SequenceReader(messages)),
    )
    service = IsolatedLocalSpeechService(timeout_seconds=1)

    results = await service._read_batch_responses(process, count)

    assert len(results) == count


def test_worker_cleanup_removes_old_and_format_preserving_parts(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "speech.wav"
    old = tmp_path / ".speech.wav.123.old.part"
    current = tmp_path / ".speech.wav.123.new.part.wav"
    other_writer = tmp_path / ".speech.wav.456.live.part.wav"
    other_writer.write_bytes(b"live")
    old.write_bytes(b"partial")
    current.write_bytes(b"partial")

    _remove_stale_part_files(destination, 123)
    assert other_writer.read_bytes() == b"live"

    assert not old.exists()
    assert not current.exists()


@pytest.mark.asyncio
async def test_cancelled_worker_request_cleans_child_partial_files(
    tmp_path: Path,
) -> None:
    process = _SilentProcess()
    service = IsolatedLocalSpeechService(timeout_seconds=30)
    service._process = cast(asyncio.subprocess.Process, process)
    destination = tmp_path / "speech.wav"
    task = asyncio.create_task(
        service.synthesize_to_file(
            SpeechSynthesisRequest(text="Hi.", voice="narrator"), destination
        )
    )
    await process.stdin.written.wait()
    await process.stdout.reading.wait()
    partial = tmp_path / f".speech.wav.{process.pid}.child.part.wav"
    partial.write_bytes(b"partial")

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not partial.exists()
    assert process.terminated
    assert process.stdout.finished.is_set()


@pytest.mark.asyncio
async def test_queued_worker_request_leaves_active_part_until_it_gets_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = IsolatedLocalSpeechService()
    partial = tmp_path / ".speech.wav.active.part.wav"
    partial.write_bytes(b"active")
    queued = asyncio.Event()
    real_run = service._run_worker

    async def notify(request: LocalWorkerRequest) -> tuple[dict[str, object], ...]:
        queued.set()
        return await real_run(request)

    monkeypatch.setattr(service, "_run_worker", notify)
    async with service._request_lock:
        task = asyncio.create_task(
            service.synthesize_to_file(
                SpeechSynthesisRequest(text="Hi.", voice="narrator"),
                tmp_path / "speech.wav",
            )
        )
        await queued.wait()
        assert partial.read_bytes() == b"active"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_worker_part_cleanup_treats_destination_metacharacters_literally(
    tmp_path: Path,
) -> None:
    owned = tmp_path / ".audio[1].wav.123.old.part.wav"
    unrelated = tmp_path / ".audio1.wav.123.old.part.wav"
    for partial in (owned, unrelated):
        partial.write_bytes(b"partial")

    _remove_stale_part_files(tmp_path / "audio[1].wav", 123)

    assert not owned.exists()
    assert unrelated.exists()


@pytest.mark.parametrize(
    "timeout,heartbeat", [(float("nan"), 1.0), (1.0, float("inf"))]
)
def test_worker_rejects_nonfinite_time_budgets(
    timeout: float, heartbeat: float
) -> None:
    with pytest.raises(ValidationError, match="finite and positive"):
        IsolatedLocalSpeechService(timeout_seconds=timeout, heartbeat_seconds=heartbeat)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frames",
    [
        [{"event": "result", "index": 1, "item": {}}],
        [{"event": "result", "index": 0, "item": {}}] * 2,
        [{"event": "started", "index": 0}] * 2,
        [
            {"event": "result", "index": 0, "item": {}},
            {"event": "complete", "count": 2},
        ],
        [{"event": "complete", "count": 1, "protocol_version": 0}],
    ],
)
@pytest.mark.asyncio
async def test_desynchronized_protocol_discards_worker(
    tmp_path: Path, frames: list[dict[str, object]]
) -> None:
    service = IsolatedLocalSpeechService()
    process = _SilentProcess()
    process.stdout = cast(
        _Reader,
        _SequenceReader(
            [{"protocol_version": WORKER_PROTOCOL_VERSION, **frame} for frame in frames]
        ),
    )
    service._process = cast(asyncio.subprocess.Process, process)
    service.resident_memory_bytes = 1024
    request = SpeechSynthesisRequest(text="Hi.", voice="narrator")
    with pytest.raises(BuildError, match="protocol response"):
        await service.synthesize_to_file(request, tmp_path / "out.wav")

    assert process.terminated
    assert service._process is None
    assert service.resident_memory_bytes is None


@pytest.mark.asyncio
async def test_cancelling_shutdown_still_reaps_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _SilentProcess()
    blocked = asyncio.Event()

    async def drain() -> None:
        blocked.set()
        await asyncio.Future[None]()

    monkeypatch.setattr(process.stdin, "write", lambda _data: None)
    monkeypatch.setattr(process.stdin, "drain", drain)
    service = IsolatedLocalSpeechService()
    service._process = cast(asyncio.subprocess.Process, process)
    service.resident_memory_bytes = 1024

    task = asyncio.create_task(service.aclose())
    await blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.terminated
    assert service.resident_memory_bytes is None


@pytest.mark.asyncio
async def test_terminated_worker_is_reported_and_protocol_files_are_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def create_process(*_args: object, **kwargs: object) -> _TerminatedProcess:
        assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
        return _TerminatedProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    service = IsolatedLocalSpeechService(
        timeout_seconds=30, log_path=tmp_path / "worker.log"
    )

    with pytest.raises(BuildError, match="worker stopped unexpectedly") as failure:
        await service.synthesize_to_file(
            SpeechSynthesisRequest(text="Hi.", voice="narrator"),
            tmp_path / "never.wav",
        )

    assert "private manuscript excerpt" not in str(failure.value)
    assert "private manuscript excerpt" not in (tmp_path / "worker.log").read_text()
    assert not (tmp_path / "never.wav").exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sample_rate", True),
        ("duration_seconds", float("nan")),
        ("sha256", "bad"),
        ("bytes_written", "1"),
        ("voice", ""),
    ],
)
def test_synthesis_transports_reject_same_invalid_fields(
    tmp_path: Path, key: str, value: object
) -> None:
    artifact = SpeechArtifact(
        path=tmp_path / "part.wav",
        backend="fake",
        voice="narrator",
        output_format=AudioFormat.WAV,
        bytes_written=100,
        sha256="a" * 64,
        duration_seconds=1.0,
        sample_rate=16000,
    )
    payload = encode_artifact(artifact)
    for decode in (_artifact_from_runtime, _artifact_from_result):
        assert decode(payload) == artifact
        with pytest.raises(BuildError, match=key):
            decode({**payload, key: value})


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("{", "Invalid local worker request"),
        ("[]", "Unsupported local worker request"),
        ('{"schema_version":2}', "Unsupported local worker request"),
        (
            '{"schema_version":1,"operation":"other"}',
            "Unsupported local worker operation",
        ),
        (
            '{"schema_version":1,"operation":"synthesize_many","items":[]}',
            "requires synthesis items",
        ),
    ],
)
def test_unusable_file_requests_are_rejected_by_worker_entry_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str, message: str
) -> None:
    path = tmp_path / "request.json"
    path.write_text(raw)
    result = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["worker", str(path), str(result)])
    with pytest.raises(SystemExit, match=message):
        workers.main()
    assert not result.exists()


@pytest.mark.parametrize(
    ("item", "message"),
    [
        (False, "synthesis item"),
        ({"voice": 3}, "fields are invalid"),
        (
            {"voice": "a", "text": "hi", "destination": "a.wav", "chatterbox": 1},
            "options are invalid",
        ),
    ],
)
def test_worker_request_validates_every_synthesis_item(
    tmp_path: Path, item: object, message: str
) -> None:
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {"schema_version": 1, "operation": "synthesize_many", "items": [item]}
        )
    )
    with pytest.raises(ValidationError, match=message):
        _read_request(path)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (b"\xff", "Invalid local worker"),
        (b"[]", "Invalid local worker"),
        (b'{"protocol_version":-1}', "Unsupported local worker"),
        (b"", "killed"),
    ],
)
@pytest.mark.asyncio
async def test_worker_output_rejects_incomplete_or_corrupt_frames(
    line: bytes, message: str
) -> None:
    process = _SilentProcess()
    process.stdout.content = line
    process.returncode = -9
    process.stdout.released.set()
    with pytest.raises(BuildError, match=message):
        await IsolatedLocalSpeechService()._read_response(
            cast(asyncio.subprocess.Process, process)
        )


@pytest.mark.parametrize(
    ("frame", "message", "keep_worker"),
    [
        (
            {"event": "result", "index": 0, "item": 42},
            "Invalid local worker item",
            False,
        ),
        (
            {"event": "error", "error_code": "synthesis_memory_exhausted"},
            "out of memory",
            False,
        ),
        ({"event": "error", "error": "test failure"}, "test failure", True),
    ],
)
@pytest.mark.asyncio
async def test_failed_synthesis_cleans_only_its_worker_partial(
    tmp_path: Path,
    frame: dict[str, object],
    message: str,
    keep_worker: bool,
) -> None:
    process = _SilentProcess()
    process.stdout.content = json.dumps(
        {"protocol_version": WORKER_PROTOCOL_VERSION, **frame}
    ).encode()
    process.stdout.released.set()
    service = IsolatedLocalSpeechService()
    service._process = cast(asyncio.subprocess.Process, process)
    dest = tmp_path / "out.wav"
    partial = tmp_path / f".{dest.name}.{process.pid}.first.part.wav"
    partial.touch()
    other = tmp_path / f".{dest.name}.9999.other.part.wav"
    other.touch()
    with pytest.raises(BuildError, match=message):
        await service.synthesize_to_file(SpeechSynthesisRequest("Hi.", "a"), dest)
    assert not partial.exists()
    assert other.exists()
    assert (service.worker_pid == process.pid) == keep_worker


@pytest.mark.parametrize(
    "failure", [TimeoutError, BrokenPipeError, asyncio.CancelledError]
)
@pytest.mark.asyncio
async def test_interrupted_worker_send_discards_process_and_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    process = _SilentProcess()
    monkeypatch.setattr(process.stdin, "drain", AsyncMock(side_effect=failure))
    service = IsolatedLocalSpeechService()
    service._process = cast(asyncio.subprocess.Process, process)
    dest = tmp_path / "out.wav"
    partial = tmp_path / f".{dest.name}.{process.pid}.writing.part"
    partial.touch()
    expected = (
        asyncio.CancelledError if failure is asyncio.CancelledError else BuildError
    )
    with pytest.raises(expected):
        await service.synthesize_to_file(SpeechSynthesisRequest("Hi.", "a"), dest)
    assert process.terminated and service.worker_pid is None
    assert not partial.exists()


@pytest.mark.asyncio
async def test_worker_empty_batch_stays_idle_and_incomplete_result_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = IsolatedLocalSpeechService()
    run = AsyncMock(return_value=())
    monkeypatch.setattr(service, "_run_worker", run)
    assert await service.synthesize_many_to_files(()) == ()
    run.assert_not_awaited()
    with pytest.raises(BuildError, match="wrong result count"):
        await service.synthesize_to_file(
            SpeechSynthesisRequest("hi", "a"), tmp_path / "out.wav"
        )


def test_worker_launch_options_and_server_input_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError, match="cache size"):
        IsolatedLocalSpeechService(conditioning_cache_size=0)
    monkeypatch.setattr(sys, "argv", ["worker"])
    with pytest.raises(SystemExit, match="usage"):
        workers.main()
    monkeypatch.setattr(sys, "argv", ["worker", "--serve", "cpu"])
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO()))
    workers.main()
