from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.support.speech_analysis import (
    SHA_A,
    SHA_B,
    SHA_C,
)

from yakbox._files import sha256_file
from yakbox.errors import WorkerProtocolError
from yakbox.speech.analysis_models import AudioSpan
from yakbox.speech.analysis_protocol import (
    RecognitionWorkerRequest,
    StatusWorkerRequest,
    WorkerErrorCode,
    WorkerFailure,
    WorkerSuccess,
)
from yakbox.speech.analysis_runtime import (
    BUILT_IN_WORKERS,
    IsolatedAnalysisWorker,
)


async def _wait_for_child(ready: Path) -> None:
    event = asyncio.Event()
    loop = asyncio.get_running_loop()
    with os.fdopen(os.open(ready, os.O_RDONLY | os.O_NONBLOCK), "rb") as pipe:
        loop.add_reader(pipe.fileno(), event.set)
        try:
            await event.wait()
            assert pipe.read(1) == b"1"
        finally:
            loop.remove_reader(pipe.fileno())


@pytest.mark.asyncio
async def test_worker_family_processes_are_independent(tmp_path: Path) -> None:
    artifact = tmp_path / "blocking_worker.py"
    artifact.write_text("""
import asyncio
from yakbox.speech.analysis_worker import AnalysisWorkerApplication, main

async def block(self, request):
    (self.audio_root / request.request_id).write_bytes(b"1")
    await asyncio.Event().wait()

AnalysisWorkerApplication._handle_inference = block
raise SystemExit(main())
""")

    def worker(family: str) -> IsolatedAnalysisWorker:
        return IsolatedAnalysisWorker(
            BUILT_IN_WORKERS[family],
            audio_root=tmp_path / "audio",
            model_root=tmp_path / "models",
            calibration_fingerprint=SHA_A,
            worker_artifact_path=artifact if family == "whisper" else None,
            worker_artifact_digest=sha256_file(artifact)
            if family == "whisper"
            else SHA_B,
            lock_digest=SHA_C,
            python_executable=Path(sys.executable),
            environment=os.environ,
        )

    whisper = worker("whisper")
    parakeet = worker("parakeet")
    try:
        whisper_status = await whisper.request(
            StatusWorkerRequest("status-whisper"), timeout_seconds=10
        )
        parakeet_status = await parakeet.request(
            StatusWorkerRequest("status-parakeet"), timeout_seconds=10
        )
        assert isinstance(whisper_status, WorkerSuccess)
        assert isinstance(parakeet_status, WorkerSuccess)
        parakeet_pid = parakeet.pid

        request = RecognitionWorkerRequest(
            "active-whisper-request",
            whisper.definition.engines[0],
            SHA_B,
            "window.wav",
            SHA_A,
            "en",
            AudioSpan(SHA_A, 0, 1, 16_000),
        )
        ready = whisper.audio_root / request.request_id
        os.mkfifo(ready, 0o600)
        async with asyncio.TaskGroup() as tasks:
            active = tasks.create_task(
                whisper.request(request, timeout_seconds=15, restart_once=False)
            )
            async with asyncio.timeout(10):
                await _wait_for_child(ready)
                pid = whisper.pid
                assert pid is not None and pid != parakeet_pid
                cancelled = await whisper.cancel(request.request_id)
                assert cancelled.code == WorkerErrorCode.CANCELLED
                result = await active
                assert isinstance(result, WorkerFailure)
                assert (result.request_id, result.code) == (
                    request.request_id,
                    cancelled.code,
                )
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
        still_ready = await parakeet.request(
            StatusWorkerRequest("status-parakeet-again"), timeout_seconds=10
        )
        assert isinstance(still_ready, WorkerSuccess)
        assert parakeet.pid == parakeet_pid

        with pytest.raises(WorkerProtocolError, match="outside worker family"):
            await whisper.request(
                RecognitionWorkerRequest(
                    "wrong-family",
                    "qwen",
                    SHA_B,
                    "window.wav",
                    SHA_A,
                    "en",
                    AudioSpan(SHA_A, 0, 1, 16_000),
                ),
                timeout_seconds=10,
            )
    finally:
        await whisper.close()
        await parakeet.close()


def test_worker_process_audit_guard_blocks_network_but_preserves_local_ipc() -> None:
    script = """
import socket
from yakbox.speech.analysis_worker import _install_offline_audit_guard

_install_offline_audit_guard()
left, right = socket.socketpair()
left.close()
right.close()
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
except PermissionError:
    print("offline")
else:
    raise SystemExit("internet socket unexpectedly allowed")
"""

    completed = subprocess.run(  # noqa: S603 - fixed interpreter and test script
        [sys.executable, "-I", "-c", script],
        check=False,
        capture_output=True,
        timeout=10,
    )

    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    assert completed.stdout == b"offline\n"


def test_importing_yakbox_does_not_import_model_runtimes() -> None:
    script = """
import json
import sys
import yakbox
import yakbox.speech.analysis_adapters
print(json.dumps(sorted(name for name in sys.modules if name.split('.')[0] in {
    'mlx', 'mlx_audio', 'mlx_whisper', 'parakeet_mlx', 'transformers'
})))
"""
    completed = subprocess.run(  # noqa: S603 - fixed current-interpreter argv
        [sys.executable, "-I", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(completed.stdout) == []
