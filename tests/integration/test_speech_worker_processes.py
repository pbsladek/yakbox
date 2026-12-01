from __future__ import annotations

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

from yakbox.errors import WorkerProtocolError
from yakbox.speech.analysis_models import AudioSpan
from yakbox.speech.analysis_protocol import (
    RecognitionWorkerRequest,
    StatusWorkerRequest,
    WorkerSuccess,
)
from yakbox.speech.analysis_runtime import (
    BUILT_IN_WORKERS,
    IsolatedAnalysisWorker,
)


@pytest.mark.asyncio
async def test_worker_family_processes_are_independent(tmp_path: Path) -> None:
    def worker(family: str) -> IsolatedAnalysisWorker:
        return IsolatedAnalysisWorker(
            BUILT_IN_WORKERS[family],
            audio_root=tmp_path / "audio",
            model_root=tmp_path / "models",
            calibration_fingerprint=SHA_A,
            worker_artifact_digest=SHA_B,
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

        await whisper.cancel("active-whisper-request")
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
