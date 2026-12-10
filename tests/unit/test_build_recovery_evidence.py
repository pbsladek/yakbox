from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

import yakbox.audiobook.memory_budget as memory
import yakbox.audiobook.release_storage as storage
from yakbox._files import sha256_file
from yakbox.audiobook.journal import RunJournal, target_lock, target_locked
from yakbox.audiobook.time_estimate import TimedWork, estimate_build_time
from yakbox.contracts import runtime_metadata
from yakbox.errors import ArtifactError, BuildError


@pytest.mark.parametrize(
    ("report", "percent"),
    [
        ("MemTotal: 8192 kB\nMemAvailable: 2048 kB\n", 25),
        ("MemTotal: 0 kB\nMemAvailable: 1 kB\n", None),
        ("MemTotal: 100 kB\nMemFree: 100 kB\n", None),
    ],
)
def test_linux_budget_uses_available_and_total_memory(
    monkeypatch: pytest.MonkeyPatch, report: str, percent: int | None
) -> None:
    def meminfo(path: Path) -> str:
        assert path == Path("/proc/meminfo")
        return report

    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", meminfo)
    assert memory.available_memory_percent() == percent


@pytest.mark.parametrize(
    ("status", "text", "percent"),
    [
        (0, "System-wide memory free percentage: 18%", 18),
        (1, "memory free percentage: 80%", None),
        (0, "unavailable", None),
    ],
)
def test_macos_budget_requires_successful_pressure_measurement(
    monkeypatch: pytest.MonkeyPatch, status: int, text: str, percent: int | None
) -> None:
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(
        memory,
        "run_command",
        lambda command, **_: subprocess.CompletedProcess(command, status, text, ""),
    )
    assert memory.available_memory_percent() == percent


@pytest.mark.parametrize(
    "failure", [OSError(), subprocess.TimeoutExpired("memory_pressure", 2)]
)
def test_memory_probe_failure_falls_back_to_unknown(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory, "run_command", fail)
    assert memory.available_memory_percent() is None


@pytest.mark.parametrize(
    "content", [b"unknown", b"\xff", pytest.param(None, id="current-process")]
)
def test_active_or_unreadable_legacy_pid_marker_prevents_build(
    tmp_path: Path, content: bytes | None
) -> None:
    marker = tmp_path / "locks/default.lock"
    marker.parent.mkdir()
    if content is None:
        content = f"pid={os.getpid()}".encode()
    marker.write_bytes(content)
    assert target_locked(tmp_path, "default")
    with (
        pytest.raises(BuildError, match="already locked"),
        target_lock(tmp_path, "default"),
    ):
        pytest.fail("started with a prior owner")
    assert marker.read_bytes() == content


def test_legacy_marker_of_retired_process_can_be_recovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "locks/default.lock"
    marker.parent.mkdir()
    marker.write_text("pid=123")

    def retired(pid: int, signal: int) -> None:
        assert (pid, signal) == (123, 0)
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", retired)
    assert not target_locked(tmp_path, "default")
    with target_lock(tmp_path, "default"):
        assert "flock-v1" in marker.read_text()
    assert not marker.exists()


def test_empty_journal_and_invalid_disk_records(tmp_path: Path) -> None:
    journal = RunJournal(tmp_path / "journal.ndjson", "test")
    assert journal.events() == ()
    with pytest.raises(BuildError, match="event name"):
        journal.append("")
    for item in (
        None,
        {
            **runtime_metadata("audiobook-journal"),
            "run_id": "test",
            "timestamp": "2024-01-01",
            "event": 42,
        },
    ):
        journal.path.write_text(json.dumps(item) + "\n")
        with pytest.raises(BuildError, match="Invalid journal record 1"):
            journal.events()


def test_release_storage_skips_incomplete_old_snapshots_and_verifies_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"finalized")
    releases = tmp_path / "release"
    for name, contents in [("damaged", b"{"), ("unrelated", b"{}")]:
        directory = releases / name
        directory.mkdir(parents=True)
        (directory / "release.json").write_bytes(contents)
    valid = releases / "historical"
    valid.mkdir()
    digest = sha256_file(source)
    (valid / "release.json").write_text(
        json.dumps(
            {
                **runtime_metadata("audiobook-release"),
                "release_id": valid.name,
                "master_wavs": [
                    None,
                    {},
                    {"path": "release/historical/wav/missing.wav", "sha256": digest},
                ],
            }
        )
    )
    (releases / "alias").symlink_to(valid)
    archive = storage.ReleaseStorage(tmp_path)

    def partial_clone(_source: Path, staging: Path) -> bool:
        staging.write_bytes(b"partial")
        return False

    monkeypatch.setattr(storage, "clone_file", partial_clone)
    dest = tmp_path / "new.wav"
    assert archive.store(source, dest) == digest
    assert dest.read_bytes() == source.read_bytes()
    assert archive.copied_audio_bytes == len(b"finalized")

    def damaged_copy(_source: Path, staging: Path) -> None:
        staging.write_bytes(b"changed")

    monkeypatch.setattr(storage.shutil, "copyfile", damaged_copy)
    other = tmp_path / "other.wav"
    with pytest.raises(ArtifactError, match="Audio changed"):
        archive.store(source, other)
    assert not other.exists()
    assert archive.copied_audio_bytes == len(b"finalized")


@pytest.fixture
def prior_run(tmp_path: Path) -> Path:
    run = tmp_path / ".yakbox/runs/latest"
    run.mkdir(parents=True)
    reports = {
        "run": {"target": "default", "status": "complete", "plan_fingerprint": "p"},
        "plan": {
            "profile": "reader",
            "fingerprint": "p",
            "timing_fingerprint": "host",
            "preflight": {
                "chapter_work": [
                    {
                        "chapter_id": "one",
                        "pending_stages": ["master"],
                        "chunks_to_generate": 0,
                    }
                ]
            },
            "nodes": [
                {
                    "chapter_id": "one",
                    "stage": "synthesize",
                    "chunks": [{"characters": 400}],
                }
            ],
        },
        "performance": {"node_seconds": {"one:master": 400}},
    }
    for name, data in reports.items():
        (run / f"{name}.json").write_text(
            json.dumps({**runtime_metadata("audiobook-" + name), **data})
        )
    return run


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("preflight", {}),
        ("preflight", None),
        ("preflight", {"chapter_work": [None]}),
        (
            "preflight",
            {
                "chapter_work": [
                    {
                        "chapter_id": "one",
                        "pending_stages": "master",
                        "chunks_to_generate": 0,
                    }
                ]
            },
        ),
        (
            "preflight",
            {
                "chapter_work": [
                    {
                        "chapter_id": "one",
                        "pending_stages": [False],
                        "chunks_to_generate": 0,
                    }
                ]
            },
        ),
        ("timing_fingerprint", "other runtime"),
    ],
)
def test_eta_excludes_partial_or_unrelated_timing_samples(
    tmp_path: Path, prior_run: Path, field: str, value: object
) -> None:
    work = (TimedWork("next", "master", 600),)
    estimate = estimate_build_time(tmp_path, "default", "reader", "host", work)
    assert estimate.sample_runs == 1 and estimate.lower_seconds == 450
    assert "m" in estimate.summary()
    path = prior_run / "plan.json"
    data = json.loads(path.read_bytes())
    data[field] = value
    path.write_text(json.dumps(data))
    unknown = estimate_build_time(tmp_path, "default", "reader", "host", work)
    assert unknown.sample_runs == 0 and unknown.upper_seconds is None
    assert unknown.missing_stages == ("master",)


@pytest.mark.parametrize("duration", [True, 0, -1, 10**400])
def test_eta_ignores_invalid_elapsed_work(
    tmp_path: Path, prior_run: Path, duration: object
) -> None:
    path = prior_run / "performance.json"
    data = json.loads(path.read_bytes())
    data["node_seconds"]["one:master"] = duration
    path.write_text(json.dumps(data))
    estimate = estimate_build_time(
        tmp_path, "default", "reader", "host", (TimedWork("two", "master", 100),)
    )
    assert estimate.sample_runs == 0 and estimate.upper_seconds is None
