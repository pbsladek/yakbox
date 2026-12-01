from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from tests.schema_helpers import validate_contract

from yakbox.audiobook.journal import RunJournal, target_lock, target_locked
from yakbox.errors import BuildError


def test_audiobook_journal_recovers_only_a_torn_final_record(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.ndjson"
    journal = RunJournal(path, "run-1")
    journal.append("run_started", fingerprint="abc")
    with path.open("ab") as stream:
        stream.write(b'{"event":"partial"')

    events = journal.events()

    assert [event["event"] for event in events] == [
        "run_started",
        "journal_recovered",
    ]
    assert path.with_suffix(".torn").read_bytes() == b'{"event":"partial"'
    assert path.read_bytes().endswith(b"\n")
    for event in events:
        validate_contract("audiobook-journal", event)
    journal.append("run_complete")
    assert len(journal.events()) == 3


def test_audiobook_journal_rejects_midstream_corruption_and_wrong_run(
    tmp_path: Path,
) -> None:
    corrupt = tmp_path / "corrupt.ndjson"
    corrupt.write_bytes(b"{not-json}\n" + b'{"still":"data"}\n')
    with pytest.raises(BuildError, match="Corrupt journal record 1"):
        RunJournal(corrupt, "run-1").events()

    wrong = tmp_path / "wrong.ndjson"
    writer = RunJournal(wrong, "run-other")
    writer.append("started")
    with pytest.raises(BuildError, match="identity mismatch"):
        RunJournal(wrong, "run-1").events()


def test_target_lock_is_exclusive_and_released_after_failure(tmp_path: Path) -> None:
    state = tmp_path / ".yakbox"
    with (
        target_lock(state, "default"),
        pytest.raises(BuildError, match="already locked"),
        target_lock(state, "default"),
    ):
        pytest.fail("second target lock must not be acquired")

    with pytest.raises(RuntimeError, match="boom"), target_lock(state, "default"):
        raise RuntimeError("boom")
    with target_lock(state, "default"):
        pass


def test_journal_reports_a_complete_record_with_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "journal.ndjson"
    journal = RunJournal(path, "run-1")
    journal.append("run_started")
    with path.open("ab") as stream:
        stream.write(b'{"event":"\xff"}\n')

    with pytest.raises(BuildError, match="Corrupt journal record 2"):
        journal.events()
    assert not path.with_suffix(".torn").exists()


def test_journal_rejects_a_boolean_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "journal.ndjson"
    journal = RunJournal(path, "run-1")
    journal.append("run_started")
    event = json.loads(path.read_bytes())
    event["schema_version"] = True
    path.write_text(json.dumps(event) + "\n")
    with pytest.raises(BuildError, match="Unsupported journal record 1"):
        journal.events()


def test_lock_recovers_from_abrupt_process_exit(tmp_path: Path) -> None:
    state, output = tmp_path / "state", tmp_path / "artifacts"
    script = (
        "import os,sys\nfrom pathlib import Path\n"
        "from yakbox.audiobook.journal import target_lock\n"
        "with target_lock(Path(sys.argv[1]),'default',output_root=Path(sys.argv[2])):\n"
        "    os._exit(0)\n"
    )
    subprocess.run(  # noqa: S603 - fixed crash fixture with temporary paths
        [sys.executable, "-c", script, str(state), str(output)], check=True, timeout=10
    )
    assert not target_locked(state, "default")
    with target_lock(state, "default", output_root=output):
        assert target_locked(state, "default")
        with (
            pytest.raises(BuildError, match="locked"),
            target_lock(tmp_path / "other", "different", output_root=output),
        ):
            pytest.fail("output directory has a live owner")
