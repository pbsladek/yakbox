from __future__ import annotations

import sys
from pathlib import Path

import pytest

from yakbox import release_automation, release_preflight, release_workflow
from yakbox.release_preflight import ReleasePreflightError


@pytest.mark.parametrize("wrapper", ["automation", "preflight", "workflow"])
def test_release_subprocesses_preserve_output_and_report_failures(
    tmp_path: Path, wrapper: str
) -> None:
    def run(command: tuple[str, ...]) -> str:
        if wrapper == "automation":
            return release_automation._run(command)
        if wrapper == "preflight":
            return release_preflight._run_command(command, tmp_path)
        return release_workflow._command(*command).stdout

    assert run((sys.executable, "-c", "print('ok')")) == "ok\n"
    with pytest.raises(ReleasePreflightError, match="failed check"):
        run((sys.executable, "-c", "import sys; sys.exit('failed check')"))
    with pytest.raises(ReleasePreflightError):
        run((str(tmp_path / "missing-command"),))
