from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from tests.schema_helpers import validate_contract

from yakbox import cli_runtime
from yakbox.cli import main
from yakbox.errors import ValidationError
from yakbox.local_runtime import LocalRuntimeStatus


@pytest.mark.parametrize(
    "command",
    [
        ["check"],
        ["plan"],
        ["preview", "--text", "Hello"],
        ["audio", "compare", "--text", "Hello", "--profile", "default"],
        ["artifacts", "inspect"],
        ["release", "assemble"],
        ["release", "check"],
        ["release", "diff", "left", "right"],
    ],
)
def test_cli_domain_failures_return_structured_errors_before_producing_artifacts(
    monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise ValidationError("Invalid workspace fixture")

    monkeypatch.setattr("yakbox.cli.load_manifest", fail)
    result = CliRunner().invoke(main, ["--json", *command])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.output)
    validate_contract("cli-output", payload)
    assert payload["error"]["code"] == "validation_error"
    assert payload["exit_code"] == 1
    assert payload["status"] == "error"


@pytest.mark.parametrize(
    "args, message",
    [
        (["preview", "--text", "hello", "--chapter", "1"], "chapter selector"),
        (["preview", "--lines", "1-2"], "requires --chapter"),
        (
            [
                "audio",
                "compare",
                "--text",
                "hello",
                "--chapter",
                "1",
                "--profile",
                "default",
            ],
            "chapter selector",
        ),
        (
            ["release", "assemble", "--chapter", "1", "--release", "latest"],
            "mutually exclusive",
        ),
        (["release", "publish", "--cache-only"], "require --build"),
        (
            ["release", "export", "latest", "--out", "book.m4b", "--format", "mp3"],
            "conflicts",
        ),
        (
            ["release", "export", "latest", "--out", "book.zip", "--format", "m4b"],
            "requires an .m4b",
        ),
        (["release", "export", "latest", "--out", "book.wav"], "directory or .zip"),
        (
            ["release", "export", "latest", "--out", "book.m4b", "--playlist"],
            "directory or ZIP",
        ),
        (["wait"], "RUN_ID or --next"),
        (["wait", "--next", "--timeout", "inf"], "must be finite"),
    ],
)
def test_invalid_cli_combinations_fail_before_building(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], message: str
) -> None:
    monkeypatch.chdir(book_workspace)
    result = CliRunner().invoke(main, ["--json", *args])
    payload = json.loads(result.stdout)
    validate_contract("cli-output", payload)
    assert result.exit_code != 0
    assert message in payload["error"]["message"]
    assert not (book_workspace / "build").exists()


@pytest.mark.parametrize("command", ["start", "status", "stop"])
def test_runtime_lifecycle_reports_workspace_status_and_domain_errors(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    running = LocalRuntimeStatus(running=True, pid=137)
    operation = AsyncMock(return_value=True if command == "stop" else running)
    target = {
        "start": "ensure_local_runtime",
        "stop": "stop_local_runtime",
        "status": "local_runtime_status",
    }[command]
    monkeypatch.setattr(cli_runtime, target, operation)
    args = [
        "--json",
        "setup",
        "runtime",
        command,
        "--manifest",
        str(book_workspace / "yakbox.toml"),
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["data"]["stopped" if command == "stop" else "running"]
    assert operation.await_args is not None
    assert operation.await_args.args[0] == book_workspace
    operation.side_effect = OSError("runtime unavailable")
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1
    assert "runtime unavailable" in json.loads(result.stdout)["error"]["message"]
