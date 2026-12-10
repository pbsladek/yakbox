from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from tests.schema_helpers import validate_contract

from yakbox.cli import main
from yakbox.whisper_calibration import DEFAULT_CALIBRATION_CORPUS


@pytest.mark.parametrize(
    "command",
    [
        ["project", "pronunciations", "audit"],
        ["project", "shards", "export", "--count", "1"],
        ["release", "list"],
        ["artifacts", "list"],
        ["wait", "--next", "--timeout", "0.1"],
        ["repair", "plan", "--line", "1"],
        ["repair", "generate", "--line", "1"],
        ["repair", "approve", "missing", "--take", "1"],
        ["repair", "batch", "begin"],
        ["repair", "batch", "approve", "batch", "request", "--take", "1"],
        ["repair", "batch", "finalize", "batch"],
        ["repair", "cache", "why-miss", "missing", "--take", "1"],
        ["audio", "short-test", "--profile", "default", "--text", "Hi"],
    ],
)
def test_invalid_workspace_manifest_is_reported_by_project_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "yakbox.toml").write_text("not [toml")
    result = CliRunner().invoke(main, ["--json", *command])
    payload = json.loads(result.stdout)
    validate_contract("cli-output", payload)
    assert result.exit_code == 1, result.output
    assert "manifest" in payload["error"]["message"].lower()
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["doctor", "--target", "default"], "--target requires a project"),
        (["audio", "speak", "hi", "--text-file", "-"], "either TEXT or --text-file"),
        (["audio", "speak"], "Provide TEXT or --text-file"),
        (["audio", "convert", "input", "--backend", "missing"], "backend"),
        (["audio", "inspect", "input"], "input"),
        (
            ["audio", "batch", "input", "--manifest", "book.toml", "--voice", "one"],
            "supplies batch backends",
        ),
        (["setup", "backends", "capabilities", "unavailable"], "backend"),
    ],
)
def test_cli_explains_invalid_local_operation_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], message: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input").write_text("broken audio")
    result = CliRunner().invoke(main, ["--json", *args])
    assert result.exit_code != 0
    payload = json.loads(result.stdout)
    assert message.lower() in payload["error"]["message"].lower()
    assert not (tmp_path / "converted.wav").exists()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "must be a mapping"),
        ({"repairs": []}, "non-empty repairs list"),
        ({"repairs": [1]}, "item 1 must be a mapping"),
        ({"repairs": [{"title": "x"}]}, "unknown fields: title"),
        ({"repairs": [{"line": 1, "text": "x"}]}, "exactly one"),
        ({"repairs": [{"line": False}]}, "positive integer"),
        ({"repairs": [{"line": 1, "speaker": " "}]}, "non-empty string"),
    ],
)
def test_invalid_repair_batch_yields_actionable_structured_error(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch, raw: object, message: str
) -> None:
    monkeypatch.chdir(book_workspace)
    script = book_workspace / "requests.yaml"
    script.write_text(json.dumps(raw))
    result = CliRunner().invoke(
        main, ["--json", "repair", "batch", "generate", str(script)]
    )
    assert result.exit_code == 1, result.output
    assert message in json.loads(result.stdout)["error"]["message"]
    assert not (book_workspace / ".yakbox" / "repair-sessions").exists()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({}, "object with joins"),
        ([3], "must be an object"),
        ([{"time": 1}], "unknown keys: time"),
        ([{"at_seconds": True}], "must be numeric"),
        ({"joins": [{"at_seconds": 0.3, "expected_after": 2}]}, "context must be text"),
    ],
)
def test_join_spec_validation_precedes_audio_decode(
    tmp_path: Path, raw: object, message: str
) -> None:
    spec = tmp_path / "joins.yaml"
    spec.write_text(json.dumps(raw))
    audio = tmp_path / "missing-data.wav"
    audio.touch()
    result = CliRunner().invoke(
        main,
        [
            "--json",
            "audio",
            "analysis",
            "inspect-joins",
            str(audio),
            "--spec",
            str(spec),
        ],
    )
    assert result.exit_code == 1, result.output
    assert message in json.loads(result.stdout)["error"]["message"]


def test_calibration_cli_persists_failed_threshold_evidence(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.toml"
    corpus.write_text(
        DEFAULT_CALIBRATION_CORPUS.read_text().replace(
            "expected_accept = true", "expected_accept = false", 1
        )
    )
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        main,
        [
            "--json",
            "audio",
            "analysis",
            "calibrate",
            "--corpus",
            str(corpus),
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial_failure"
    assert payload["data"] == json.loads(out.read_text())
    assert payload["data"]["false_accepts"] == 1
    corpus.write_text("invalid TOML")
    result = CliRunner().invoke(
        main, ["--json", "audio", "analysis", "calibrate", "--corpus", str(corpus)]
    )
    assert result.exit_code == 1
    assert "Cannot parse" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["wait", "no-such-run"], "No run"),
        (["wait", "--next", "--timeout", "0.001"], "Timed out"),
        (["artifacts", "trash", "restore", "missing"], "missing"),
        (
            ["build", "--refresh-from", "master", "--stage", "synthesize"],
            "--refresh-from cannot be combined",
        ),
        (
            [
                "audio",
                "analysis",
                "verify-manuscript",
                "yakbox.toml",
                "source/book.md",
                "--chapter",
                "missing",
            ],
            "Select exactly one",
        ),
        (
            [
                "audio",
                "analysis",
                "qualify-voices",
                "yakbox.toml",
                "--expected-file",
                "source/book.md",
                "--baseline",
                "a",
            ],
            "Cannot read audition report",
        ),
    ],
)
def test_project_operation_errors_name_failed_selection(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], message: str
) -> None:
    monkeypatch.chdir(book_workspace)
    result = CliRunner().invoke(main, ["--json", *args])
    assert result.exit_code != 0, result.output
    assert message in json.loads(result.stdout)["error"]["message"]
