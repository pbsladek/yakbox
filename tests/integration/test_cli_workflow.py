from __future__ import annotations

import json
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from click.shell_completion import BashComplete
from click.testing import CliRunner
from tests.schema_helpers import validate_contract
from tests.support.media import probe_media

from yakbox.audiobook import release_assembly
from yakbox.cli import main


def test_book_workflow_from_a_nested_directory(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace / "source")
    runner = CliRunner()

    ready = runner.invoke(main, ["check", "--json"])
    assert ready.exit_code == 0, ready.output
    assert json.loads(ready.stdout)["command"] == "check"

    args = ["--select", "missing", "--limit", "1", "--json"]
    plan = runner.invoke(main, ["plan", *args])
    assert plan.exit_code == 0, plan.output
    assert not (book_workspace / ".yakbox").exists()
    graph = json.loads(plan.stdout)["data"]
    validate_contract("audiobook-plan", graph)

    status = runner.invoke(main, ["status"])
    assert status.exit_code == 0, status.output
    assert "No build yet" in status.stdout
    assert "Next command · yakbox build" in status.stdout

    build = runner.invoke(main, ["build", *args])
    assert build.exit_code == 0, build.output
    assert json.loads(build.stdout)["data"]["plan_fingerprint"] == graph["fingerprint"]

    status = runner.invoke(main, ["status"])
    assert status.exit_code == 0, status.output
    assert "State: complete" in status.stdout
    assert "Chapters: 1/1 complete" in status.stdout
    assert "Next command · yakbox release check" in status.stdout

    release = runner.invoke(main, ["release", "check", "--json"])
    assert release.exit_code == 0, release.output
    assert json.loads(release.stdout)["data"]["release_manifest"] is None
    publish = runner.invoke(
        main, ["release", "--json", "publish", "--label", "Edition 1"]
    )
    assert publish.exit_code == 0, publish.output
    envelope = json.loads(publish.stdout)
    validate_contract("cli-output", envelope)
    data = envelope["data"]
    validate_contract("audiobook-release-check", data)
    path = Path(data["release_manifest"])
    assert path.parent.name == data["release_id"]
    assert json.loads(path.read_text())["label"] == "Edition 1"

    queued = runner.invoke(main, ["queue", "add", "--json"])
    assert queued.exit_code == 0, queued.output
    queue = json.loads(queued.stdout)["data"]
    validate_contract("audiobook-build-queue", queue)
    assert queue["jobs"][0]["manifest"] == str(book_workspace / "yakbox.toml")
    assert queue["queue_file"] == str(book_workspace / ".yakbox/queue.json")
    monkeypatch.chdir(book_workspace)
    listed = runner.invoke(main, ["queue", "list", "--json"])
    assert listed.exit_code == 0, listed.output
    assert json.loads(listed.stdout)["data"]["jobs"] == queue["jobs"]


def test_status_distinguishes_a_completed_run_from_outdated_output(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    runner = CliRunner()
    built = runner.invoke(main, ["build"])
    assert built.exit_code == 0, built.output
    with (book_workspace / "source/book.md").open("a") as manuscript:
        manuscript.write("\nA new paragraph after the build.\n")
    current = runner.invoke(main, ["status", "--json"])
    assert current.exit_code == 0, current.output
    status = json.loads(current.stdout)["data"]
    assert status["current_run"]["state"] == "complete"
    assert status["readiness"] == "needs_build"


def test_wait_resolves_the_target_from_the_run_id(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    with (book_workspace / "yakbox.toml").open("a") as manifest:
        manifest.write(
            '\n[targets.sample]\nextends = "default"\n'
            'output_root = "build/sample"\nthrough_stage = "synthesize"\n'
        )
    runner = CliRunner()
    build = runner.invoke(main, ["build", "--target", "sample", "--json"])
    assert build.exit_code == 0, build.output
    run_id = json.loads(build.stdout)["data"]["run_id"]

    waited = runner.invoke(main, ["wait", run_id, "--json"])
    assert waited.exit_code == 0, waited.output
    payload = json.loads(waited.stdout)
    validate_contract("cli-output", payload)
    assert payload["data"]["target"] == "sample"
    assert payload["data"]["state"] == "complete"

    status = runner.invoke(main, ["status", "--target", "sample", "--json"])
    assert status.exit_code == 0, status.output
    assert json.loads(status.stdout)["data"]["readiness"] == "partial_target"


def test_export_latest_m4b_uses_the_snapshot_bitrate(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    manifest = book_workspace / "yakbox.toml"
    original = manifest.read_text()
    manifest.write_text(
        original.replace("m4b = true", 'm4b = true\nm4b_bitrate = "80k"')
    )
    manuscript = book_workspace / "source/book.md"
    with manuscript.open("a") as source:
        source.write("\n# Last Stop\n\nThe train arrived.\n")
    runner = CliRunner()
    published = runner.invoke(main, ["release", "publish", "--build", "--json"])
    assert published.exit_code == 0, published.output
    snapshot = json.loads(published.stdout)["data"]
    metadata = json.loads(Path(snapshot["release_manifest"]).read_text())
    validate_contract("audiobook-release", metadata)
    assert metadata["m4b_bitrate"] == "80k"
    manifest.write_text(
        original.replace("m4b = true", 'm4b = true\nm4b_bitrate = "256k"')
    )

    capture = Mock(wraps=release_assembly.assemble_m4b)
    monkeypatch.setattr(release_assembly, "assemble_m4b", capture)
    output = book_workspace / "delivery.m4b"
    exported = runner.invoke(
        main, ["release", "export", "latest", "--out", str(output), "--json"]
    )
    assert exported.exit_code == 0, exported.output
    payload = json.loads(exported.stdout)
    validate_contract("cli-output", payload)
    assert payload["data"]["release_id"] == snapshot["release_id"]
    assert payload["data"]["path"] == str(output)
    capture.assert_called_once()
    assert capture.call_args.kwargs["bitrate"] == "80k"
    media = probe_media(output)
    assert [
        s["codec_name"] for s in media["streams"] if s["codec_type"] == "audio"
    ] == ["aac"]
    assert [chapter["tags"]["title"] for chapter in media["chapters"]] == [
        "Chapter One",
        "Last Stop",
    ]


def test_audio_inspection_reports_and_verification_fails_for_unsuitable_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("surround.wav")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((3, 2, 8000, 800, "NONE", ""))
        stream.writeframes(bytes(800 * 3 * 2))

    runner = CliRunner()
    inspected = runner.invoke(main, ["audio", "inspect", str(path)])
    assert inspected.exit_code == 0, inspected.output
    assert "8000 Hz" in inspected.stdout
    assert "3 channel(s)" in inspected.stdout

    verified = runner.invoke(main, ["audio", "verify", str(path), "--json"])
    assert verified.exit_code == 1, verified.output
    assert not verified.stderr
    envelope = json.loads(verified.stdout)
    validate_contract("cli-output", envelope)
    assert envelope["status"] == "partial_failure"
    assert envelope["exit_code"] == verified.exit_code
    report = envelope["data"]["inspections"][0]
    validate_contract("audio-inspection", report)
    assert not report["valid"]
    assert report["issues"] == ["unexpected channel count: 3"]


def test_json_after_the_command_covers_usage_errors() -> None:
    result = CliRunner().invoke(main, ["audio", "verify", "--json"])
    assert result.exit_code == 2, result.output
    assert not result.stderr
    envelope = json.loads(result.stdout)
    validate_contract("cli-output", envelope)
    assert envelope["command"] == "audio verify"
    assert envelope["error"]["code"] == "missing_parameter"


@pytest.mark.parametrize("command", [("plan",), ("build",), ("queue", "add")])
@pytest.mark.parametrize("selector", ["1,chapter-onee", "1-2", "1,,1"])
def test_chapter_commands_reject_incomplete_selections(
    book_workspace: Path, command: tuple[str, ...], selector: str
) -> None:
    result = CliRunner().invoke(
        main,
        [
            *command,
            "--manifest",
            str(book_workspace / "yakbox.toml"),
            "--chapter",
            selector,
            "--json",
        ],
    )
    assert result.exit_code == 1, result.output
    assert not (book_workspace / ".yakbox").exists()
    error = json.loads(result.stdout)["error"]["message"]
    if selector == "1,chapter-onee":
        assert "chapter-onee" in error
        assert "Try 0001-chapter-one" in error


def test_audio_speak_uses_output_suffix_and_rejects_a_conflict(tmp_path: Path) -> None:
    runner = CliRunner()
    output = tmp_path / "speech.mp3"
    arguments = [
        "audio",
        "speak",
        "A short recording.",
        "--backend",
        "fake",
        "--out",
        str(output),
        "--json",
    ]
    failed = runner.invoke(main, [*arguments, "--format", "wav"])
    assert failed.exit_code == 2, failed.output
    assert not output.exists()

    rendered = runner.invoke(main, arguments)
    assert rendered.exit_code == 0, rendered.output
    assert json.loads(rendered.stdout)["data"]["format"] == "mp3"
    inspected = runner.invoke(main, ["audio", "inspect", str(output), "--json"])
    assert inspected.exit_code == 0, inspected.output
    assert json.loads(inspected.stdout)["data"]["inspections"][0]["codec"] == "mp3"


def test_build_help_and_output_flags_work_after_the_command(
    book_workspace: Path,
) -> None:
    runner = CliRunner()
    help_text = runner.invoke(main, ["build", "--help"]).stdout
    before, after = help_text.split("Advanced build options")
    assert "--chapter" in before and "--refresh-from" in after
    result = runner.invoke(
        main,
        [
            "plan",
            "--manifest",
            str(book_workspace / "yakbox.toml"),
            "--quiet",
            "--no-color",
        ],
    )
    assert result.exit_code == 0, result.output
    assert not result.stdout
    incompatible = runner.invoke(main, ["--verbose", "plan", "--quiet", "--json"])
    assert incompatible.exit_code == 2, incompatible.output
    assert json.loads(incompatible.stdout)["error"]["code"] == "unknown_option"


def test_named_speech_profile_and_doctor_discover_the_project(
    book_workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (book_workspace / "yakbox.toml").open("a") as manifest:
        manifest.write(
            '\n[voices.guest]\ndisplay_name = "Guest"\n'
            'rights_basis = "not_applicable"\n'
            '[profiles.guest]\nbackend = "fake"\nvoice = "guest"\n'
        )
    runner = CliRunner()
    monkeypatch.chdir(book_workspace / "source")
    result = runner.invoke(
        main,
        [
            "audio",
            "speak",
            "Line for the guest.",
            "--profile",
            "guest",
            "--json",
            "--out",
            str(tmp_path / "guest.wav"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["data"]["voice"] == "guest"

    doctor = runner.invoke(main, ["doctor", "--json"])
    assert doctor.exit_code == 0, doctor.output
    diagnostics = json.loads(doctor.stdout)["data"]["diagnostics"]
    assert any(item["id"] == "workspace.manifest" for item in diagnostics)

    with TemporaryDirectory() as outside, monkeypatch.context() as working_directory:
        working_directory.chdir(outside)
        missing = runner.invoke(main, ["audio", "speak", "Line.", "--profile", "guest"])
        assert missing.exit_code == 2
        assert "--profile requires a project" in missing.stderr
        assert not Path("speech.wav").exists()


def test_quiet_release_check_reports_errors_on_stderr(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    result = CliRunner().invoke(main, ["release", "check", "--quiet"])
    assert result.exit_code == 1
    assert not result.stdout
    assert "missing release artifact" in result.stderr


def test_json_usage_error_names_the_parsed_subcommand() -> None:
    result = CliRunner().invoke(
        main, ["queue", "--file", "add", "list", "--invalid", "--json"]
    )
    assert result.exit_code == 2
    assert not result.stderr
    payload = json.loads(result.stdout)
    validate_contract("cli-output", payload)
    assert payload["command"] == "queue list"
    assert payload["error"]["code"] == "unknown_option"


def test_publish_rejects_partial_targets_before_creating_build_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(main, ["init", "--demo"]).exit_code == 0
    result = runner.invoke(
        main, ["release", "publish", "--build", "--target", "draft", "--json"]
    )
    assert result.exit_code == 1, result.output
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "validation_error"
    assert "master, encode_mp3, inspect" in error["message"]
    assert not (tmp_path / "build").exists()
    assert not (tmp_path / ".yakbox").exists()


def test_plan_keeps_its_schema_when_an_incremental_selection_is_empty(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    runner = CliRunner()
    args = ["plan", "--select", "changed", "--json"]
    cold = runner.invoke(main, args)
    assert cold.exit_code == 0, cold.output
    changed = json.loads(cold.stdout)["data"]
    assert changed["nodes"]
    assert changed["status"] == "planned"
    build = runner.invoke(main, ["build"])
    assert build.exit_code == 0, build.output
    assert "3 audio files written, 0 reused" in build.stdout
    assert str(book_workspace / "build/yakbox/release/mp3") in build.stdout

    warm = runner.invoke(main, args)
    assert warm.exit_code == 0, warm.output
    unchanged = json.loads(warm.stdout)["data"]
    validate_contract("audiobook-plan", unchanged)
    assert set(unchanged) == set(changed)
    assert unchanged["status"] == "up_to_date"
    assert unchanged["nodes"] == unchanged["execution"]["node_ids"] == []
    assert unchanged["change_summary"]["removed_nodes"] == []
    assert unchanged["preflight"]["planned_nodes"] == 0
    reused = runner.invoke(main, ["build"])
    assert reused.exit_code == 0, reused.output
    assert "0 audio files written, 3 reused" in reused.stdout


def test_publish_has_the_same_result_with_and_without_build(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    runner = CliRunner()
    combined = runner.invoke(main, ["release", "publish", "--build", "--json"])
    assert combined.exit_code == 0, combined.output
    combined_data = json.loads(combined.stdout)["data"]
    validate_contract("audiobook-release-check", combined_data)
    assert combined_data["build"]["status"] == "complete"
    manual = runner.invoke(main, ["release", "publish", "--json"])
    assert manual.exit_code == 0, manual.output
    manual_data = json.loads(manual.stdout)["data"]
    validate_contract("audiobook-release-check", manual_data)
    assert set(manual_data) == set(combined_data) - {"build"}


def test_import_reports_the_project_copy_to_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    manuscript = tmp_path / "[working draft].md"
    manuscript.write_text("# Opening\n\nThe first paragraph.\n")
    result = CliRunner().invoke(
        main, ["init", "--demo", "book", "--source", str(manuscript)]
    )
    assert result.exit_code == 0, result.output
    copy = tmp_path / "book" / "source" / manuscript.name
    assert copy.read_text() == manuscript.read_text()
    assert "Editable manuscript files" in result.stdout
    assert str(copy.resolve()) in result.stdout


def test_completion_uses_chapters_and_archived_release_ids(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace / "source")
    completion = BashComplete(main, {}, "yakbox", "_YAKBOX_COMPLETE")
    expected = "0001-chapter-one"

    selected = completion.get_completions(["build", "--chapter"], "1,0001")
    assert [item.value for item in selected] == [f"1,{expected}"]
    excluded = completion.get_completions(["plan", "--exclude-chapter"], "0001")
    assert [item.value for item in excluded] == [expected]

    published = CliRunner().invoke(main, ["release", "publish", "--build", "--json"])
    assert published.exit_code == 0, published.output
    release_id = json.loads(published.stdout)["data"]["release_id"]
    (book_workspace / "source/book.md").unlink()

    releases = completion.get_completions(["release", "export"], "")
    assert sorted(item.value for item in releases) == sorted([release_id, "latest"])
    options = completion.get_completions(
        ["release", "export", "latest", "--chapter"], "0001"
    )
    assert [item.value for item in options] == [expected]


@pytest.mark.parametrize("missing", [False, True], ids=["empty", "missing"])
def test_status_preserves_history_when_inputs_are_invalid(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch, *, missing: bool
) -> None:
    monkeypatch.chdir(book_workspace)
    runner = CliRunner()
    build = runner.invoke(main, ["build", "--json"])
    assert build.exit_code == 0, build.output
    run_id = json.loads(build.stdout)["data"]["run_id"]
    manuscript = book_workspace / "source/book.md"
    if missing:
        manuscript.unlink()
    else:
        manuscript.write_text("")
    result = runner.invoke(main, ["status", "--json", "--timings"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    validate_contract("cli-output", payload)
    assert payload["status"] == "partial_failure"
    data = payload["data"]
    assert data["current_run"]["state"] == "complete"
    assert data["runs"][0]["run_id"] == data["timings"][0]["run_id"] == run_id
    assert data["managed_artifacts"] > 0 and data["managed_bytes"] > 0
    assert "readiness" not in data
    assert data["readiness_error"]["code"] == "validation_error"
    human = runner.invoke(main, ["status"])
    assert human.exit_code == 1
    assert "Readiness unavailable" in human.output and run_id in human.output


def test_legacy_snapshot_uses_the_configured_rate_for_both_m4b_commands(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    manifest = book_workspace / "yakbox.toml"
    manifest.write_text(
        manifest.read_text().replace("m4b = true", 'm4b = true\nm4b_bitrate = "80k"')
    )
    runner = CliRunner()
    published = runner.invoke(main, ["release", "publish", "--build", "--json"])
    assert published.exit_code == 0, published.output
    path = Path(json.loads(published.stdout)["data"]["release_manifest"])
    legacy = json.loads(path.read_bytes())
    del legacy["m4b_bitrate"]
    path.write_text(json.dumps(legacy))

    capture = Mock(wraps=release_assembly.assemble_m4b)
    monkeypatch.setattr(release_assembly, "assemble_m4b", capture)
    for args in (
        ["assemble", "--release", "latest"],
        ["export", "latest", "--out", "out.m4b"],
    ):
        result = runner.invoke(main, ["release", *args, "--json"])
        assert result.exit_code == 0, result.output
        output = Path(json.loads(result.stdout)["data"]["path"])
        assert probe_media(output)["chapters"][0]["tags"]["title"] == "Chapter One"
    assert [entry.kwargs["bitrate"] for entry in capture.call_args_list] == [
        "80k",
        "80k",
    ]


def test_diff_compares_effective_m4b_bitrates(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(book_workspace)
    manifest = book_workspace / "yakbox.toml"
    original = manifest.read_text()
    runner = CliRunner()
    snapshots = []
    for rate in ("96k", "256k"):
        manifest.write_text(
            original.replace("m4b = true", f'm4b = true\nm4b_bitrate = "{rate}"')
        )
        published = runner.invoke(main, ["release", "publish", "--build", "--json"])
        assert published.exit_code == 0, published.output
        snapshots.append(Path(json.loads(published.stdout)["data"]["release_manifest"]))
    args = ["release", "diff", *(path.parent.name for path in snapshots), "--json"]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    diff = json.loads(result.stdout)["data"]
    assert diff["metadata_changes"] == ["m4b_bitrate"]
    assert diff["changed_artifacts"] == [] and not diff["identical"]
    legacy = json.loads(snapshots[0].read_bytes())
    del legacy["m4b_bitrate"]
    snapshots[0].write_text(json.dumps(legacy))
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["data"]["identical"]
