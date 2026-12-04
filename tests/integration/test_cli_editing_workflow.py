from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner
from tests.schema_helpers import validate_contract

from yakbox.cli import main
from yakbox.errors import BuildError
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest
from yakbox.speech.services import FakeSpeechService


def _data(*args: str) -> dict[str, Any]:
    result = CliRunner().invoke(main, ["--json", *args])
    assert result.exit_code == 0, result.output or result.exception
    payload = json.loads(result.output)
    validate_contract("cli-output", payload)
    return cast(dict[str, Any], payload["data"])


def test_scene_preview_renders_the_selected_cast_and_spoken_text(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("""
[voices.mara]
display_name = "Mara"
rights_basis = "not_applicable"

[profiles.mara]
backend = "fake"
voice = "mara"
sample_rate = 24000

[characters.narrator]
profile = "default"

[characters.mara]
profile = "mara"

[dialogue]
strip_attribution_tags = true
""")
    (book_workspace / "source/book.md").write_text(
        "# One\n\nExcluded introduction.\n\nThe room went quiet.\n\n"
        "<!-- yakbox:speech:speaker name=mara -->\n"
        "“A short warning,” Mara said.\n\nExcluded ending.\n",
        encoding="utf-8",
    )
    calls: list[tuple[str, str]] = []
    synthesize = FakeSpeechService.synthesize_to_file

    async def record_request(
        self: FakeSpeechService,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        calls.append((request.voice, request.text))
        return await synthesize(self, request, destination, overwrite=overwrite)

    monkeypatch.setattr(FakeSpeechService, "synthesize_to_file", record_request)
    result = _data("preview", str(manifest), "--chapter", "1", "--lines", "5-8")
    audio = result["artifact"]
    assert audio["logical_voices"] == ["narrator", "mara"]
    assert calls[0] == ("narrator", "The room went quiet.")
    assert calls[1][0] == "mara"
    assert "A brief warning" in calls[1][1]
    assert "Mara said" not in calls[1][1]
    assert len(calls) == 2
    with wave.open(str(book_workspace / audio["path"]), "rb") as rendered:
        assert rendered.getnframes() > 0
    assert not (book_workspace / ".yakbox").exists()


@pytest.mark.parametrize("lines", ["8-4", "0-4", "none"])
def test_scene_preview_rejects_invalid_line_ranges(
    book_workspace: Path, lines: str
) -> None:
    result = CliRunner().invoke(
        main,
        [
            "preview",
            str(book_workspace / "yakbox.toml"),
            "--chapter",
            "1",
            "--lines",
            lines,
        ],
    )
    assert result.exit_code == 2, result.output
    assert "ascending START-END" in result.output


def test_dry_run_explains_new_chunks_and_reused_stages(book_workspace: Path) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    _data("build", manifest)
    warm = _data("build", manifest, "--dry-run")["preflight"]["chapter_work"]
    assert len(warm) == 1
    assert not warm[0]["pending_stages"]
    assert set(warm[0]["reusable_stages"]) == {
        "synthesize",
        "master",
        "encode_mp3",
        "inspect",
    }
    source = book_workspace / "source/book.md"
    source.write_text(
        source.read_text().replace("A short ending.", "A different ending.")
    )
    fresh = _data("build", manifest, "--dry-run")["preflight"]["chapter_work"]
    assert fresh == [
        {
            "chapter_id": "0001-chapter-one",
            "pending_stages": ["synthesize", "master", "encode_mp3", "inspect"],
            "reusable_stages": [],
            "chunks_to_generate": 1,
            "cached_chunks": 1,
            "approved_repairs": 0,
        }
    ]
    human = CliRunner().invoke(main, ["build", manifest, "--dry-run"])
    assert human.exit_code == 0
    assert "1 new, 1 cached" in human.output


def test_timestamp_lookup_matches_seconds_and_reports_source(
    book_workspace: Path,
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    _data("build", manifest, "--through", "synthesize")
    chapter = "0001-chapter-one"
    locate = _data("repair", "locate", chapter, "00:00:00.010", manifest)
    seconds = _data("repair", "locate", chapter, "0.01", manifest)
    assert locate["chunk"] == seconds["chunk"]
    assert locate["at_frame"] == seconds["at_frame"] == 160
    human = CliRunner().invoke(
        main, ["repair", "locate", chapter, "00:00.010", manifest]
    )
    assert human.exit_code == 0
    assert "source/book.md:3" in human.output
    assert "narrator" in human.output


@pytest.mark.parametrize("timestamp", ["NaN", "Inf", "-1", "00:60", "00:61:00"])
def test_timestamp_lookup_rejects_invalid_values(
    book_workspace: Path, timestamp: str
) -> None:
    result = CliRunner().invoke(
        main,
        [
            "repair",
            "locate",
            "--",
            "0001-chapter-one",
            timestamp,
            str(book_workspace / "yakbox.toml"),
        ],
    )
    assert result.exit_code == 2
    assert "MM:SS" in result.output


def test_pronunciation_term_shows_the_rule_that_wins(book_workspace: Path) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    with (book_workspace / "pronunciations.toml").open("a", encoding="utf-8") as stream:
        stream.write("""
[[terms]]
written = "short opening"
spoken = "quick introduction"
status = "approved"
priority = 5
""")
    audit = _data("pronunciations", "audit", manifest, "--term", "Short")
    [rule] = audit["rules"]
    assert rule["matches"] == 2
    assert [loc["start_line"] for loc in rule["locations"]] == [7]
    [shadow] = rule["shadowed_locations"]
    assert (shadow["path"], shadow["start_line"]) == ("source/book.md", 3)
    assert shadow["blocked_by"] == [
        {"written": "short opening", "spoken": "quick introduction", "priority": 5}
    ]
    human = CliRunner().invoke(
        main, ["pronunciations", "audit", manifest, "--term", "short"]
    )
    assert human.exit_code == 0
    assert "source/book.md:3 shadowed by short opening" in human.output


def test_failed_build_status_shows_source_retry_and_timings(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest = str(manifest_path)
    source = book_workspace / "source/book.md"
    source.write_text("# Opening {#opening}\n\nOne short opening.\n")
    with manifest_path.open("a", encoding="utf-8") as config:
        config.write("""
[profiles.alternate]
backend = "fake"
voice = "narrator"
sample_rate = 22050
""")

    async def fail_synthesis(*_args: object, **_kwargs: object) -> SpeechArtifact:
        raise BuildError("private manuscript text")

    args = [
        "--json",
        "build",
        manifest,
        "--profile",
        "alternate",
        "--through",
        "synthesize",
        "--memory-aware",
        "--media-jobs",
        "1",
    ]
    with monkeypatch.context() as patched:
        patched.setattr(FakeSpeechService, "synthesize_to_file", fail_synthesis)
        failed = CliRunner().invoke(main, args)
        assert failed.exit_code == 1, failed.output
        assert "private manuscript text" not in failed.output
        initial = _data("status", manifest, "--latest")
        source.write_text(source.read_text().replace("\n\n", "\n\n\n\n", 1))
        failed_again = CliRunner().invoke(main, args)
        assert failed_again.exit_code == 1, failed_again.output
    state = _data("status", manifest, "--latest", "--timings")
    assert state["runs"][0]["run_id"] == initial["runs"][0]["run_id"]
    [failure] = state["failures"]
    assert failure["stage"] == "synthesize"
    assert (failure["source_path"], failure["start_line"]) == ("source/book.md", 5)
    [timings] = state["timings"]
    chapter = failure["chapter_id"]
    assert timings["chapter_seconds"][chapter] == timings["stage_seconds"]["synthesize"]
    assert timings["chapter_seconds"][chapter] > 0
    human = CliRunner().invoke(main, ["status", manifest, "--latest"])
    assert "private manuscript text" not in human.output
    assert f"--chapter {chapter}" in human.output
    retried = _data(*failure["retry_argv"][1:])
    assert retried["status"] == "complete"
    plan = book_workspace / ".yakbox/runs" / retried["run_id"] / "plan.json"
    saved = json.loads(plan.read_bytes())
    assert saved["profile"] == "alternate"
    assert saved["execution"]["through_stage"] == "synthesize"
    assert saved["execution"]["memory_aware"] is True
    assert saved["execution"]["media_jobs"] == 1


def test_whole_book_resume_updates_saved_build_scope(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = str(book_workspace / "yakbox.toml")
    chapter = "0001-chapter-one"

    async def fail_synthesis(*_args: object, **_kwargs: object) -> SpeechArtifact:
        raise BuildError("injected synthesis failure")

    with monkeypatch.context() as patched:
        patched.setattr(FakeSpeechService, "synthesize_to_file", fail_synthesis)
        failure = CliRunner().invoke(
            main, ["--json", "build", manifest, "--chapter", chapter]
        )
        assert failure.exit_code == 1, failure.output
    result = _data("build", manifest)
    assert result["resumed"]
    plan = book_workspace / ".yakbox/runs" / result["run_id"] / "plan.json"
    assert json.loads(plan.read_bytes())["complete_document"] is True
    (book_workspace / f"build/yakbox/mastered/{chapter}.wav").unlink()
    assert _data("build", manifest, "--changed", "--dry-run")["status"] == "up_to_date"
