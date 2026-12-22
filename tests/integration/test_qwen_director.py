"""Offline verification of a profile-specific direction pass and local worker."""

import json
import subprocess
import sys
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.cli import invoke_json

from yakbox._files import sha256_bytes, sha256_file
from yakbox.audiobook.assembly_manifest import assembly_manifest_path
from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.direction import (
    LocalDirector,
    _adjust,
    _pickup_answer,
    _point_cue,
    _space_holds,
    _suggestion,
)
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.narration_review import _flags, _tempo
from yakbox.audiobook.planner import SpeechChunk
from yakbox.audiobook.tts_markdown import PerformancePassage, load_tts_markdown
from yakbox.contracts import schema_uri
from yakbox.errors import BackendUnavailableError, WorkerProtocolError
from yakbox.speech.native_whisper import Clip, Differences, NativeWhisper
from yakbox.speech.qwen_director_worker import _content, _prompt


@pytest.fixture
def reading(tmp_path: Path) -> tuple[Path, list[str]]:
    manifest = tmp_path / "yakbox.toml"
    manifest.write_text(
        '"$schema" = "https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"\n'
        'schema_version = 1\nsources = ["book.md"]\n[book]\ntitle="Noir"\n'
        '[profiles.solo]\nbackend="drama3"\nmodel_name="test"\n'
        '[targets.default]\nprofile="solo"\nsingle_voice=true\n'
    )
    (tmp_path / "book.md").write_text(
        "# Beginning\n\nRain fell.\n\nHe laughed.\n\nShe waited."
    )
    node = prepare_build(load_manifest(manifest)).nodes[0]
    (tmp_path / "old.tts.md").write_text(
        f"## {node.chapter_id}/{node.chunk_ids[1]}\n\n"
        "> Direction: Dryly.\n\nHe laughed. [laughs]\n"
    )
    manifest.write_text(
        manifest.read_text().replace(
            "[profiles.solo]", '[profiles.solo]\ntts_markdown="old.tts.md"'
        )
    )
    node = prepare_build(load_manifest(manifest)).nodes[0]
    wav = tmp_path / "chapter.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(len(node.chunks) * 32000))
    timeline = assembly_manifest_path(
        tmp_path, target="default", chapter_id=node.chapter_id
    )
    timeline.parent.mkdir(parents=True)
    timeline.write_text(
        json.dumps(
            {
                "$schema": schema_uri("audiobook-assembly"),
                "chapter_id": node.chapter_id,
                "raw_audio": wav.name,
                "raw_sha256": sha256_file(wav),
                "sample_rate": 16000,
                "total_frames": len(node.chunks) * 16000,
                "synthesis_fingerprint": node.fingerprint,
                "chunks": [
                    {
                        "id": cid,
                        "text_sha256": sha256_bytes(text.encode()),
                        "start_frame": i * 16000,
                        "end_frame": (i + 1) * 16000,
                    }
                    for i, (cid, text) in enumerate(
                        zip(node.chunk_ids, node.chunks, strict=True)
                    )
                ],
            }
        )
    )
    (tmp_path / "config.json").write_text("{}")
    return timeline, [
        "project",
        "direct",
        "--manifest",
        str(manifest),
        "--reference-manifest",
        str(manifest),
        "--model",
        str(tmp_path),
        "--python",
        sys.executable,
        "--chapter",
        "1",
        "--brief",
        "Quiet suspense",
        "--out",
        "draft.tts.md",
        "--keep-chunk",
        node.chunk_ids[1],
    ]


def test_director_matches_clips_and_preserves_approved_cues(
    reading: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, args = reading

    def suggest(_director: LocalDirector, job: dict[str, Any]) -> dict[str, str]:
        first, last = job["passages"]
        assert [v["audio"] for v in _content(first, job) if v["type"] == "audio"] == [
            "reference",
            "current",
        ]
        assert first["times"] == [(0, 1), (0, 1)]
        assert "He laughed." in first["after"] and "He laughed." in last["before"]
        assert "Quiet suspense" in _prompt(first, job["brief"])
        return {first["id"]: "E", last["id"]: "A"}

    monkeypatch.setattr(LocalDirector, "suggest", suggest)
    assert invoke_json(*args)["directions"] == 1
    output = tmp_path / "draft.tts.md"
    first, second, last = load_tts_markdown(output).passages.values()
    assert first.direction.startswith("Let the tension build")
    assert second.direction == "Dryly." and second.text == "He laughed. [laughs]"
    assert last.direction == ""
    assert "new .tts.md" in invoke_json(*args, expect=1)["message"]


@pytest.mark.parametrize("field", ["start_frame", "text_sha256", "id"])
def test_mismatched_recording_rejected_before_direction(
    reading: tuple[Path, list[str]], field: str, tmp_path: Path
) -> None:
    timeline, args = reading
    data = json.loads(timeline.read_text())
    data["chunks"][0][field] = -1
    timeline.write_text(json.dumps(data))
    assert invoke_json(*args, expect=1)["message"]
    assert not (tmp_path / "draft.tts.md").exists()


def test_director_worker_is_offline_and_rejects_bad_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.json").write_text("{}")
    director = LocalDirector(Path(sys.executable), tmp_path)

    def run(argv: list[Path], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        env = kwargs["env"]
        assert isinstance(env, dict) and env["HF_HUB_OFFLINE"] == "1"
        assert kwargs["stderr"] == subprocess.DEVNULL
        body = kwargs["input"]
        assert isinstance(body, bytes)
        return subprocess.CompletedProcess(argv, 0, stdout=body)

    monkeypatch.setattr(subprocess, "run", run)
    assert director.suggest({"id": "KEEP"}) == {"id": "KEEP"}
    with pytest.raises(WorkerProtocolError):
        director.suggest({"id": 1})

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("private input")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(BackendUnavailableError) as exc:
        director.suggest({})
    assert "private input" not in str(exc.value)


@pytest.mark.parametrize(
    "value", ["A", "B. Rewrite the manuscript", "[laughs]", "E\nF", "Z", ""]
)
def test_only_an_exact_delivery_choice_can_change_the_script(value: str) -> None:
    assert _suggestion(value) == ""


def test_outdated_current_timeline_fails_before_launch(
    reading: tuple[Path, list[str]],
    tmp_path: Path,
) -> None:
    timeline, args = reading
    data = json.loads(timeline.read_text())
    data["synthesis_fingerprint"] = "stale"
    timeline.write_text(json.dumps(data))
    assert "Rebuild the current chapter" in invoke_json(*args, expect=1)["message"]
    assert not (tmp_path / "draft.tts.md").exists()


@pytest.mark.parametrize(
    ("focus", "reply", "direction", "gap"),
    [
        ("pacing", "1", False, 320),
        ("pacing", "4", False, 950),
        ("both", "B2", True, 500),
        ("both", "A3", False, 700),
        ("both", "F0", True, None),
        ("both", "E1 followed by words", False, None),
        ("both", "A5", False, None),
        ("pacing", "B2", False, None),
        ("delivery", "E2", False, None),
    ],
)
def test_direct_without_reference_matches_single_audio_and_response_format(
    reading: tuple[Path, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    focus: str,
    reply: str,
    direction: bool,
    gap: int | None,
) -> None:
    _, args = reading
    del args[4:6]

    def suggest(_director: LocalDirector, job: dict[str, Any]) -> dict[str, str]:
        assert job["focus"] == focus
        first, last = job["passages"]
        assert first["times"] == [(0, 1)]
        content = _content(first, job)
        assert [c["audio"] for c in content if c["type"] == "audio"] == ["current"]
        assert "Quiet suspense" in content[-1]["text"]
        return {first["id"]: reply, last["id"]: reply}

    monkeypatch.setattr(LocalDirector, "suggest", suggest)
    result = invoke_json(*args, "--focus", focus)
    first, second, last = load_tts_markdown(tmp_path / "draft.tts.md").passages.values()
    assert result["gaps"] == int(gap is not None)
    assert result["directions"] == 2 * int(direction)
    assert bool(first.direction) == direction
    assert first.gap_after_ms == gap
    assert second.text == "He laughed. [laughs]" and second.direction == "Dryly."
    assert last.gap_after_ms is None


def test_saved_keep_flags_skip_inference_and_preserve_existing_sections(
    reading: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeline, args = reading
    old = tmp_path / "old.tts.md"
    old.write_text(
        old.read_text().replace(
            "> Direction: Dryly.",
            "> Keep: true\n> Direction: Dryly.\n> Gap after: 750ms",
        )
    )
    data = json.loads(timeline.read_text())
    node = prepare_build(load_manifest(tmp_path / "yakbox.toml")).nodes[0]
    data["synthesis_fingerprint"] = node.fingerprint
    timeline.write_text(json.dumps(data))

    def unexpected(*_args: object) -> None:
        pytest.fail("All passages were protected")

    monkeypatch.setattr(LocalDirector, "suggest", unexpected)
    result = invoke_json(
        *args[:-2],
        "--keep-chunk",
        node.chunk_ids[0],
        "--keep-chunk",
        node.chunk_ids[2],
        "--focus",
        "both",
    )
    assert result["gaps"] == result["directions"] == 0
    entry = list(load_tts_markdown(tmp_path / "draft.tts.md").passages.values())[1]
    assert entry.keep and entry.direction == "Dryly." and entry.gap_after_ms == 750


def test_missing_reference_rejects_reference_target(
    reading: tuple[Path, list[str]], tmp_path: Path
) -> None:
    _, args = reading
    del args[4:6]
    assert (
        "--reference-manifest"
        in invoke_json(*args, "--reference-target", "other", expect=1)["message"]
    )
    assert not (tmp_path / "draft.tts.md").exists()


def test_repeated_holds_return_to_conversation_and_leave_solitary_reveal(
    reading: tuple[Path, list[str]], tmp_path: Path
) -> None:
    timeline, _ = reading
    assert timeline.exists()
    node = prepare_build(load_manifest(tmp_path / "yakbox.toml")).nodes[0]
    source = next(node.iter_parts())
    assert isinstance(source, SpeechChunk)
    parts = [
        replace(source, id=str(i), text=text)
        for i, text in enumerate(
            ("“Why?”", '"Because."', "He paused.", "He stood.", "A knock.", "Silence.")
        )
    ]
    answers = {"0": "A4", "1": "B4", "2": "F4", "3": "E0", "4": "I4", "5": "K4"}
    assert _space_holds(parts, answers, focus="both") == {
        "0": "A1",
        "1": "B2",
        "2": "F3",
        "3": "E0",
        "4": "I4",
        "5": "K4",
    }
    assert _space_holds(parts, {"0": "4", "1": "4", "2": "40"}, focus="pacing") == {
        "0": "1",
        "1": "2",
        "2": "40",
    }


@pytest.mark.parametrize(
    ("text", "result"),
    [
        ("He sighed.", "He sighed [sighs]."),
        ("She gave a short laugh.", "She gave a short laugh [laughs]."),
        ("He laughed and sat.", "He laughed [laughs] and sat."),
        ("He almost laughed.", None),
        ("He sighed and laughed.", None),
        ("He sighed [sighs].", None),
        ('"She laughed," he said.', None),
        ("It was a laugh.", None),
    ],
)
def test_point_cue_must_have_one_narrated_anchor(text: str, result: str | None) -> None:
    assert _point_cue(text) == result


def test_point_cue_requires_permission_and_matches_exact_answer(
    reading: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeline, args = reading
    script = tmp_path / "old.tts.md"
    script.write_text(script.read_text().replace(" [laughs]", ""))
    data = json.loads(timeline.read_text())
    node = prepare_build(load_manifest(tmp_path / "yakbox.toml")).nodes[0]
    data["synthesis_fingerprint"] = node.fingerprint
    timeline.write_text(json.dumps(data))

    def suggest(_director: LocalDirector, job: dict[str, Any]) -> dict[str, str]:
        first, second, last = job["passages"]
        assert "point_cue" not in first
        assert second["point_cue"] == "[laughs]"
        assert "Q. Add" in _prompt(second, "")
        return {first["id"]: "Q4", second["id"]: "Q2", last["id"]: "Q1"}

    monkeypatch.setattr(LocalDirector, "suggest", suggest)
    result = invoke_json(*args[:-2], "--focus", "both", "--point-cues")
    assert result["point_cues"] == result["gaps"] == 1
    first, second, last = load_tts_markdown(tmp_path / "draft.tts.md").passages.values()
    assert first.text == "Rain fell." and first.gap_after_ms is None
    assert second.text == "He laughed [laughs]." and second.direction == "Dryly."
    assert last.text == "She waited."
    assert (
        "Point cues require"
        in invoke_json(
            *args[:-2],
            "--focus",
            "pacing",
            "--point-cues",
            "--out",
            "unused.tts.md",
            expect=1,
        )["message"]
    )


def test_whisper_review_then_selective_direction_uses_evidence_without_text(
    reading: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, args = reading
    model = tmp_path / "native"
    model.mkdir()
    (model / "weights.safetensors").write_bytes(b"weights")
    flags = ["--whisper-bin", sys.executable, "--whisper-model", str(model)]
    calls = []

    def batch(_self: NativeWhisper, files: list[Path], language: str) -> list[str]:
        assert len(files) == 3 and language == "en"
        calls.append(files)
        return ["Rain.", "He never laughed.", "She waited."]

    monkeypatch.setattr(NativeWhisper, "_batch", batch)
    review = invoke_json(
        *args[:4], "--chapter", "1", *args[-2:], *flags, "--review-only"
    )
    assert "Rain" not in json.dumps(review)
    assert "never" not in json.dumps(review)
    assert "path" not in review
    assert not (tmp_path / "draft.tts.md").exists()
    metrics = review["review"]
    assert (
        metrics["reviewed"] == 3 and metrics["selected"] == 1 and metrics["cached"] == 0
    )
    first, second = metrics["passages"]
    assert first["flags"] == ["possible_omission"]
    assert second["protected"] and second["flags"] == ["possible_insertion"]

    def suggest(_director: LocalDirector, job: dict[str, Any]) -> dict[str, str]:
        (part,) = job["passages"]
        assert part["id"] == first["id"] and part["times"] == [(0, 1), (0, 1)]
        assert part["decision"] == "delivery"
        assert "He laughed." in part["after"]
        prompt = _content(part, job)[-1]["text"]
        assert "possible_omission" in prompt
        assert "one listed letter." in prompt and "dry amusement" not in prompt
        return {part["id"]: "R"}

    monkeypatch.setattr(LocalDirector, "suggest", suggest)
    output = invoke_json(*args, *flags, "--only-flagged", "--focus", "both")
    assert output["review"]["cached"] == 3 and len(calls) == 1
    assert output["directions"] == 1 and output["gaps"] == 0
    entries = load_tts_markdown(tmp_path / "draft.tts.md").passages
    beginning, approved, ending = entries.values()
    assert beginning.text == "Rain fell." and beginning.direction.startswith(
        "Speak clearly"
    )
    assert approved.direction == "Dryly." and approved.text == "He laughed. [laughs]"
    assert ending.text == "She waited." and not ending.direction


def test_clean_review_skips_model_and_preserves_script(
    reading: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, args = reading
    weights = tmp_path / "native"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    monkeypatch.setattr(
        NativeWhisper,
        "_batch",
        lambda *_: ["Reign fell.", "He laughed.", "She waited."],
    )
    monkeypatch.setattr(
        LocalDirector, "suggest", lambda *_: pytest.fail("No pickup needed")
    )
    result = invoke_json(
        *args,
        "--whisper-bin",
        sys.executable,
        "--whisper-model",
        str(weights),
        "--only-flagged",
    )
    assert result["review"]["selected"] == 0
    assert result["review"]["passages"][0]["differences"]["changed"] == 1
    assert result["directions"] == result["gaps"] == result["point_cues"] == 0
    assert "He laughed. [laughs]" in (tmp_path / "draft.tts.md").read_text()


@pytest.mark.parametrize(
    "args",
    [
        ("--whisper-bin", sys.executable),
        ("--review-only",),
        ("--only-flagged",),
    ],
)
def test_incomplete_review_request_is_actionable(
    reading: tuple[Path, list[str]], args: tuple[str, ...]
) -> None:
    _, cmd = reading
    result = invoke_json(*cmd, *args, expect=1)
    assert "--whisper" in result["message"] or "--review-only" in result["message"]


@pytest.mark.parametrize(
    ("flags", "focus", "reply", "result"),
    [
        (("fast_reading",), "both", "S", "S0"),
        (("slow_reading",), "both", "T", "T0"),
        (("fast_reading",), "both", "B", ""),
        (("long_gap",), "both", "2", "A2"),
        (("short_gap",), "pacing", "3", "3"),
        (("long_gap",), "delivery", "2", ""),
        (("possible_omission", "short_gap"), "both", "R2", "R2"),
        (("possible_insertion",), "pacing", "1", ""),
    ],
)
def test_pickups_only_adjust_the_flagged_aspect(
    flags: tuple[str, ...], focus: str, reply: str, result: str
) -> None:
    assert _pickup_answer(reply, flags, focus) == result


def test_a_statement_cannot_be_directed_as_a_question() -> None:
    prior = PerformancePassage("He looked up.", direction="Quietly.")
    assert _adjust(prior, "G", "delivery", can_pause=True) == prior
    assert _adjust(prior, "C2", "both", can_pause=True) == replace(
        prior, gap_after_ms=500
    )
    assert _adjust(
        replace(prior, text="Who?"), "G", "delivery", can_pause=True
    ).direction.startswith("Ask with cool")


def test_review_only_can_compare_verified_takes_without_running_qwen(
    reading: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, args = reading
    weights = tmp_path / "native"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    monkeypatch.setattr(
        NativeWhisper, "_batch", lambda *_: ["Rain fell.", "He laughed.", "She."]
    )
    result = invoke_json(
        *args[:6],
        "--chapter",
        "1",
        "--review-only",
        "--whisper-bin",
        sys.executable,
        "--whisper-model",
        str(weights),
    )
    assert (
        result["review"]["differences"]
        == result["reference_review"]["differences"]
        == 1
    )
    assert result["review"]["cached"] == 0
    assert result["reference_review"]["cached"] == 3
    assert result["reference_review"]["passages"] == result["review"]["passages"]
    assert not (tmp_path / "draft.tts.md").exists()


@pytest.mark.parametrize(
    ("tempo", "gap", "flags"),
    [
        (105, 240, ()),
        (195, 1050, ()),
        (196, 239, ("fast_reading", "short_gap")),
        (104, 1051, ("slow_reading", "long_gap")),
        (None, None, ()),
    ],
)
def test_pace_thresholds(
    tempo: int | None, gap: int | None, flags: tuple[str, ...]
) -> None:
    assert _flags(Differences(0, 0, 1), tempo, gap) == flags
    assert _flags(Differences(0, 0, 2), tempo, gap) == (
        "multiple_substitutions",
        *flags,
    )


def test_estimated_rate_excludes_quiet_edges_and_short_or_non_english_text() -> None:
    clip = Clip("a", "One two three four five six seven eight nine ten.", 0, 5)
    assert _tempo(clip, (0.5, 4.5), "en-GB") == 150
    assert _tempo(clip, (0.5, 4.5), "fr") is None
    assert _tempo(clip, None, "en") is None
    assert _tempo(replace(clip, text="No."), (0.5, 4.5), "en") is None
    passage = {
        "text": clip.text,
        "before": "",
        "after": "",
        "direction": "Quiet.",
        "flags": ("fast_reading", "long_gap"),
        "wpm": 212,
        "gap_ms": 1250,
        "pickup": True,
    }
    prompt = _prompt(passage, "", focus="both")
    assert "212 words per minute" in prompt and "1250 ms" in prompt
    assert "Quiet." in prompt and "S. Ease" in prompt


def test_review_flags_detached_audio_even_when_all_words_match(
    reading: tuple[Path, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline, args = reading
    chapter = tmp_path / "chapter.wav"
    with wave.open(str(chapter), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        # 300 ms body, 600 ms quiet, 100 ms cutoff. Subsequent clips stay clean.
        out.writeframes(b"\0\x10" * 4800 + bytes(19200) + b"\0\x10" * 1600)
        out.writeframes(bytes(64000))
    data = json.loads(timeline.read_text())
    data["raw_sha256"] = sha256_file(chapter)
    timeline.write_text(json.dumps(data))
    model = tmp_path / "whisper"
    model.mkdir()
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(
        NativeWhisper, "_batch", lambda *_: ["Rain fell.", "He laughed.", "She waited."]
    )
    flags = ["--whisper-bin", sys.executable, "--whisper-model", str(model)]
    review = invoke_json(*args[:4], "--chapter", "1", "--review-only", *flags)["review"]
    assert review["differences"] == 0 and review["selected"] == 1
    (passage,) = review["passages"]
    assert passage["flags"] == ["detached_ending"]
    assert passage["id"] == data["chunks"][0]["id"]

    def suggest(_director: LocalDirector, job: dict[str, Any]) -> dict[str, str]:
        (scene,) = job["passages"]
        assert scene["decision"] == "delivery"
        assert scene["flags"] == ("detached_ending",)
        return {scene["id"]: "R"}

    monkeypatch.setattr(LocalDirector, "suggest", suggest)
    result = invoke_json(*args, *flags, "--only-flagged", "--focus", "both")
    assert result["directions"] == 1 and result["gaps"] == 0
    assert result["review"]["cached"] == 3
