"""Exercise routed Drama 3 scripts and measured mastering with offline doubles."""

import io
import json
import shutil
import sys
import tomllib
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox._files import sha256_file
from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.direction import LocalDirector, _pickup_answer
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.tts_markdown import load_tts_markdown
from yakbox.speech.native_whisper import NativeWhisper
from yakbox.speech.qwen_director_worker import _prompt


@pytest.fixture
def project(tmp_path: Path) -> Path:
    source = Path(__file__).parents[2] / "examples/tiny-book"
    for name in ("yakbox.cast.toml", "cast.md", "cast.drama3.tts.md"):
        shutil.copyfile(source / name, tmp_path / name)
    path = tmp_path / "yakbox.cast.toml"
    validate_contract("audiobook-manifest", tomllib.loads(path.read_text()))
    return path


def _serve(http_request: httpx.Request) -> httpx.Response:
    text = json.loads(http_request.content)["input"]
    level = 900 if "here?" in text else 2600
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 44100, 0, "NONE", ""))
        out.writeframes(
            (
                level.to_bytes(2, "little") * 16
                + (-level).to_bytes(2, "little", signed=True) * 16
            )
            * 1000
        )
    return httpx.Response(200, content=buf.getvalue())


def _build(path: Path) -> None:
    with respx.mock() as router:
        route = router.post("http://127.0.0.1:8000/v1/audio/speech").mock(
            side_effect=_serve
        )
        invoke_json("build", "--manifest", str(path))
        assert route.call_count == 4
        texts = [json.loads(c.request.content)["input"] for c in route.calls]
        assert "[Quietly, curious and a little wary.] Who left this here?" in texts
        assert all("she asked" not in t for t in texts)


def test_shared_template_does_not_weaken_per_profile_validation(project: Path) -> None:
    loaded = load_manifest(project)
    assert (
        loaded.profile("story").tts_markdown is loaded.profile("traveler").tts_markdown
    )
    args = (
        "project",
        "tts-markdown",
        "--manifest",
        str(project),
        "--out",
        "new.tts.md",
    )
    assert invoke_json(*args, "--all-profiles")["chunks"] == 4
    entries = load_tts_markdown(project.parent / "new.tts.md").passages
    node = prepare_build(loaded).nodes[0]
    assert tuple(v.text for v in entries.values()) == node.chunks
    error = invoke_json(*args, "--all-profiles", "--profile", "story", expect=1)
    assert "either" in error["message"]
    project.write_text(
        project.read_text().replace('tts_markdown = "cast.drama3.tts.md"', "", 1)
    )
    assert (
        "Unknown TTS Markdown chunk"
        in invoke_json("plan", "--manifest", str(project), expect=1)["message"]
    )


def test_cast_director_preserves_voices_and_does_not_act_on_quoted_actions(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build(project)

    def suggest(_director: LocalDirector, job: dict[str, Any]) -> dict[str, str]:
        first, middle, last = job["passages"]
        assert [first["speaker"], middle["speaker"], last["speaker"]] == [
            "traveler",
            "narrator",
            "traveler",
        ]
        assert "narrator: The traveler" in first["before"]
        assert "she asked quietly." in first["attribution"]
        assert "traveler: He laughed" in middle["after"]
        assert last["direction"].startswith("Young woman")
        assert "point_cue" not in last
        prompt = _prompt(first, "")
        assert "Direct only the traveler" in prompt
        assert "U. Return to quiet" not in prompt
        return {first["id"]: "G2", middle["id"]: "A0", last["id"]: "Q0"}

    monkeypatch.setattr(LocalDirector, "suggest", suggest)
    result = invoke_json(
        "project",
        "direct",
        "--manifest",
        str(project),
        "--chapter",
        "1",
        "--model",
        str(project.parent),
        "--python",
        sys.executable,
        "--focus",
        "both",
        "--point-cues",
        "--out",
        "draft.tts.md",
    )
    assert result["point_cues"] == 0 and result["directions"] == 1
    draft = load_tts_markdown(project.parent / "draft.tts.md")
    opening, reply, _, last = draft.passages.values()
    assert opening.keep and reply.direction.startswith("Ask with cool confidence")
    assert last.text.startswith("He laughed") and not last.direction
    project.write_text(
        project.read_text().replace("cast.drama3.tts.md", "draft.tts.md")
    )
    assert len(prepare_build(load_manifest(project)).nodes[0].chunks) == 4


def test_short_character_substitution_is_reviewable_before_a_pickup(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for path in (project.parent / "cast.md", project.parent / "cast.drama3.tts.md"):
        path.write_text(path.read_text().replace("Who left this here?", "Who?"))
    # Export new anchors after the manuscript edit.
    project.write_text(
        project.read_text().replace('tts_markdown = "cast.drama3.tts.md"', "")
    )
    _build_short(project)
    model = project.parent / "weights"
    model.mkdir()
    (model / "weights.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(
        NativeWhisper,
        "_batch",
        lambda *_: [
            "The traveler turned the key.",
            "You?",
            "A second key lay in the box.",
            "He laughed when I asked for a spare.",
        ],
    )
    data = invoke_json(
        "project",
        "direct",
        "--manifest",
        str(project),
        "--chapter",
        "1",
        "--review-only",
        "--whisper-bin",
        sys.executable,
        "--whisper-model",
        str(model),
    )
    item = next(v for v in data["review"]["passages"] if v["differences"]["changed"])
    assert "short_reply_substitution" in item["flags"]
    assert _pickup_answer("R", tuple(item["flags"]), "delivery") == "R"
    assert "traveler" not in json.dumps(data)


def _build_short(project: Path) -> None:
    with respx.mock() as router:
        router.post("http://127.0.0.1:8000/v1/audio/speech").mock(side_effect=_serve)
        invoke_json("build", "--manifest", str(project))


def test_cast_balance_reuses_synthesis_and_timing(project: Path) -> None:
    _build(project)
    node = prepare_build(load_manifest(project)).nodes[0]
    original = sha256_file(node.output)
    master = project.parent / "build/cast/mastered" / node.output.name
    mixed = sha256_file(master)
    project.write_text(
        project.read_text().replace(
            "match_cast_levels = true", "match_cast_levels = false"
        )
    )
    result = invoke_json("build", "--cache-only", "--manifest", str(project))
    assert node.id in result["reused_nodes"]
    assert f"{node.chapter_id}:master" not in result["reused_nodes"]
    assert sha256_file(node.output) == original and sha256_file(master) != mixed
