import io
import json
import shutil
import wave
from pathlib import Path

import httpx
import pytest
import respx
from tests.support.cli import invoke_json

from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.planner import PlanNode
from yakbox.audiobook.tts_markdown import load_tts_markdown
from yakbox.errors import ValidationError

_EXAMPLE = Path(__file__).parents[2] / "examples/tiny-book"
_HEADER = "## 0001-the-parcel/bf32c2066317a482052aeebb"
_TEXT = "Mara found a parcel marked Yakbox outside her door."


def _project(tmp_path: Path) -> Path:
    shutil.copytree(_EXAMPLE / "source", tmp_path / "source")
    for name in ("yakbox.drama3.toml", "the-parcel.drama3.tts.md"):
        shutil.copyfile(_EXAMPLE / name, tmp_path / name)
    path = tmp_path / "yakbox.drama3.toml"
    with path.open("a") as stream:
        stream.write('\n[profiles.original]\nbackend="chatterbox-local"\n')
    return path


def test_edition_keeps_words_and_original_cache_and_changes_only_one_take(
    tmp_path: Path,
) -> None:
    path = _project(tmp_path)
    script = tmp_path / "the-parcel.drama3.tts.md"

    def node(profile: str) -> PlanNode:
        return prepare_build(load_manifest(path), profile_override=profile).nodes[0]

    before, original = node("drama3"), node("original")
    script.write_text(f"{_HEADER}\n\n> Direction: dryly\n\n[laughs] {_TEXT}\n")
    after = node("drama3")
    assert after.chunks == before.chunks
    assert after.chunk_ids == before.chunk_ids
    assert after.fingerprint != before.fingerprint
    assert node("original").fingerprint == original.fingerprint
    assert tuple(after.iter_parts())[1:] == tuple(before.iter_parts())[1:]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(bytes(44100))
    with respx.mock() as router:
        route = router.post("http://127.0.0.1:8000/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=buffer.getvalue())
        )
        invoke_json(
            "preview", "--manifest", str(path), "--chapter", "1", "--lines", "3-3"
        )
    assert (
        json.loads(route.calls.last.request.content)["input"]
        == f"[dryly] [laughs] {_TEXT}"
    )


def test_export_writes_canonical_template_without_overwriting(tmp_path: Path) -> None:
    path = _project(tmp_path)
    args = (
        "project",
        "tts-markdown",
        "--manifest",
        str(path),
        "--chapter",
        "1",
        "--out",
        "new.tts.md",
    )
    assert invoke_json(*args)["chunks"] == 2
    script = tmp_path / "new.tts.md"
    assert script.read_text().startswith(f"{_HEADER}\n\n{_TEXT}\n")
    script.write_text("custom")
    assert "exists" in invoke_json(*args, expect=1)["message"]
    assert script.read_text() == "custom"


@pytest.mark.parametrize(
    "body", ["", "no heading", _HEADER, f"{_HEADER}\none\n{_HEADER}\ntwo"]
)
def test_malformed_edition_is_rejected(tmp_path: Path, body: str) -> None:
    path = tmp_path / "bad.tts.md"
    path.write_text(body)
    with pytest.raises(ValidationError):
        load_tts_markdown(path)


@pytest.mark.parametrize("text", ["different words", f"[unknown] {_TEXT}"])
def test_invalid_performance_text_fails_before_render(
    tmp_path: Path, text: str
) -> None:
    path = _project(tmp_path)
    (tmp_path / "the-parcel.drama3.tts.md").write_text(f"{_HEADER}\n{text}")
    with pytest.raises(ValidationError, match="TTS Markdown"):
        prepare_build(load_manifest(path))


def test_original_rejects_drama_controls_and_accepts_own_punctuation(
    tmp_path: Path,
) -> None:
    path = _project(tmp_path)
    with path.open("a") as stream:
        stream.write('tts_markdown = "original.tts.md"\n')
    script = tmp_path / "original.tts.md"
    for text in (
        f"[sighs] {_TEXT}",
        f"> Direction: softly\n{_TEXT}",
        f"> Gap after: 500ms\n{_TEXT}",
    ):
        script.write_text(f"{_HEADER}\n{text}\n")
        with pytest.raises(ValidationError):
            prepare_build(load_manifest(path), profile_override="original")
    script.write_text(f"{_HEADER}\n{_TEXT.replace('parcel', 'parcel,')}\n")
    assert (
        prepare_build(load_manifest(path), profile_override="original")
        .nodes[0]
        .chunks[0]
        == _TEXT
    )


def test_stale_anchor_fails_on_selected_chapter(tmp_path: Path) -> None:
    path = _project(tmp_path)
    (tmp_path / "the-parcel.drama3.tts.md").write_text(
        f"## 0001-the-parcel/{'0' * 24}\n{_TEXT}"
    )
    with pytest.raises(ValidationError, match="Unknown TTS Markdown chunk"):
        prepare_build(load_manifest(path))


@pytest.mark.parametrize(
    "control",
    [
        "Gap after: -500ms",
        "Gap after: 199ms",
        "Gap after: 2001ms",
        "Gap after: 500",
        "Gap after: 500ms\n> Gap after: 500ms",
        "Keep: yes",
        "Keep: true\n> Keep: true",
    ],
)
def test_unsafe_or_duplicate_controls_fail(tmp_path: Path, control: str) -> None:
    path = tmp_path / "script.tts.md"
    path.write_text(f"{_HEADER}\n> {control}\n{_TEXT}")
    with pytest.raises(ValidationError, match="TTS Markdown"):
        load_tts_markdown(path)


def test_retiming_matches_preview_and_reuses_cached_takes_on_rebuild(
    tmp_path: Path,
) -> None:
    manifest = _project(tmp_path)
    script = tmp_path / "the-parcel.drama3.tts.md"
    args = ("--manifest", str(manifest), "--chapter", "2")
    original = prepare_build(load_manifest(manifest), chapter_selector="2").nodes[0]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(b"\x00\x10\x00\xf0" * 11025 + bytes(2 * 4410))
    with respx.mock() as router:
        route = router.post("http://127.0.0.1:8000/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=buffer.getvalue())
        )
        preview = invoke_json("preview", *args)["artifact"]
        with wave.open(str(tmp_path / preview["path"]), "rb") as audio:
            frames = audio.getnframes()
        invoke_json("build", *args)
        with wave.open(str(original.output), "rb") as audio:
            assert frames == audio.getnframes() == int(44100 * 1.6)
        assert route.call_count == 4
        script.write_text(script.read_text().replace("500ms", "700ms"))
        changed = prepare_build(load_manifest(manifest), chapter_selector="2").nodes[0]
        assert original.fingerprint != changed.fingerprint
        invoke_json("build", *args)
        assert route.call_count == 4
        with wave.open(str(changed.output), "rb") as audio:
            assert audio.getnframes() == frames + 8820
        timeline = json.loads(
            (tmp_path / ".yakbox/assemblies/default/0002-the-walk.json").read_text()
        )
        assert timeline["chunks"][0]["inserted_pause_after_frames"] == 26460
        assert timeline["chunks"][-1]["end_frame"] == timeline["total_frames"]
