from __future__ import annotations

import json
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import ClassVar, override

import pytest
from tests.support.short_speech import LongFakeSpeechService, WindowAligner

from yakbox.audiobook import alignment, backend, build_audiobook, load_manifest
from yakbox.audiobook.artifacts import artifact_metadata_path
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest

_LINES = (
    ("wren", "The lantern is beside the door."),
    ("mara", "Stay here."),
    ("wren", "The train is leaving the station."),
)


class RecordingSpeech(LongFakeSpeechService):
    voice_levels: ClassVar[dict[str, int]] = {
        "narrator": 800,
        "mara": 1600,
        "wren": 2400,
    }

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        self.calls.append((request.text, request.voice))
        return await super().synthesize_to_file(
            request, destination, overwrite=overwrite
        )


@pytest.fixture
def speech(monkeypatch: pytest.MonkeyPatch) -> RecordingSpeech:
    service = RecordingSpeech()

    @asynccontextmanager
    async def open_backend(
        name: str, **_options: object
    ) -> AsyncGenerator[RecordingSpeech]:
        assert name == "fake"
        yield service

    monkeypatch.setattr(backend, "open_speech_backend", open_backend)
    return service


def _cast_project(
    workspace: Path, *, single_voice: bool, tagged: bool, strategy: str
) -> Path:
    path = workspace / "yakbox.toml"
    target = "[targets.default]"
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            target, f"{target}\nsingle_voice = {str(single_voice).lower()}"
        ),
        encoding="utf-8",
    )
    with path.open("a", encoding="utf-8") as manifest:
        manifest.write('[characters.narrator]\nprofile = "default"\n')
        for name in ("mara", "wren"):
            manifest.write(
                f'\n[voices.{name}]\ndisplay_name = "{name.title()}"\n'
                'rights_basis = "not_applicable"\n'
                f'[profiles.{name}]\nbackend = "fake"\nvoice = "{name}"\n'
                f'[characters.{name}]\nprofile = "{name}"\n'
            )
        manifest.write(
            f'\n[short_utterances]\nstrategy = "{strategy}"\n'
            "candidate_count = 2\nprefer_natural_context = false\n"
            "minimum_pause_ms = 100\nminimum_edge_silence_ms = 0\n"
            "pre_roll_ms = 20\npost_roll_ms = 20\nautomatic_join_inspection = false\n"
        )
    paragraphs = [
        f"<!-- yakbox:speech:speaker name={speaker} -->\n\n{text}" if tagged else text
        for speaker, text in _LINES
    ]
    (workspace / "source/book.md").write_text(
        "# Platform {#platform}\n\n" + "\n\n".join(paragraphs) + "\n",
        encoding="utf-8",
    )
    return path


def _chapter_voice_levels(workspace: Path, raw: Path) -> list[int]:
    (timeline,) = (workspace / ".yakbox/assemblies/default").glob("*.json")
    chunks = json.loads(timeline.read_bytes())["chunks"]
    with wave.open(str(raw), "rb") as wav:
        levels = []
        for chunk in chunks:
            wav.setpos((chunk["start_frame"] + chunk["end_frame"]) // 2)
            levels.append(int.from_bytes(wav.readframes(1), "little", signed=True))
        return levels


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("single_voice", "tagged", "strategy"),
    [
        pytest.param(True, False, "direct", id="narrator-plain-direct"),
        pytest.param(True, True, "context_extract", id="narrator-tagged-context"),
        pytest.param(False, False, "context_extract", id="cast-plain-context"),
        pytest.param(False, True, "direct", id="cast-tagged-direct"),
        pytest.param(False, True, "context_extract", id="cast-tagged-context"),
    ],
)
async def test_cast_routing_from_fresh_and_cached_chunks(
    book_workspace: Path,
    speech: RecordingSpeech,
    monkeypatch: pytest.MonkeyPatch,
    *,
    single_voice: bool,
    tagged: bool,
    strategy: str,
) -> None:
    aligner = WindowAligner()
    monkeypatch.setattr(
        alignment, "open_local_aligner", lambda *_args, **_kwargs: aligner
    )
    path = _cast_project(
        book_workspace, single_voice=single_voice, tagged=tagged, strategy=strategy
    )
    manifest = load_manifest(path)
    cold = await build_audiobook(manifest, through_stage="synthesize")
    for speaker, line in _LINES:
        voices = {
            voice
            for text, voice in speech.calls
            if line.rstrip(".").lower() in text.lower()
        }
        assert voices == {speaker if tagged and not single_voice else "narrator"}
    assert (aligner.calls > 0) == (strategy == "context_extract")
    (raw,) = cold.artifacts
    levels = [
        speech.voice_levels[speaker if tagged and not single_voice else "narrator"]
        for speaker, _line in _LINES
    ]
    assert _chapter_voice_levels(book_workspace, raw.path) == levels
    raw.path.unlink()
    artifact_metadata_path(raw.path).unlink()
    speech.calls.clear()
    prior_alignments = aligner.calls
    warm = await build_audiobook(manifest, through_stage="synthesize")
    (rebuilt,) = warm.artifacts
    assert warm.reused_nodes == ()
    assert speech.calls == []
    assert aligner.calls == prior_alignments
    assert _chapter_voice_levels(book_workspace, rebuilt.path) == levels
    assert rebuilt.sha256 == raw.sha256
    assert rebuilt.logical_voices == raw.logical_voices


@pytest.mark.asyncio
async def test_character_voice_change_reuses_unaffected_chapter_and_chunks(
    book_workspace: Path, speech: RecordingSpeech
) -> None:
    path = _cast_project(
        book_workspace, single_voice=False, tagged=True, strategy="direct"
    )
    with (book_workspace / "source/book.md").open("a", encoding="utf-8") as source:
        source.write("\n# Departure {#departure}\n\nThe station slowly fell silent.\n")
    before = await build_audiobook(load_manifest(path))
    assert before.status == "complete"
    assert ("Stay here.", "mara") in speech.calls
    path.write_text(path.read_text().replace('voice = "mara"', 'voice = "narrator"'))
    speech.calls.clear()

    after = await build_audiobook(load_manifest(path))

    assert after.status == "complete"
    assert speech.calls == [("Stay here.", "narrator")]
    assert set(after.reused_nodes) == {
        f"departure:{stage}"
        for stage in ("synthesize", "master", "encode_mp3", "inspect")
    }
