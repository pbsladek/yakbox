from __future__ import annotations

import json
import tomllib
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import override

import pytest
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox._clone import clone_file
from yakbox._files import sha256_file
from yakbox.audio import inspect_audio
from yakbox.audio.pcm import decode_pcm
from yakbox.audiobook import backend, release_storage
from yakbox.speech import SpeechArtifact, SpeechSynthesisRequest, TextToSpeechService
from yakbox.speech.services import FakeSpeechService


def _voice_test_manifest(book_workspace: Path) -> Path:
    manifest = book_workspace / "yakbox.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("""
[voices.mara]
display_name = "Mara"
rights_basis = "not_applicable"

[profiles.mara]
backend = "fake"
voice = "mara"
sample_rate = 16000

[characters.narrator]
profile = "default"

[characters.mara]
profile = "mara"
""")
    (book_workspace / "source/book.md").write_text(
        "# First {#first}\n\nThe narrator opens the story.\n\n"
        "<!-- yakbox:speech:speaker name=mara -->\n\n"
        "Mara speaks on a different channel.\n\n"
        "# Second {#second}\n\nThe narrator closes the book.\n"
    )
    return manifest


def test_role_mix_preserves_raw_audio_and_stereo_delivery(book_workspace: Path) -> None:
    manifest = _voice_test_manifest(book_workspace)
    args = ("build", "--manifest", str(manifest))
    invoke_json(*args)
    base = book_workspace / "build/yakbox"
    first_raw = base / "raw/first.wav"
    before = sha256_file(first_raw)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("""
[characters.mara.mix]
gain_db = -9
bass_db = 2
treble_db = -3
pan = 1
""")
    validate_contract("audiobook-manifest", tomllib.loads(manifest.read_text()))
    result = invoke_json("release", "publish", "--build", *args[1:], "--cache-only")
    assert "first:synthesize" in result["build"]["reused_nodes"]
    assert "second:synthesize" in result["build"]["reused_nodes"]
    assert "first:master" not in result["build"]["reused_nodes"]
    assert sha256_file(first_raw) == before
    for chapter in ("first", "second"):
        for path in (
            base / f"mastered/{chapter}.wav",
            base / f"release/mp3/{chapter}.mp3",
        ):
            assert inspect_audio(path).channels == 2

    timeline_path = book_workspace / ".yakbox/assemblies/default/first.json"
    timeline = json.loads(timeline_path.read_bytes())
    mara = next(chunk for chunk in timeline["chunks"] if chunk["speaker"] == "mara")
    with wave.open(str(base / "mastered/first.wav"), "rb") as reader:
        reader.setpos(
            mara["start_frame"] * reader.getframerate() // timeline["sample_rate"] + 100
        )
        samples = decode_pcm(reader.readframes(500), reader.getsampwidth())
    assert max(map(abs, samples[1::2])) > max(map(abs, samples[::2])) * 500

    snapshot = Path(result["release_manifest"])
    m4b = invoke_json(
        "release",
        "assemble",
        "--manifest",
        str(manifest),
        "--release",
        snapshot.parent.name,
    )
    assert inspect_audio(Path(m4b["path"])).channels == 2


def test_release_uses_prior_verified_extents_and_keeps_snapshots_independent(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, other = book_workspace / "probe", book_workspace / "probe-copy"
    probe.write_bytes(b"clone support probe")
    if not clone_file(probe, other):
        pytest.skip("This filesystem does not support file cloning")
    manifest = str(book_workspace / "yakbox.toml")
    first = Path(
        invoke_json("release", "publish", "--build", "--manifest", manifest)[
            "release_manifest"
        ]
    )
    sources: list[Path] = []
    native_clone = release_storage.clone_file

    def traced_clone(source: Path, destination: Path) -> bool:
        sources.append(source)
        return native_clone(source, destination)

    monkeypatch.setattr(release_storage, "clone_file", traced_clone)
    second = Path(
        invoke_json("release", "publish", "--manifest", manifest)["release_manifest"]
    )
    second_record = json.loads(second.read_bytes())
    validate_contract("audiobook-release", second_record)
    assert second_record["storage"]["copied_audio_bytes"] == 0
    assert second_record["storage"]["shared_audio_bytes"] == (
        second_record["statistics"]["wav_bytes"]
        + second_record["statistics"]["mp3_bytes"]
    )
    original = first.parent / "wav/0001-chapter-one.wav"
    clone = second.parent / "wav/0001-chapter-one.wav"
    digest = sha256_file(original)
    assert original in sources
    assert clone.stat().st_ino != original.stat().st_ino
    clone.write_bytes(b"Modified snapshot")
    assert sha256_file(original) == digest
    third = Path(
        invoke_json("release", "publish", "--manifest", manifest)["release_manifest"]
    )
    assert sha256_file(third.parent / "wav/0001-chapter-one.wav") == digest


def test_release_falls_back_to_a_verified_copy(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        release_storage, "clone_file", lambda _source, _destination: False
    )
    path = Path(
        invoke_json(
            "release",
            "publish",
            "--build",
            "--manifest",
            str(book_workspace / "yakbox.toml"),
        )["release_manifest"]
    )
    document = json.loads(path.read_bytes())
    assert document["storage"]["shared_audio_bytes"] == 0
    assert document["storage"]["copied_audio_bytes"] == (
        document["statistics"]["wav_bytes"] + document["statistics"]["mp3_bytes"]
    )
    reference = book_workspace / "build/yakbox/mastered/0001-chapter-one.wav"
    assert sha256_file(path.parent / "wav/0001-chapter-one.wav") == sha256_file(
        reference
    )


def test_eta_uses_recent_successful_work_and_current_cache_for_build_and_queue(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write('\nthrough_stage = "master"\n')
    cold = invoke_json("plan", "--manifest", str(manifest))["preflight"][
        "time_estimate"
    ]
    assert cold["upper_seconds"] is None
    assert "speech generation" in cold["missing_stages"]
    baseline = invoke_json("build", "--manifest", str(manifest))
    history = book_workspace / ".yakbox/runs" / baseline["run_id"] / "performance.json"
    report = json.loads(history.read_bytes())
    report["node_seconds"] = {
        "0001-chapter-one:synthesize": 8.0,
        "0001-chapter-one:master": 2.0,
    }
    history.write_text(json.dumps(report))
    warm = invoke_json("plan", "--manifest", str(manifest))["preflight"][
        "time_estimate"
    ]
    assert warm["upper_seconds"] == 0
    source = book_workspace / "source/book.md"
    source.write_text(
        source.read_text().replace("A very short opening.", "A different opening.")
    )
    predicted = invoke_json("plan", "--manifest", str(manifest))["preflight"][
        "time_estimate"
    ]
    assert predicted["sample_runs"] == 1
    assert predicted["missing_stages"] == []
    assert predicted["lower_seconds"] == pytest.approx(4.5)
    assert predicted["upper_seconds"] == pytest.approx(8.1)
    queue = book_workspace / "queue.json"
    args = ("queue", "--file", str(queue))
    invoke_json(*args, "add", "--manifest", str(manifest))
    queued = invoke_json(*args, "list", "--estimate")
    assert queued["time_estimate"] == predicted
    assert queued["job_time_estimates"][0]["estimate"] == predicted
    invoke_json(*args, "run")
    assert (
        invoke_json(*args, "list", "--estimate")["time_estimate"]["upper_seconds"] == 0
    )


def test_spoken_locale_flows_into_synthesis_and_reuses_unaffected_chapters(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    class ReadAloud(FakeSpeechService):
        @override
        async def synthesize_to_file(
            self,
            request: SpeechSynthesisRequest,
            destination: Path,
            *,
            overwrite: bool = False,
        ) -> SpeechArtifact:
            seen.append(request.text)
            return await super().synthesize_to_file(
                request, destination, overwrite=overwrite
            )

    @asynccontextmanager
    async def open_service(
        *_args: object, **_kwargs: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield ReadAloud()

    monkeypatch.setattr(backend, "open_speech_backend", open_service)
    manifest = book_workspace / "yakbox.toml"
    source = book_workspace / "source/book.md"
    original = (
        "# Opening {#first}\n\nDr. Vale paid £1.20 for 2 kg.\n\n"
        "# Closing {#last}\n\nThe train left."
    )
    source.write_text(original)
    args = ("build", "--manifest", str(manifest), "--through", "synthesize")
    invoke_json(*args)
    assert any("£1.20" in item for item in seen)
    seen.clear()
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write('\nspoken_locale = "en-GB"\n')
    output = invoke_json(*args)
    assert "last:synthesize" in output["reused_nodes"]
    assert seen == ["Doctor Vale paid one pound and twenty pence for two kilograms."]
    assert source.read_text() == original
