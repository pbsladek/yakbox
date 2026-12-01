from __future__ import annotations

import json
import threading
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner
from tests.schema_helpers import validate_contract

import yakbox.audiobook.backend as backend_module
import yakbox.audiobook.build as build_module
from yakbox.audio import AudioInspection, AudioQualityPolicy
from yakbox.audiobook import build_audiobook, check_release, load_manifest
from yakbox.audiobook import stages as stages_module
from yakbox.audiobook.journal import target_locked
from yakbox.audiobook.status import read_run_history, read_run_progress
from yakbox.cli import main
from yakbox.errors import ArtifactError, BuildError
from yakbox.speech import (
    FakeSpeechService,
    SpeechArtifact,
    SpeechSynthesisRequest,
    TextToSpeechService,
)


class _TerminatedSynthesisService:
    capabilities = FakeSpeechService.capabilities

    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        del destination, overwrite
        raise ProcessLookupError(f"private backend diagnostic: {request.text}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "patched_name"),
    [
        ("synthesize", None),
        ("master", "master_wav"),
        ("encode_mp3", "encode_mp3"),
        ("inspect", "inspect_chapter"),
    ],
)
async def test_failure_at_every_build_stage_is_journaled_and_resumable(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    patched_name: str | None,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    service: TextToSpeechService = (
        _TerminatedSynthesisService() if stage == "synthesize" else FakeSpeechService()
    )

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    owner = build_module if patched_name == "inspect_chapter" else stages_module
    original: Callable[..., object] | None = None
    if patched_name is not None:
        original = getattr(owner, patched_name)

        def terminated(*_args: object, **_kwargs: object) -> None:
            raise ProcessLookupError(f"simulated {stage} process termination")

        monkeypatch.setattr(owner, patched_name, terminated)

    updates: list[build_module.BuildProgress] = []
    with pytest.raises(BuildError, match="Build failed") as caught:
        await build_audiobook(manifest, progress=updates.append)

    run_directory = next((book_workspace / ".yakbox" / "runs").iterdir())
    events = [
        json.loads(line)
        for line in (run_directory / "journal.ndjson")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    failed = [event for event in events if event["event"] == "node_failed"]
    assert len(failed) == 1
    if stage == "synthesize":
        detail = failed[0]["error"]
        assert "chunk 1" in detail and "io_error" in detail
        assert "private backend diagnostic" not in str(caught.value)
        assert (
            "A very brief opening."
            not in (run_directory / "journal.ndjson").read_text()
        )
        assert [update.error for update in updates if update.error] == [detail]
    assert str(failed[0]["node_id"]).endswith(f":{stage}")
    summary = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert not target_locked(book_workspace / ".yakbox", "default")
    assert not tuple(book_workspace.rglob("*.part"))
    assert not tuple(book_workspace.rglob(".*.chunk-*.wav"))

    @asynccontextmanager
    async def healthy_backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield FakeSpeechService()

    monkeypatch.setattr(backend_module, "open_speech_backend", healthy_backend)
    if patched_name is not None:
        assert original is not None
        monkeypatch.setattr(owner, patched_name, original)

    resumed = await build_audiobook(manifest)
    assert resumed.status == "complete"
    assert resumed.resumed
    assert resumed.run_directory == run_directory
    assert check_release(manifest).complete


@pytest.mark.asyncio
async def test_corrupted_master_is_rejected_then_rebuilt(
    built_book_workspace: Path,
) -> None:
    manifest = load_manifest(built_book_workspace / "yakbox.toml")
    master = next(manifest.target("default").output_root.glob("mastered/*.wav"))
    master.write_bytes(b"corrupted")

    broken = check_release(manifest)
    assert not broken.complete
    assert any("digest mismatch" in issue for issue in broken.issues)

    rebuilt = await build_audiobook(manifest)
    assert rebuilt.status == "complete"
    assert check_release(manifest).complete


@pytest.mark.asyncio
async def test_backend_start_failure_is_visible_and_resumable(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    original = backend_module.open_speech_backend
    backend = BuildError("private diagnostic")

    def unavailable(_name: str, **_options: object) -> None:
        raise backend

    monkeypatch.setattr(backend_module, "open_speech_backend", unavailable)
    with pytest.raises(BuildError, match="private diagnostic"):
        await build_audiobook(manifest, through_stage="synthesize")
    progress = read_run_progress(book_workspace, "default")
    assert progress is not None and progress.state == "failed"
    run = book_workspace / ".yakbox" / "runs" / progress.run_id
    assert "private diagnostic" not in (run / "journal.ndjson").read_text()
    (summary,) = read_run_history(book_workspace, "default")
    assert summary["status"] == "failed"
    validate_contract("audiobook-run", summary)

    monkeypatch.setattr(backend_module, "open_speech_backend", original)
    completed = await build_audiobook(manifest, through_stage="synthesize")
    assert completed.resumed
    assert completed.run_directory == run


def test_release_check_reports_corrupt_sidecars_in_json_cli(
    built_book_workspace: Path,
) -> None:
    manifest_path = built_book_workspace / "yakbox.toml"
    manifest = load_manifest(manifest_path)
    master = next(manifest.target("default").output_root.glob("mastered/*.wav"))
    sidecar = master.with_suffix(".wav.artifact.json")
    original = json.loads(sidecar.read_bytes())
    cases = (
        (b"[]", "invalid artifact manifest"),
        (b"\xff", "invalid artifact manifest"),
        (
            json.dumps({**original, "logical_voices": False}).encode(),
            "invalid artifact manifest",
        ),
        (
            json.dumps({**original, "path": "wrong.wav"}).encode(),
            "invalid artifact manifest",
        ),
        (json.dumps({**original, "id": "another:master"}).encode(), "stale"),
        (json.dumps({**original, "kind": "raw"}).encode(), "stale"),
        (json.dumps({**original, "dependencies": []}).encode(), "stale"),
        (json.dumps({**original, "size": 1}).encode(), "size mismatch"),
    )
    for payload, issue in cases:
        sidecar.write_bytes(payload)
        check = check_release(manifest, write_manifest=True)
        assert check.release_manifest is None
        assert any(issue in diagnostic for diagnostic in check.issues)
    result = CliRunner().invoke(
        main, ["--json", "release", "check", str(manifest_path)]
    )
    assert result.exit_code == 1, result.output
    report = json.loads(result.output)
    validate_contract("cli-output", report)
    assert report["status"] == "partial_failure"
    assert any("size mismatch" in diagnostic for diagnostic in report["data"]["issues"])


def test_release_snapshot_disk_exhaustion_fails_before_copy(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    target = manifest.target("default")
    master = target.output_root / "mastered" / "chapter.wav"
    delivery = target.output_root / "release" / "mp3" / "chapter.mp3"
    master.parent.mkdir(parents=True)
    delivery.parent.mkdir(parents=True)
    master.write_bytes(b"master")
    delivery.write_bytes(b"delivery")

    class _Usage:
        free = 0

    monkeypatch.setattr(build_module.shutil, "disk_usage", lambda _path: _Usage())
    with pytest.raises(ArtifactError, match="only 0 are free"):
        build_module._validate_release_storage(target, (master, delivery))
    release_root = target.output_root / "release"
    assert {path.name for path in release_root.iterdir() if path.is_dir()} == {"mp3"}


@pytest.mark.asyncio
@pytest.mark.parametrize("slots", [1, 2])
async def test_final_inspections_share_media_budget_after_speech_release(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch, slots: int
) -> None:
    config = book_workspace / "yakbox.toml"
    config.write_text(config.read_text() + f"media_concurrency = {slots}\n")
    released = threading.Event()
    rendezvous = threading.Barrier(slots)
    lock = threading.Lock()
    active = 0
    inspect = stages_module.inspect_audio
    inspected: list[str] = []

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        try:
            yield FakeSpeechService()
        finally:
            released.set()

    def inspect_file(path: Path, *, quality: AudioQualityPolicy) -> AudioInspection:
        nonlocal active
        assert released.is_set()
        with lock:
            active += 1
            assert active <= slots
            inspected.append(path.suffix)
        try:
            rendezvous.wait(timeout=5)
            return inspect(path, quality=quality)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    monkeypatch.setattr(stages_module, "inspect_audio", inspect_file)
    await build_audiobook(load_manifest(config))
    assert sorted(inspected) == [".mp3", ".wav"]
    report = next((book_workspace / "build/yakbox/reports").glob("*.inspection.json"))
    assert [
        Path(row["path"]).suffix
        for row in json.loads(report.read_text())["inspections"]
    ] == [".wav", ".mp3"]
