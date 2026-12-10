from __future__ import annotations

import asyncio
import hashlib
import json
import tomllib
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import pytest
from tests.schema_helpers import validate_contract

import yakbox.audiobook.alignment as alignment_module
import yakbox.audiobook.backend as backend_module
import yakbox.audiobook.build as build_module
from yakbox.audio.crop import SpeechRegion
from yakbox.audiobook import (
    AudiobookManifest,
    BuildStage,
    CharacterRole,
    apply_cache_cleanup,
    apply_cleanup,
    assemble_release,
    audition_audiobook,
    build_audiobook,
    check_release,
    diff_releases,
    inventory_artifacts,
    inventory_synthesis_cache,
    load_manifest,
    plan_cache_cleanup,
    plan_cleanup,
    preflight_audiobook_build,
    preview_audiobook,
    restore_trash,
    select_build_chapters,
)
from yakbox.audiobook import stages as stages_module
from yakbox.audiobook import synthesis as synthesis_module
from yakbox.audiobook.artifacts import ArtifactKind, repair_artifact_metadata
from yakbox.audiobook.backend import chunk_chatterbox
from yakbox.audiobook.journal import target_locked
from yakbox.audiobook.planner import ChunkRoute, PlanNode, plan_audiobook
from yakbox.audiobook.shards import (
    export_shard_manifests,
    verify_shard_manifests,
)
from yakbox.audiobook.sources import (
    AttributionContext,
    AttributionContextPosition,
    AttributionTagKind,
    normalize_sources,
)
from yakbox.audiobook.status import read_run_progress
from yakbox.errors import BuildError, ValidationError
from yakbox.speech import (
    BackendCapabilities,
    ChatterboxSynthesisOptions,
    FakeSpeechService,
    SpeechArtifact,
    SpeechSynthesisRequest,
    TextToSpeechService,
)
from yakbox.speech.alignment import AlignmentResult, AlignmentToken, lexical_tokens
from yakbox.speech.analysis_migration import (
    build_migrated_manifest,
    preview_manifest_migration,
)
from yakbox.speech.short_utterances import CarrierRecipe


def test_chatterbox_chunk_seeds_are_stable_and_distinct() -> None:
    options = ChatterboxSynthesisOptions(seed=42)

    first = chunk_chatterbox(
        options, chapter_id="chapter", chunk_index=1, text="First."
    )
    repeated = chunk_chatterbox(
        options, chapter_id="chapter", chunk_index=1, text="First."
    )
    second = chunk_chatterbox(
        options, chapter_id="chapter", chunk_index=2, text="Second."
    )

    assert first == repeated
    assert first is not None and second is not None
    assert first.seed != second.seed


def test_short_utterance_retry_profile_changes_candidate_seed_material(
    book_template: Path,
) -> None:
    original = load_manifest(book_template / "yakbox.toml")
    manifest = replace(original, characters=(CharacterRole("liora", "Liora", "liora"),))
    default_profile = replace(original.profiles[0], name="narrator")
    request = SpeechSynthesisRequest(
        text="Micah Levi,",
        voice="caro-davy",
        chatterbox=ChatterboxSynthesisOptions(seed=4_321),
    )

    ordinary = synthesis_module._short_utterance_seed_material(
        manifest,
        ChunkRoute("liora", "liora", seed=42),
        default_profile,
        request,
        chapter_id="chapter",
        chunk_index=46,
    )
    retry = synthesis_module._short_utterance_seed_material(
        manifest,
        ChunkRoute("liora", "liora-retry", seed=43),
        default_profile,
        request,
        chapter_id="chapter",
        chunk_index=46,
    )

    assert ordinary == "chapter:46"
    assert retry == "chapter:46:profile=liora-retry:seed=4321"


def test_short_utterance_context_prefers_stripped_tags_at_the_dialogue_edge() -> None:
    route = ChunkRoute("wren", "wren")
    node = PlanNode(
        id="one:synthesize",
        stage=BuildStage.SYNTHESIZE,
        chapter_id="one",
        fingerprint="a" * 64,
        dependencies=(),
        output=Path("one.wav"),
        chunks=("He stayed beside the sealed door.", "No.", "Leave it alone."),
        chunk_routes=(route, route, route),
    )
    context = (
        AttributionContext(
            "Wren said.",
            AttributionTagKind.PURE,
            AttributionContextPosition.AFTER,
        ),
    )

    previous, following = synthesis_module._short_utterance_context(
        node,
        1,
        route,
        context,
    )

    assert previous == "He stayed beside the sealed door."
    assert following == "Wren said. Leave it alone."


class _ChapterVerificationAligner:
    def __init__(self, *, mismatch: bool = False) -> None:
        self.mismatch = mismatch
        self.fingerprint = "v" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> AlignmentResult:
        del audio, language
        words = lexical_tokens(expected_text)
        if self.mismatch:
            words = ("wrong",)
        tokens = tuple(
            AlignmentToken(word, index * 0.05, index * 0.05 + 0.04, 0.99)
            for index, word in enumerate(words)
        )
        return AlignmentResult(
            tokens=tokens,
            speech_regions=(SpeechRegion(0.0, max(0.05, len(words) * 0.05)),),
            backend="fake-whisper",
            model="fake",
            fingerprint=self.fingerprint,
            transcript=" ".join(words),
        )

    async def align_window(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
        start_seconds: float,
        end_seconds: float,
    ) -> AlignmentResult:
        del start_seconds, end_seconds
        return await self.align(audio, expected_text, language=language)


@pytest.mark.asyncio
async def test_manuscript_verification_is_a_managed_release_gate(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        + "\n[whisper_qa]\nchapter_verification = true\n",
        encoding="utf-8",
    )
    aligner = _ChapterVerificationAligner()
    monkeypatch.setattr(
        alignment_module, "open_local_aligner", lambda *_args, **_kwargs: aligner
    )
    manifest = load_manifest(manifest_path)

    result = await build_audiobook(manifest)
    verification = (
        manifest.target("default").output_root
        / "reports"
        / "0001-chapter-one.manuscript-verification.json"
    )

    assert result.status == "complete"
    assert len(result.artifacts) == 5
    assert verification.is_file()
    assert json.loads(verification.read_text(encoding="utf-8"))["accepted"]
    assert check_release(manifest).complete
    sidecar = verification.with_suffix(".json.artifact.json")
    original = json.loads(sidecar.read_bytes())
    for field, value in (("id", "other:verify_manuscript"), ("dependencies", [])):
        sidecar.write_text(json.dumps({**original, field: value}))
        check = check_release(manifest, write_manifest=True)
        assert check.release_manifest is None
        assert any("stale manuscript verification" in issue for issue in check.issues)


@pytest.mark.asyncio
@pytest.mark.parametrize("verification", [False, True])
async def test_repaired_master_rebuilds_only_its_consumers(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    verification: bool,
) -> None:
    config = book_workspace / "yakbox.toml"
    with (book_workspace / "source/book.md").open("a") as source:
        source.write("\n# Another Chapter\n\nSome different audio.\n")
    if verification:
        with config.open("a") as manifest_file:
            manifest_file.write("\n[whisper_qa]\nchapter_verification=true\n")
    aligner = _ChapterVerificationAligner()
    monkeypatch.setattr(
        alignment_module, "open_local_aligner", lambda *_args, **_kwargs: aligner
    )
    manifest = load_manifest(config)
    first = await build_audiobook(manifest)
    master, other = (r for r in first.artifacts if r.kind is ArtifactKind.MASTER)
    chapter = master.path.stem
    master.path.write_bytes(other.path.read_bytes())
    repaired = repair_artifact_metadata(
        master, root=manifest.target("default").output_root
    )
    assert repaired.sha256 != master.sha256
    release = check_release(manifest, write_manifest=True)
    assert not release.complete and release.release_manifest is None
    pending = {f"{chapter}:encode_mp3", f"{chapter}:inspect"}
    if verification:
        pending.add(f"{chapter}:verify_manuscript")
        with pytest.raises(BuildError, match="prerequisites"):
            await build_audiobook(manifest, from_stage="encode_mp3")
    reusable = {r.id for r in first.artifacts} - pending
    assert set(preflight_audiobook_build(manifest).reusable_node_ids) == reusable
    second = await build_audiobook(manifest)
    assert set(second.reused_nodes) == reusable
    before = {r.id: r for r in first.artifacts}
    after = {r.id: r for r in second.artifacts}
    assert (
        before[f"{chapter}:encode_mp3"].sha256 != after[f"{chapter}:encode_mp3"].sha256
    )
    assert all(after[node].master_sha256 == repaired.sha256 for node in pending)
    assert check_release(manifest, write_manifest=True).complete


@pytest.mark.asyncio
async def test_legacy_delivery_without_master_digest_requires_one_rebuild(
    built_book_workspace: Path,
) -> None:
    manifest = load_manifest(built_book_workspace / "yakbox.toml")
    records = inventory_artifacts(manifest.target("default").output_root).records
    delivery = next(r for r in records if r.kind is ArtifactKind.DELIVERY)
    sidecar = delivery.path.with_suffix(".mp3.artifact.json")
    value = json.loads(sidecar.read_bytes())
    del value["master_sha256"]
    sidecar.write_text(json.dumps(value))
    assert not check_release(manifest).complete
    second = await build_audiobook(manifest)
    assert delivery.id not in second.reused_nodes
    assert check_release(manifest).complete
    third = await build_audiobook(manifest)
    assert delivery.id in third.reused_nodes


@pytest.mark.asyncio
async def test_failed_manuscript_verification_prevents_delivery_encoding(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        + "\n[whisper_qa]\nchapter_verification = true\n",
        encoding="utf-8",
    )
    aligner = _ChapterVerificationAligner(mismatch=True)
    monkeypatch.setattr(
        alignment_module, "open_local_aligner", lambda *_args, **_kwargs: aligner
    )
    manifest = load_manifest(manifest_path)

    with pytest.raises(BuildError, match="Build failed"):
        await build_audiobook(manifest)

    delivery = (
        manifest.target("default").output_root / "release/mp3/0001-chapter-one.mp3"
    )
    assert not delivery.exists()
    release = check_release(manifest)
    assert not release.complete
    assert any("manuscript verification" in issue for issue in release.issues)


@pytest.mark.asyncio
async def test_fake_build_release_resume_and_cleanup(book_workspace: Path) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    first = await build_audiobook(manifest)
    second = await build_audiobook(manifest)
    auditions = await audition_audiobook(manifest, profiles=("default",), text="Hi.")

    assert first.status == "complete"
    assert first.preflight.pending_nodes == 4
    assert first.preflight.storage_sufficient
    assert len(second.reused_nodes) == 4
    assert second.preflight.pending_nodes == 0
    assert second.preflight.change_summary.previous_run_id == first.run_id
    assert len(second.preflight.change_summary.unchanged_nodes) == 4
    release = check_release(manifest, write_manifest=True)
    assert release.complete
    assert len(release.master_wavs) == 1
    assert len(release.delivery_mp3s) == 1
    assert release.release_manifest is not None
    m4b = assemble_release(manifest)
    assert m4b.is_file()
    validate_contract("audiobook-release-check", release.to_dict())
    validate_contract(
        "audiobook-manifest",
        tomllib.loads(manifest.path.read_text(encoding="utf-8")),
    )
    validate_contract(
        "audiobook-plan",
        json.loads((first.run_directory / "plan.json").read_text(encoding="utf-8")),
    )
    assert "A very short opening" not in (first.run_directory / "plan.json").read_text(
        encoding="utf-8"
    )
    validate_contract(
        "audiobook-run",
        json.loads((first.run_directory / "run.json").read_text(encoding="utf-8")),
    )
    _assert_performance_report(first.run_directory)
    for line in (
        (first.run_directory / "journal.ndjson")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        validate_contract("audiobook-journal", json.loads(line))
    validate_contract(
        "audiobook-release",
        json.loads(release.release_manifest.read_text(encoding="utf-8")),
    )
    audition_report = auditions[0].path.parent / "audition.json"
    _assert_audition_input(audition_report, "Hi.", token_count=1)

    inventory = inventory_artifacts(manifest.target("default").output_root)
    assert {item.kind for item in inventory.records} >= {
        ArtifactKind.RAW,
        ArtifactKind.MASTER,
        ArtifactKind.DELIVERY,
        ArtifactKind.RELEASE,
    }
    validate_contract("audiobook-inventory", inventory.to_dict(workspace=manifest.root))
    _assert_output_contracts_and_cleanup(manifest)
    _assert_shards(manifest)


@pytest.mark.asyncio
async def test_internal_v2_migration_runs_real_fake_backend(
    book_workspace: Path,
) -> None:
    preview = preview_manifest_migration(book_workspace / "yakbox.toml")

    result = await build_migrated_manifest(preview)

    assert result.status == "complete"
    assert result.artifacts
    assert preview.draft_manifest["schema_version"] == 2
    assert preview._legacy_manifest.schema_version == 1


def _assert_performance_report(run_directory: Path) -> None:
    performance = json.loads(
        (run_directory / "performance.json").read_text(encoding="utf-8")
    )
    validate_contract("audiobook-performance", performance)
    assert performance["stage_seconds"]["synthesize"] >= 0
    assert performance["synthesis_cache"]["pending_chunks"] >= 1


def _assert_output_contracts_and_cleanup(manifest: AudiobookManifest) -> None:
    for metadata in manifest.target("default").output_root.rglob("*.artifact.json"):
        validate_contract(
            "audiobook-artifact",
            json.loads(metadata.read_text(encoding="utf-8")),
        )
    for report_path in manifest.target("default").output_root.glob(
        "reports/*.inspection.json"
    ):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        validate_contract("audiobook-chapter-inspection", report)
        for inspection in report["inspections"]:
            validate_contract("audio-inspection", inspection)

    cleanup = plan_cleanup(
        manifest.root,
        manifest.target("default").output_root,
        kind=ArtifactKind.RAW,
    )
    assert len(cleanup.candidates) == 1
    validate_contract("audiobook-cleanup-plan", cleanup.to_dict())
    raw = cleanup.candidates[0]
    trash = apply_cleanup(cleanup)
    assert trash.is_dir()
    validate_contract(
        "audiobook-quarantine",
        json.loads((trash / "cleanup.json").read_text(encoding="utf-8")),
    )
    assert not raw.path.exists()
    assert restore_trash(manifest.root, cleanup.cleanup_id) == 1
    validate_contract(
        "audiobook-cleanup-report",
        json.loads((trash / "restored.json").read_text(encoding="utf-8")),
    )
    assert raw.path.is_file()


def _assert_shards(manifest: AudiobookManifest) -> None:
    document = normalize_sources(
        manifest.sources,
        pronunciations=manifest.pronunciations,
    )
    plan = plan_audiobook(manifest, document)
    shards = export_shard_manifests(
        plan,
        manifest.root / ".yakbox" / "shards",
        count=1,
        root=manifest.root,
    )
    assert len(verify_shard_manifests(shards, root=manifest.root)) == 1
    for shard in shards:
        validate_contract(
            "audiobook-shard",
            json.loads(shard.read_text(encoding="utf-8")),
        )


@pytest.mark.asyncio
async def test_build_reports_monotonic_application_progress(
    book_workspace: Path,
) -> None:
    events: list[build_module.BuildProgress] = []

    result = await build_audiobook(
        load_manifest(book_workspace / "yakbox.toml"),
        through_stage="synthesize",
        progress=events.append,
    )

    assert result.status == "complete"
    assert [event.event for event in events] == ["started", "completed"]
    assert [event.completed for event in events] == [0, 1]
    assert all(event.total == 1 for event in events)


@pytest.mark.asyncio
async def test_synthesis_cache_has_safe_inventory_and_explicit_cleanup(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    result = await build_audiobook(manifest, through_stage="synthesize")
    inventory = inventory_synthesis_cache(manifest.root)

    assert result.artifacts[0].path.is_file()
    assert len(inventory.entries) == 2
    assert inventory.invalid_entries == 0
    assert all(entry.pinned for entry in inventory.entries)
    assert all(entry.text_sha256 is not None for entry in inventory.entries)
    assert "Opening line" not in "".join(
        entry.metadata_path.read_text(encoding="utf-8") for entry in inventory.entries
    )
    cleanup = plan_cache_cleanup(manifest.root, max_bytes=0)
    assert cleanup.candidates == ()

    for assembly in (manifest.root / ".yakbox" / "assemblies").glob("**/*.json"):
        assembly.unlink()
    cleanup = plan_cache_cleanup(manifest.root, max_bytes=0)
    assert len(cleanup.candidates) == 2
    assert apply_cache_cleanup(cleanup) == 2
    assert inventory_synthesis_cache(manifest.root).entries == ()
    assert result.artifacts[0].path.is_file()


@pytest.mark.asyncio
async def test_release_snapshots_survive_changed_source_rebuild(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    await build_audiobook(manifest)
    release = check_release(manifest, write_manifest=True)
    assert release.release_manifest is not None
    snapshot_master = release.master_wavs[0]
    snapshot_mp3 = release.delivery_mp3s[0]
    snapshot_master_bytes = snapshot_master.read_bytes()
    snapshot_mp3_bytes = snapshot_mp3.read_bytes()
    assert snapshot_master.parent.name == "wav"
    assert snapshot_mp3.parent.name == "mp3"
    assert snapshot_master.is_relative_to(release.release_manifest.parent)
    assert snapshot_mp3.is_relative_to(release.release_manifest.parent)

    source = book_workspace / "source" / "book.md"
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            "A very short opening.",
            "A distinctly changed opening.",
        ),
        encoding="utf-8",
    )
    changed_manifest = load_manifest(manifest.path)
    assert select_build_chapters(
        changed_manifest,
        selection="changed",
        since_release=release.release_manifest,
    ) == ("0001-chapter-one",)
    rebuilt = await build_audiobook(changed_manifest)

    assert rebuilt.status == "complete"
    assert snapshot_master.read_bytes() == snapshot_master_bytes
    assert snapshot_mp3.read_bytes() == snapshot_mp3_bytes
    release_document = json.loads(release.release_manifest.read_text(encoding="utf-8"))
    assert release_document["master_wavs"][0]["path"].startswith(
        f"release/{release.release_manifest.parent.name}/wav/"
    )
    next_release = check_release(changed_manifest, write_manifest=True)
    assert next_release.release_manifest is not None
    difference = diff_releases(
        release.release_manifest,
        next_release.release_manifest,
    )
    assert difference.changed_artifacts == (
        "delivery_mp3s/0001-chapter-one.mp3",
        "master_wavs/0001-chapter-one.wav",
    )
    assert "document_sha256" in difference.metadata_changes


@pytest.mark.asyncio
async def test_cleanup_can_select_removed_chapter_master_but_not_current_master(
    book_workspace: Path,
) -> None:
    source = book_workspace / "source" / "book.md"
    source.write_text(
        "# Chapter One\n\nFirst chapter.\n\n# Chapter Two\n\nSecond chapter.\n",
        encoding="utf-8",
    )
    manifest = load_manifest(book_workspace / "yakbox.toml")
    await build_audiobook(manifest)

    source.write_text("# Chapter One\n\nFirst chapter.\n", encoding="utf-8")
    current_manifest = load_manifest(manifest.path)
    current_document = normalize_sources(
        current_manifest.sources,
        pronunciations=current_manifest.pronunciations,
    )
    current_plan = plan_audiobook(current_manifest, current_document)
    await build_audiobook(current_manifest)
    current_masters = tuple(
        node.output for node in current_plan.nodes if node.stage.value == "master"
    )
    cleanup = plan_cleanup(
        current_manifest.root,
        current_manifest.target("default").output_root,
        kind=ArtifactKind.MASTER,
        raw_until_release=False,
        current_paths=current_masters,
    )

    assert len(cleanup.candidates) == 1
    assert cleanup.candidates[0].path.stem.startswith("0002-")


@pytest.mark.asyncio
async def test_preview_is_isolated_from_production(book_workspace: Path) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    build = await build_audiobook(manifest)
    preview = await preview_audiobook(manifest, text="A tiny preview.")

    assert preview.kind is ArtifactKind.PREVIEW
    assert "previews" in preview.path.parts
    assert preview.path not in {record.path for record in build.artifacts}
    inventory = inventory_artifacts(manifest.target("default").output_root)
    assert preview in inventory.records
    validate_contract(
        "audiobook-artifact",
        json.loads(
            preview.path.with_suffix(f"{preview.path.suffix}.artifact.json").read_text(
                encoding="utf-8"
            )
        ),
    )


@pytest.mark.asyncio
async def test_local_preview_and_audition_use_isolated_backend(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    content = manifest_path.read_text(encoding="utf-8").replace(
        'backend = "fake"\nvoice = "narrator"\nsample_rate = 16000',
        'backend = "chatterbox-local"\nvoice = "narrator"\ndevice = "cpu"',
    )
    manifest_path.write_text(content, encoding="utf-8")
    service = _CapturingFakeService()
    backend_options: list[dict[str, object]] = []

    @asynccontextmanager
    async def backend(
        _name: str, **options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        backend_options.append(options)
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    text = "Complete sentence. " + "word " * 200

    await preview_audiobook(load_manifest(manifest_path), text=text)
    await audition_audiobook(
        load_manifest(manifest_path),
        profiles=("default",),
        text="Short audition.",
    )

    assert service.texts == ["Complete sentence.", "Short audition."]
    assert len(backend_options) == 2
    assert all(options["isolated_local"] is True for options in backend_options)
    assert all(
        options["local_worker_timeout_seconds"] == 3_600 for options in backend_options
    )
    assert all(options["local_threads_per_process"] == 1 for options in backend_options)


@pytest.mark.asyncio
async def test_opt_in_short_utterance_build_routes_verified_crop_and_reuses_cache(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    with manifest_path.open("a", encoding="utf-8") as manifest_file:
        manifest_file.write(
            "\n[short_utterances]\n"
            'strategy = "context_extract"\n'
            "maximum_words = 3\n"
            "candidate_count = 3\n"
            "require_review_for_one_word = false\n"
            "keep_candidates = true\n"
        )
    calls: list[tuple[str, tuple[str, ...]]] = []
    join_calls: list[tuple[object, ...]] = []

    class _Aligner:
        fingerprint = "a" * 64

    def open_aligner(
        _backend: str,
        *,
        model: str,
        revision: str | None,
        **_options: object,
    ) -> _Aligner:
        del model, revision
        return _Aligner()

    async def short_synthesis(**options: object) -> None:
        request = options["request"]
        destination = options["destination"]
        recipes = options["recipes"]
        service = options["service"]
        assert isinstance(request, SpeechSynthesisRequest)
        assert isinstance(destination, Path)
        assert isinstance(recipes, tuple)
        assert isinstance(service, TextToSpeechService)
        typed_recipes = cast(tuple[CarrierRecipe, ...], recipes)
        calls.append((request.text, tuple(recipe.text for recipe in typed_recipes)))
        await service.synthesize_to_file(request, destination, overwrite=True)

    async def join_inspection(
        _audio: Path,
        joins: tuple[object, ...],
        **_options: object,
    ) -> object:
        join_calls.append(joins)
        return SimpleNamespace(
            accepted=True,
            joins=tuple(SimpleNamespace(accepted=True) for _join in joins),
            to_dict=lambda: {"accepted": True, "joins": []},
        )

    monkeypatch.setattr(
        alignment_module,
        "open_local_aligner",
        open_aligner,
    )
    monkeypatch.setattr(
        synthesis_module,
        "synthesize_short_utterance",
        short_synthesis,
    )
    monkeypatch.setattr(synthesis_module, "inspect_joins", join_inspection)
    manifest = load_manifest(manifest_path)

    first = await build_audiobook(manifest, through_stage="synthesize")

    assert first.status == "complete"
    assert first.preflight.short_utterance_chunks == 1
    assert first.preflight.maximum_short_utterance_generations == 3
    assert calls[0][0] == "A brief ending."
    assert len(calls[0][1]) == 3
    assert join_calls and join_calls[0]
    assert (
        len(
            tuple(
                (manifest.target("default").output_root / "qa" / "joins").glob(
                    "*.joins.json"
                )
            )
        )
        == 1
    )
    raw = first.artifacts[0].path
    raw.unlink()
    raw.with_suffix(".wav.artifact.json").unlink()
    calls.clear()

    resumed = await build_audiobook(manifest, through_stage="synthesize")

    assert resumed.status == "complete"
    assert calls == []


@pytest.mark.asyncio
async def test_explicit_preview_and_audition_apply_manifest_pronunciations(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _CapturingFakeService()

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    manifest = load_manifest(book_workspace / "yakbox.toml")

    await preview_audiobook(manifest, text="A short preview.")
    await audition_audiobook(
        manifest,
        profiles=("default",),
        text="A short audition.",
    )

    assert service.texts == ["A brief preview.", "A brief audition."]


@pytest.mark.asyncio
async def test_audition_matrix_is_deterministic_and_reports_persistable_settings(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    original_open = backend_module.open_speech_backend
    opened = 0

    @asynccontextmanager
    async def tracked_open(
        name: str,
        *,
        device: str | None = None,
        **_options: object,
    ) -> AsyncGenerator[TextToSpeechService]:
        nonlocal opened
        opened += 1
        async with original_open(name, device=device) as service:
            yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", tracked_open)
    records = await audition_audiobook(
        manifest,
        profiles=("default",),
        text="Hi.",
        matrix=("sample_rate=8000,16000",),
    )

    assert [record.path.name for record in records] == [
        "default--sample_rate-8000.wav",
        "default--sample_rate-16000.wav",
    ]
    report = json.loads(
        (records[0].path.parent / "audition.json").read_text(encoding="utf-8")
    )
    assert [
        comparison["resolved_settings"]["matrix_overrides"]["sample_rate"]
        for comparison in report["comparisons"]
    ] == [8000, 16000]
    assert opened == 1
    assert "profiles.default" in report["comparisons"][0]["persist_as"]
    validate_contract("audiobook-audition", report)

    with pytest.raises(ValidationError, match="not supported"):
        await audition_audiobook(
            manifest,
            profiles=("default",),
            text="Hi.",
            matrix=("use_hd=true,false",),
        )


@pytest.mark.asyncio
async def test_stage_bounded_build_requires_and_reuses_verified_prerequisites(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    with pytest.raises(BuildError, match="prerequisites"):
        await build_audiobook(
            manifest,
            from_stage="master",
            dry_run=True,
        )

    synthesis = await build_audiobook(manifest, through_stage="synthesize")
    assert synthesis.preflight.from_stage == "synthesize"
    assert synthesis.preflight.through_stage == "synthesize"
    assert len(synthesis.artifacts) == 1
    assert synthesis.artifacts[0].kind is ArtifactKind.RAW

    downstream = await build_audiobook(manifest, from_stage="master")
    assert downstream.preflight.planned_nodes == 3
    assert {record.kind for record in downstream.artifacts} == {
        ArtifactKind.MASTER,
        ArtifactKind.DELIVERY,
        ArtifactKind.REPORT,
    }
    assert check_release(manifest).complete

    with pytest.raises(ValidationError, match="comes after"):
        await build_audiobook(
            manifest,
            from_stage="inspect",
            through_stage="master",
            dry_run=True,
        )


@pytest.mark.asyncio
async def test_failed_build_resumes_same_run_and_reuses_verified_nodes(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    original = stages_module.master_wav
    calls = 0

    def fail_once(
        source: Path,
        destination: Path,
        *,
        sample_rate: int,
        loudness_lufs: float,
        true_peak_dbfs: float,
        bit_depth: int,
        channels: int,
        overwrite: bool = False,
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise BuildError("injected mastering failure")
        original(
            source,
            destination,
            sample_rate=sample_rate,
            loudness_lufs=loudness_lufs,
            true_peak_dbfs=true_peak_dbfs,
            bit_depth=bit_depth,
            channels=channels,
            overwrite=overwrite,
        )

    monkeypatch.setattr(stages_module, "master_wav", fail_once)
    with pytest.raises(BuildError, match="Build failed"):
        await build_audiobook(manifest)
    failed_runs = tuple((book_workspace / ".yakbox" / "runs").iterdir())
    assert len(failed_runs) == 1

    resumed = await build_audiobook(manifest)
    assert resumed.resumed
    assert resumed.run_directory == failed_runs[0]
    assert any(node.endswith(":synthesize") for node in resumed.reused_nodes)
    events = [
        json.loads(line)
        for line in (resumed.run_directory / "journal.ndjson")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert "run_resumed" in {event["event"] for event in events}

    fresh = await build_audiobook(manifest, resume=False)
    assert not fresh.resumed
    assert fresh.run_directory != resumed.run_directory


@pytest.mark.asyncio
async def test_preflight_explains_source_change_against_last_success(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    completed = await build_audiobook(manifest)
    source = book_workspace / "source" / "book.md"
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            "A short ending.",
            "A revised short ending.",
        ),
        encoding="utf-8",
    )

    preflight = preflight_audiobook_build(manifest)

    assert preflight.change_summary.previous_run_id == completed.run_id
    assert len(preflight.change_summary.changed_nodes) == 4
    assert preflight.pending_nodes == 4
    reasons = dict(preflight.change_summary.reasons)
    assert (
        reasons["0001-chapter-one:synthesize"]
        == "normalized source or pronunciation input changed"
    )


@pytest.mark.asyncio
async def test_storage_budget_fails_before_build_state_or_backend(
    book_workspace: Path,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace(
            "m4b = true",
            "m4b = true\nstorage_budget_bytes = 1",
        ),
        encoding="utf-8",
    )

    with pytest.raises(BuildError, match="storage budget"):
        await build_audiobook(load_manifest(manifest_path))

    assert not (book_workspace / ".yakbox").exists()
    assert not (book_workspace / "build").exists()


class _BlockingSpeechService:
    capabilities = BackendCapabilities(
        name="blocking",
        synthesis=True,
        transformation=False,
        streaming=False,
        hosted=False,
        output_formats=("wav",),
    )

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        del request, destination, overwrite
        self.started.set()
        await asyncio.Future()
        raise AssertionError("unreachable")


class _BatchingFakeService(FakeSpeechService):
    def __init__(self) -> None:
        self.batch_calls = 0
        self.requests = 0
        self.delegate = FakeSpeechService()

    async def synthesize_many_to_files(
        self,
        requests: tuple[tuple[SpeechSynthesisRequest, Path], ...],
        *,
        overwrite: bool = False,
    ) -> tuple[SpeechArtifact, ...]:
        self.batch_calls += 1
        self.requests += len(requests)
        return tuple(
            [
                await self.delegate.synthesize_to_file(
                    request,
                    destination,
                    overwrite=overwrite,
                )
                for request, destination in requests
            ]
        )


class _NativeRateFakeService(FakeSpeechService):
    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        return await super().synthesize_to_file(
            replace(request, sample_rate=24_000),
            destination,
            overwrite=overwrite,
        )


class _AlternatingRateFakeService(FakeSpeechService):
    def __init__(self) -> None:
        self.calls = 0

    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        self.calls += 1
        sample_rate = 24_000 if self.calls % 2 else 16_000
        return await super().synthesize_to_file(
            replace(request, sample_rate=sample_rate),
            destination,
            overwrite=overwrite,
        )


class _CapturingFakeService(FakeSpeechService):
    def __init__(self) -> None:
        self.rendered_samples: list[tuple[int, bytes]] = []
        self.texts: list[str] = []
        self.captured_requests: list[SpeechSynthesisRequest] = []

    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        self.texts.append(request.text)
        self.captured_requests.append(request)
        artifact = await super().synthesize_to_file(
            replace(request, sample_rate=24_000),
            destination,
            overwrite=overwrite,
        )
        with wave.open(str(destination), "rb") as wav:
            offset = wav.getnframes() // 2
            wav.setpos(offset)
            self.rendered_samples.append((offset, wav.readframes(128)))
        return artifact


class _FailingFakeService(FakeSpeechService):
    def __init__(self, *, fail_after: int | None) -> None:
        self.fail_after = fail_after
        self.calls = 0
        self.delegate = FakeSpeechService()

    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise BuildError("injected chunk failure")
        return await self.delegate.synthesize_to_file(
            request,
            destination,
            overwrite=overwrite,
        )


@pytest.mark.asyncio
async def test_cancelled_audiobook_run_is_resumable_and_releases_lock(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _BlockingSpeechService()

    @asynccontextmanager
    async def blocking_backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", blocking_backend)
    manifest = load_manifest(book_workspace / "yakbox.toml")
    task = asyncio.create_task(build_audiobook(manifest))
    await service.started.wait()
    active = read_run_progress(book_workspace, "default")
    assert active is not None and active.state == "running"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    run_directory = next((book_workspace / ".yakbox" / "runs").iterdir())
    events = [
        json.loads(line)
        for line in (run_directory / "journal.ndjson")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert events[-1]["event"] == "run_interrupted"
    assert not target_locked(book_workspace / ".yakbox", "default")

    @asynccontextmanager
    async def fake_backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield FakeSpeechService()

    monkeypatch.setattr(backend_module, "open_speech_backend", fake_backend)
    resumed = await build_audiobook(manifest)
    assert resumed.resumed
    assert resumed.run_directory == run_directory
    assert resumed.status == "complete"


@pytest.mark.asyncio
async def test_local_chapter_chunks_share_one_isolated_worker_request(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace(
            "chunk_chars = 100",
            "chunk_chars = 10",
        ),
        encoding="utf-8",
    )
    service = _BatchingFakeService()

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    result = await build_audiobook(
        load_manifest(manifest_path),
        through_stage="synthesize",
    )

    assert result.status == "complete"
    assert service.requests > 1
    assert service.batch_calls == 1


@pytest.mark.asyncio
async def test_character_routes_switch_voice_reference_and_performance_per_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# The Array\n\n"
        "Rain moved across the observatory glass while Mara held one hand "
        "above the final switch. Wren stood between her and the exit, listening "
        "to the signal gather strength beneath the floor.\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Mara, step away from the console. If the array recognizes you, we may '
        'never get another chance to leave," Wren said.\n\n'
        "<!-- yakbox:speech:speaker name=mara -->\n\n"
        '"I have spent twelve years wondering why it called my name. I will not '
        'let fear answer for me again," Mara said.\n\n'
        "<!-- yakbox:speech:pause ms=100 -->\n\n"
        "The signal sharpened into a thin, impossible chord, and every dark "
        "screen in the room woke at once.\n",
        encoding="utf-8",
    )
    references: dict[str, Path] = {}
    for name in ("narrator", "mara", "wren"):
        reference = tmp_path / f"{name}.wav"
        reference.write_bytes(name.encode())
        references[name] = reference.resolve()
    manifest_path = tmp_path / "yakbox.toml"
    manifest_path.write_text(
        '"$schema" = "https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"\n'
        'schema_version = 1\nsources = ["book.md"]\n'
        '[book]\ntitle = "The Array"\n'
        '[voices.narrator]\ndisplay_name = "Narrator"\n'
        'reference_audio = "narrator.wav"\nrights_basis = "owned"\n'
        '[voices.mara]\ndisplay_name = "Mara"\n'
        'reference_audio = "mara.wav"\nrights_basis = "owned"\n'
        '[voices.wren]\ndisplay_name = "Wren (male)"\n'
        'reference_audio = "wren.wav"\nrights_basis = "owned"\n'
        '[profiles.narrator]\nbackend = "chatterbox-local"\nvoice = "narrator"\n'
        'device = "cpu"\ncfg_weight = 0.5\nexaggeration = 0.5\nseed = 1\n'
        '[profiles.mara]\nbackend = "chatterbox-local"\nvoice = "mara"\n'
        'device = "cpu"\nseed = 2\n'
        '[profiles.wren]\nbackend = "chatterbox-local"\nvoice = "wren"\n'
        'device = "cpu"\ncfg_weight = 0.4\nexaggeration = 0.6\nseed = 3\n'
        '[characters.narrator]\nprofile = "narrator"\n'
        '[characters.mara]\nprofile = "mara"\n'
        "cfg_weight = 0.3\nexaggeration = 0.7\nseed = 17\n"
        '[characters.wren]\ndisplay_name = "Wren"\nprofile = "wren"\n'
        '[dialogue]\nattribution_assistance = "warn"\n'
        "short_utterance_words = 3\n"
        '[targets.default]\nprofile = "narrator"\n'
        'output_root = "build/routed"\nchunk_chars = 500\n',
        encoding="utf-8",
    )
    service = _CapturingFakeService()

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    manifest = load_manifest(manifest_path)
    first = await build_audiobook(manifest)
    second = await build_audiobook(manifest)

    assert first.status == "complete"
    assert len(second.reused_nodes) == 4
    assert all(
        item.logical_voices == ("narrator", "wren", "mara") for item in first.artifacts
    )
    assert all(
        item.logical_voices == ("narrator", "wren", "mara") for item in second.artifacts
    )
    assert check_release(manifest).complete
    assert [request.profile for request in service.captured_requests] == [
        "narrator",
        "wren",
        "narrator",
        "mara",
        "narrator",
        "narrator",
    ]
    assert service.captured_requests[1].text == (
        "Mara, step away from the console. If the array recognizes you, we may "
        "never get another chance to leave,"
    )
    assert service.captured_requests[3].text == (
        "I have spent twelve years wondering why it called my name. I will not "
        "let fear answer for me again,"
    )
    assert [request.reference_audio for request in service.captured_requests] == [
        references["narrator"],
        references["wren"],
        references["narrator"],
        references["mara"],
        references["narrator"],
        references["narrator"],
    ]
    mara_request = service.captured_requests[3]
    assert mara_request.chatterbox is not None
    assert mara_request.chatterbox.cfg_weight == 0.3
    assert mara_request.chatterbox.exaggeration == 0.7
    assert mara_request.chatterbox.seed is not None

    plan = json.loads((first.run_directory / "plan.json").read_text(encoding="utf-8"))
    chunks = plan["nodes"][0]["chunks"]
    assert [chunk["speaker"] for chunk in chunks if chunk["speaker"] is not None] == [
        "narrator",
        "wren",
        "narrator",
        "mara",
        "narrator",
        "narrator",
    ]
    _assert_routed_audio(tmp_path, service)


def _assert_routed_audio(workspace: Path, service: _CapturingFakeService) -> None:
    timeline_path = next((workspace / ".yakbox/assemblies/default").glob("*.json"))
    timeline = json.loads(timeline_path.read_bytes())
    expected = zip(service.captured_requests, service.rendered_samples, strict=True)
    with wave.open(str(workspace / timeline["raw_audio"]), "rb") as chapter:
        for part in timeline["chunks"]:
            start, end = part["start_frame"], part["end_frame"]
            if part["kind"] == "explicit_pause":
                assert end - start == chapter.getframerate() // 10
                chapter.setpos(start)
                assert chapter.readframes(end - start) == bytes((end - start) * 2)
                continue
            request, (offset, sample) = next(expected)
            assert part["profile"] == request.profile
            assert (
                part["text_sha256"] == hashlib.sha256(request.text.encode()).hexdigest()
            )
            # Join fades alter the edge samples.
            chapter.setpos(start + offset)
            assert any(sample)
            assert chapter.readframes(128) == sample
    assert next(expected, None) is None
    assert [part["kind"] for part in timeline["chunks"]] == [
        *(["speech"] * 5),
        "explicit_pause",
        "speech",
    ]


@pytest.mark.asyncio
async def test_chatterbox_native_rate_is_used_for_explicit_pauses(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = book_workspace / "source" / "book.md"
    source.write_text(
        "# One\n\nBefore.\n\n<!-- yakbox:speech:pause ms=100 -->\n\nAfter.",
        encoding="utf-8",
    )
    manifest_path = book_workspace / "yakbox.toml"
    content = manifest_path.read_text(encoding="utf-8").replace(
        'backend = "fake"\nvoice = "narrator"\nsample_rate = 16000',
        'backend = "chatterbox-local"\nvoice = "narrator"\ndevice = "cpu"',
    )
    manifest_path.write_text(content, encoding="utf-8")

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield _NativeRateFakeService()

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    result = await build_audiobook(
        load_manifest(manifest_path), through_stage="synthesize"
    )

    assert result.status == "complete"
    raw = next((book_workspace / "build" / "yakbox" / "raw").glob("*.wav"))
    with wave.open(str(raw), "rb") as audio:
        assert audio.getframerate() == 24_000
        assert audio.getnframes() > 2_400


@pytest.mark.asyncio
async def test_mismatched_backend_chunks_are_normalized_before_join(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = book_workspace / "source" / "book.md"
    source.write_text("# One\n\nOne two three four five six seven.", encoding="utf-8")
    manifest_path = book_workspace / "yakbox.toml"
    content = (
        manifest_path.read_text(encoding="utf-8")
        .replace(
            'backend = "fake"\nvoice = "narrator"\nsample_rate = 16000',
            'backend = "chatterbox-local"\nvoice = "narrator"\ndevice = "cpu"',
        )
        .replace("chunk_chars = 100", "chunk_chars = 10")
    )
    manifest_path.write_text(content, encoding="utf-8")
    service = _AlternatingRateFakeService()

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield service

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)
    result = await build_audiobook(
        load_manifest(manifest_path), through_stage="synthesize"
    )

    assert result.status == "complete"
    assert service.calls > 1
    raw = next((book_workspace / "build" / "yakbox" / "raw").glob("*.wav"))
    with wave.open(str(raw), "rb") as audio:
        assert audio.getframerate() == 24_000
        assert audio.getnchannels() == 1


@pytest.mark.asyncio
async def test_failed_chapter_resumes_from_verified_file_backed_chunk_cache(
    book_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = book_workspace / "yakbox.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace(
            "chunk_chars = 100",
            "chunk_chars = 10",
        ),
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)
    plan = plan_audiobook(
        manifest,
        normalize_sources(
            manifest.sources,
            pronunciations=manifest.pronunciations,
        ),
    )
    synthesis = next(node for node in plan.nodes if node.stage.value == "synthesize")
    expected_requests = sum(
        not chunk.startswith("__YAKBOX_PAUSE_MS=") for chunk in synthesis.chunks
    )
    failed = _FailingFakeService(fail_after=1)
    resumed = _FailingFakeService(fail_after=None)
    services = iter((failed, resumed))

    @asynccontextmanager
    async def backend(
        _name: str, **_options: object
    ) -> AsyncGenerator[TextToSpeechService]:
        yield next(services)

    monkeypatch.setattr(backend_module, "open_speech_backend", backend)

    with pytest.raises(BuildError, match=r"book\.md:\d+-\d+.*build_error"):
        await build_audiobook(manifest, through_stage="synthesize")
    cached = tuple((book_workspace / ".yakbox" / "cache" / "synthesis").rglob("*.wav"))
    assert len(cached) == 1

    result = await build_audiobook(manifest, through_stage="synthesize")

    assert result.status == "complete"
    assert resumed.calls == expected_requests - 1


@pytest.mark.asyncio
async def test_twenty_one_chapter_audiobook_dogfood_pipeline(
    tmp_path: Path,
) -> None:
    chapters = [
        (
            f"# Chapter {index}\n\nAnima Cara term {index}.\n\n"
            + (
                "<!-- yakbox:speech:exclude:start -->\n"
                "Printed production note.\n"
                "<!-- yakbox:speech:exclude:end -->\n\n"
                "<!-- yakbox:speech:only:start -->Spoken subtitle."
                "<!-- yakbox:speech:only:end -->\n\n"
                "<!-- yakbox:speech:pause ms=10 -->\n"
                if index == 1
                else ""
            )
        )
        for index in range(1, 22)
    ]
    (tmp_path / "book.md").write_text("\n".join(chapters), encoding="utf-8")
    (tmp_path / "pronunciations.toml").write_text(
        "schema_version = 1\n"
        "[[terms]]\n"
        'written = "Anima Cara"\n'
        'spoken = "Ah-nee-mah Kah-rah"\n'
        'status = "approved"\n'
        "enabled = true\n"
        "priority = 100\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "yakbox.toml"
    manifest_path.write_text(
        '"$schema" = '
        '"https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"\n'
        'schema_version = 1\nsources = ["book.md"]\n'
        'pronunciations = "pronunciations.toml"\n'
        '[book]\ntitle = "Anima Cara Shape"\nauthor = "Author"\n'
        '[voices.narrator]\ndisplay_name = "Narrator"\n'
        '[profiles.default]\nbackend = "fake"\nvoice = "narrator"\n'
        "sample_rate = 16000\n"
        '[profiles.alternate]\nbackend = "fake"\nvoice = "narrator"\n'
        "sample_rate = 22050\n"
        '[targets.default]\nprofile = "default"\nchunk_chars = 100\n'
        "mastering = true\nwav_sample_rate = 44100\n"
        'mp3_bitrate = "64k"\nm4b = true\n',
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)
    auditions = await audition_audiobook(
        manifest,
        profiles=("default", "alternate"),
        text="A short audition.",
    )
    first = await build_audiobook(manifest)
    resumed = await build_audiobook(manifest)
    release = check_release(manifest, write_manifest=True)
    plan = plan_audiobook(
        manifest,
        normalize_sources(
            manifest.sources,
            pronunciations=manifest.pronunciations,
        ),
    )
    shard_paths = export_shard_manifests(
        plan,
        tmp_path / ".yakbox" / "dogfood-shards",
        count=4,
        root=tmp_path,
    )
    verified = verify_shard_manifests(shard_paths, root=tmp_path)
    m4b = assemble_release(manifest)

    assert len(auditions) == 2
    assert len(first.artifacts) == 84
    assert len(resumed.reused_nodes) == 84
    assert release.complete
    assert len(release.master_wavs) == 21
    assert len(release.delivery_mp3s) == 21
    assert len(verified) == 4
    assert m4b.is_file()


def _assert_audition_input(path: Path, text: str, *, token_count: int) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["input_text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert payload["input_token_count"] == token_count
    validate_contract("audiobook-audition", payload)


@pytest.mark.asyncio
async def test_release_speech_before_master_when_last_chapter_is_cached(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (book_workspace / "source/book.md").write_text(
        "# One\n\nFirst chapter.\n\n# Two\n\nLast chapter.\n"
    )
    manifest = load_manifest(book_workspace / "yakbox.toml")
    await build_audiobook(manifest, chapter_selector="2", through_stage="synthesize")
    events: list[str] = []

    @asynccontextmanager
    async def traced_backend(
        *_args: object, **_kwargs: object
    ) -> AsyncGenerator[TextToSpeechService]:
        events.append("open")
        try:
            yield FakeSpeechService()
        finally:
            events.append("close")

    master = stages_module.master_wav

    def traced_master(
        source: Path,
        destination: Path,
        *,
        sample_rate: int,
        loudness_lufs: float,
        true_peak_dbfs: float,
        bit_depth: int,
        channels: int,
        overwrite: bool,
    ) -> None:
        events.append("master")
        master(
            source,
            destination,
            sample_rate=sample_rate,
            loudness_lufs=loudness_lufs,
            true_peak_dbfs=true_peak_dbfs,
            bit_depth=bit_depth,
            channels=channels,
            overwrite=overwrite,
        )

    monkeypatch.setattr(backend_module, "open_speech_backend", traced_backend)
    monkeypatch.setattr(stages_module, "master_wav", traced_master)
    result = await build_audiobook(manifest, through_stage="master")
    assert "0002-two:synthesize" in result.reused_nodes
    assert events == ["open", "close", "master", "master"]
    events.clear()
    await build_audiobook(manifest, through_stage="master")
    assert not events
