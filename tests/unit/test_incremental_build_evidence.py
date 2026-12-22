from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tests.support.short_speech import WindowAligner

import yakbox.audiobook.build as builds
from yakbox._files import sha256_file
from yakbox.audiobook import cache as cache_module
from yakbox.audiobook import load_manifest, normalize_sources, plan_audiobook
from yakbox.audiobook import synthesis as synthesis_module
from yakbox.audiobook.artifacts import (
    ArtifactKind,
    ArtifactRecord,
    write_artifact_record,
)
from yakbox.audiobook.build_artifacts import PlanArtifacts
from yakbox.audiobook.manifest import AudiobookManifest
from yakbox.audiobook.planner import BuildStage, PlanNode
from yakbox.errors import BuildError
from yakbox.speech.models import SpeechSynthesisRequest
from yakbox.speech.services import FakeSpeechService
from yakbox.speech.waves import WavJoinPart, write_silence


@pytest.fixture
def planned_chunks(book_workspace: Path) -> tuple[AudiobookManifest, PlanNode]:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    plan = plan_audiobook(manifest, normalize_sources(manifest.sources))
    return manifest, next(
        node for node in plan.nodes if node.stage.value == "synthesize"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_changed_region_verification_checks_speech_and_keeps_private_evidence(
    planned_chunks: tuple[AudiobookManifest, PlanNode],
    monkeypatch: pytest.MonkeyPatch,
    accepted: bool,
) -> None:
    manifest, node = planned_chunks
    parts: list[WavJoinPart] = []
    for index in range(len(node.chunks)):
        path = manifest.root / f"chunk-{index}.wav"
        await FakeSpeechService().synthesize_to_file(
            SpeechSynthesisRequest(text="Fixture", voice="narrator"), path
        )
        parts.append(WavJoinPart(path))
    verification = SimpleNamespace(
        accepted=accepted,
        reason_codes=() if accepted else ("mismatch",),
        diagnostic_reason_codes=(),
        token_accuracy=1 if accepted else 0,
        alignment_cache_hits=1,
        alignment_cache_misses=0,
    )
    verify = AsyncMock(return_value=verification)
    monkeypatch.setattr(synthesis_module, "verify_manuscript", verify)
    target = manifest.target("default")
    if accepted:
        await synthesis_module._verify_changed_synthesis_chunks(
            node,
            join_parts=tuple(parts),
            changed_indices=frozenset(range(len(parts))),
            aligner=WindowAligner(),
            manifest=manifest,
            target=target,
        )
    else:
        with pytest.raises(BuildError, match="Changed-region verification rejected"):
            await synthesis_module._verify_changed_synthesis_chunks(
                node,
                join_parts=tuple(parts),
                changed_indices=frozenset(range(len(parts))),
                aligner=WindowAligner(),
                manifest=manifest,
                target=target,
            )
    destination = (
        target.output_root / "qa/changed-regions" / f"{node.chapter_id}.chunks.json"
    )
    report = json.loads(destination.read_text())
    assert report["accepted"] is accepted
    assert report["changed_chunk_count"] == verify.await_count == 2
    assert all(row["audio_sha256"] for row in report["results"])
    assert all(
        text not in destination.read_text()
        for text in node.chunks
        if not text.startswith("[")
    )
    assert report["results"][0]["audio_sha256"] == sha256_file(parts[0].path)


@pytest.mark.parametrize(
    "prior,reason",
    [
        ({}, "previous_chunk_had_no_cache_entry"),
        ({"cache_fingerprint": "a" * 64}, "cache_entry_missing"),
        ({"cache_fingerprint": "b" * 64}, "prior_metadata_unavailable"),
    ],
)
def test_synthesis_cache_explains_missing_prior_entries(
    tmp_path: Path, prior: dict[str, object], reason: str
) -> None:
    reasons = builds._prior_cache_difference(
        tmp_path,
        expected="a" * 64,
        request=SpeechSynthesisRequest(text="Hello", voice="narrator"),
        previous=prior,
    )
    assert reason in reasons


@pytest.mark.parametrize("changed", [False, True])
def test_synthesis_cache_differences_identify_text_changes_or_policy_only_changes(
    tmp_path: Path, changed: bool
) -> None:
    request = SpeechSynthesisRequest(text="Hello", voice="narrator")
    values = cache_module._cache_request_metadata(request)
    if changed:
        values["text_sha256"] = "changed"
    _, metadata = cache_module.chunk_cache_paths(tmp_path, "b" * 64)
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({"request": values}))
    reasons = builds._prior_cache_difference(
        tmp_path,
        expected="a" * 64,
        request=request,
        previous={"cache_fingerprint": "b" * 64},
    )
    assert reasons == (
        ("text_sha256_changed",) if changed else ("context_or_qa_policy_changed",)
    )


def test_synthesis_cache_distinguishes_invalid_entries_and_missing_request_metadata(
    tmp_path: Path,
) -> None:
    request = SpeechSynthesisRequest(text="Hello", voice="narrator")
    _, metadata = cache_module.chunk_cache_paths(tmp_path, "b" * 64)
    metadata.parent.mkdir(parents=True)
    metadata.write_text("[]")
    reasons = builds._prior_cache_difference(
        tmp_path,
        expected="a" * 64,
        request=request,
        previous={"cache_fingerprint": "b" * 64},
    )
    assert "prior_request_metadata_unavailable" in reasons
    reasons = builds._cache_miss_reasons(
        tmp_path, expected="b" * 64, request=request, previous=None, repair=None
    )
    assert reasons == ("cache_entry_invalid", "cache_entry_incomplete")


def test_failed_node_recovery_ignores_torn_tail_and_non_failure_records(
    tmp_path: Path,
) -> None:
    journal = tmp_path / "journal.ndjson"
    journal.write_text(
        "\n".join(
            [
                "[]",
                '{"event":"node_started","node_id":"untouched"}',
                '{"event":"node_failed","node_id":"retry-me"}',
                '{"event":"node_failed","node_id":42}',
                '{"torn":',
            ]
        )
    )
    assert builds._failed_node_ids(journal) == {"retry-me"}
    journal.unlink()
    with pytest.raises(BuildError, match="Cannot read run journal"):
        builds._failed_node_ids(journal)


@pytest.mark.parametrize("resolution", ["node_completed", "node_reused"])
def test_failed_node_selector_forgets_recovered_nodes(
    tmp_path: Path, resolution: str
) -> None:
    journal = builds.RunJournal(tmp_path / "journal.ndjson", "run-1")
    journal.append("node_failed", node_id="recovered")
    journal.append("run_resumed")
    journal.append(resolution, node_id="recovered")
    journal.append("node_failed", node_id="still-failed")
    assert builds._failed_node_ids(journal.path) == {"still-failed"}


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["utf8", "truncated-wave"])
async def test_synthesis_cache_rejects_damaged_entries(
    tmp_path: Path, damage: str
) -> None:
    source = tmp_path / "part.wav"
    request = SpeechSynthesisRequest(text="A test.", voice="narrator")
    await FakeSpeechService().synthesize_to_file(request, source)
    fingerprint = "c" * 64
    if damage == "truncated-wave":
        source.write_bytes(source.read_bytes()[:-2])
    cache_module.store_cached_chunk(tmp_path, fingerprint, source)
    if damage == "utf8":
        _, metadata = cache_module.chunk_cache_paths(tmp_path, fingerprint)
        metadata.write_bytes(b"\xff")
    assert cache_module.cached_chunk(tmp_path, fingerprint) is None
    (entry,) = cache_module.inventory_synthesis_cache(tmp_path).entries
    assert not entry.valid
    audio, metadata = cache_module.chunk_cache_paths(tmp_path, fingerprint)
    assert cache_module.cache_miss_reason(audio, metadata, fingerprint) == (
        "cache_wav_invalid" if damage == "truncated-wave" else "cache_metadata_mismatch"
    )


def test_materializing_cache_keeps_previous_destination_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "cache.wav"
    destination = tmp_path / "part.wav"
    source.write_bytes(b"cached")
    destination.write_bytes(b"existing")

    def failed_copy(_source: Path, _destination: Path, *, overwrite: bool) -> None:
        assert overwrite
        raise OSError("out of space")

    monkeypatch.setattr(cache_module, "copy_audio", failed_copy)
    with pytest.raises(OSError, match="out of space"):
        cache_module.materialize_cached_chunk(source, destination)
    assert destination.read_bytes() == b"existing"


@pytest.mark.parametrize("payload", [b"[]", b"\xff"])
def test_release_verification_rejects_unreadable_report_object(
    book_workspace: Path, payload: bytes
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    manifest = replace(
        manifest, whisper_qa=replace(manifest.whisper_qa, chapter_verification=True)
    )
    plan = plan_audiobook(manifest, normalize_sources(manifest.sources))
    root = manifest.target("default").output_root
    node = next(
        node for node in plan.nodes if node.stage is BuildStage.VERIFY_MANUSCRIPT
    )
    report = node.output
    report.parent.mkdir(parents=True)
    report.write_bytes(payload)
    write_artifact_record(
        ArtifactRecord(
            schema_version=1,
            id=node.id,
            kind=ArtifactKind.REPORT,
            path=report,
            sha256=sha256_file(report),
            size=len(payload),
            fingerprint=node.fingerprint,
            target=plan.target,
            run_id="run",
            protected=False,
            dependencies=node.dependencies,
            media_type="application/json",
            logical_voices=("narrator",),
        ),
        root=root,
    )
    issues = builds._release_verification_issues(
        node,
        artifacts=PlanArtifacts(plan, root),
        expected_voices=("narrator",),
    )
    assert issues == (f"invalid manuscript verification artifact: {report}",)


def test_retimed_joins_recheck_both_sides_of_trimmed_audio(tmp_path: Path) -> None:
    path = tmp_path / "take.wav"
    write_silence(path, 500, sample_rate=10_000)
    parts = (WavJoinPart(path),) * 4
    ids = ("a", "b", "c", "d")
    old: tuple[dict[str, object], ...] = tuple(
        {
            "id": cid,
            "start_frame": i * 5000,
            "end_frame": (i + 1) * 5000,
            "inserted_pause_after_frames": 0,
        }
        for i, cid in enumerate(ids)
    )
    assert not synthesis_module._retimed_joins(parts, ids, old)
    trimmed = (parts[0], replace(parts[1], trim_end_frames=300), *parts[2:])
    assert synthesis_module._retimed_joins(trimmed, ids, old) == {0, 1}
    delayed = (*parts[:2], replace(parts[2], pause_after_ms=250), parts[3])
    assert synthesis_module._retimed_joins(delayed, ids, old) == {2}
