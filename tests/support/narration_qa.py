"""Measurements shared by the real narration harness and its offline tests."""

from __future__ import annotations

import hashlib
import math
import wave
from pathlib import Path
from typing import cast

import pytest

from yakbox._files import sha256_file
from yakbox.audiobook import cache as cache_module
from yakbox.audiobook.assembly_manifest import (
    assembly_manifest_path,
    load_assembly_manifest,
)
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.planner import plan_audiobook
from yakbox.audiobook.sources import normalize_manifest


def integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        pytest.fail(f"Expected integer QA value, received {value!r}")
    return value


def number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        pytest.fail(f"Expected numeric QA value, received {value!r}")
    return float(value)


def duration_within_qa_bounds(
    item: dict[str, object], automated: dict[str, object]
) -> bool:
    duration = number(item["duration_seconds"])
    return duration >= number(automated["minimum_clip_seconds"]) and (
        item["kind"] != "audition"
        or duration <= number(automated["maximum_clip_seconds"])
    )


def has_required_silence_boundaries(
    windows: list[dict[str, object]], required: list[str]
) -> bool:
    return set(required).issubset(item["boundary"] for item in windows)


def chunk_timeline(
    workspace: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    manifest = load_manifest(workspace / "yakbox.toml")
    document = normalize_manifest(manifest)
    plan = plan_audiobook(manifest, document)
    node = next(item for item in plan.nodes if item.stage == "synthesize")
    assembly = load_assembly_manifest(
        assembly_manifest_path(
            workspace, target=plan.target, chapter_id=node.chapter_id
        ),
        workspace=workspace,
    )
    assert assembly["synthesis_fingerprint"] == node.fingerprint
    chunks = cast(list[dict[str, object]], assembly["chunks"])
    timeline = [
        _timeline_row(workspace, chunk, text)
        for chunk, text in zip(chunks, node.chunks, strict=True)
    ]
    raw = workspace / str(assembly["raw_audio"])
    actual_duration = wav_duration(raw)
    planned_duration = (
        integer(chunks[-1]["end_frame"])
        + integer(chunks[-1]["inserted_pause_after_frames"])
    ) / integer(assembly["sample_rate"])
    return timeline, {
        "raw_path": raw.relative_to(workspace).as_posix(),
        "planned_duration_seconds": round(planned_duration, 6),
        "actual_duration_seconds": round(actual_duration, 6),
        "duration_delta_ms": round(abs(actual_duration - planned_duration) * 1_000, 6),
    }


def _timeline_row(
    workspace: Path, chunk: dict[str, object], text: str
) -> dict[str, object]:
    assert chunk["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    rate = integer(chunk["sample_rate"])
    start_frame = integer(chunk["start_frame"])
    end_frame = integer(chunk["end_frame"])
    pause_frames = integer(chunk["inserted_pause_after_frames"])
    duration = (end_frame - start_frame) / rate
    words = len(text.split()) if chunk["kind"] == "speech" else 0
    fingerprint = chunk.get("cache_fingerprint")
    cached = (
        cache_module.cached_chunk(workspace, fingerprint)
        if isinstance(fingerprint, str)
        else None
    )
    return {
        "index": chunk["index"],
        "kind": chunk["kind"],
        "speaker": chunk["speaker"],
        "profile": chunk["profile"],
        "characters": chunk["characters"],
        "boundary": chunk["boundary"],
        "source": chunk["source"],
        "start_frame": start_frame,
        "end_frame": end_frame,
        "pause_frames": pause_frames,
        "start_seconds": round(start_frame / rate, 6),
        "end_seconds": round(end_frame / rate, 6),
        "audio_duration_seconds": round(duration, 6),
        "spoken_words": words,
        "estimated_words_per_minute": round(words * 60 / duration, 2)
        if words
        else None,
        "pause_after_ms": round(pause_frames * 1_000 / rate),
        "next_start_seconds": round((end_frame + pause_frames) / rate, 6),
        "cache_sha256": sha256_file(cached) if cached is not None else None,
        "audio_sha256": chunk["audio_sha256"],
    }


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def splice_step_dbfs(audio: wave.Wave_read, frame: int) -> float:
    if frame <= 0 or frame >= audio.getnframes():
        return -120.0
    audio.setpos(frame - 1)
    content = audio.readframes(2)
    width = audio.getsampwidth()
    channels = audio.getnchannels()
    samples = _pcm_samples(content, width)
    difference = max(
        abs(samples[channel] - samples[channel + channels])
        for channel in range(channels)
    )
    if difference == 0:
        return -120.0
    full_scale = (1 << (width * 8 - 1)) - 1
    return round(20 * math.log10(difference / full_scale), 2)


def _pcm_samples(content: bytes, width: int) -> tuple[int, ...]:
    signed = width != 1
    offset = 128 if width == 1 else 0
    return tuple(
        int.from_bytes(content[index : index + width], "little", signed=signed) - offset
        for index in range(0, len(content), width)
    )
