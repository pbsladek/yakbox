"""Construct the configured chapter and short-utterance aligner."""

from __future__ import annotations

from yakbox.audiobook.manifest import AudiobookManifest
from yakbox.local_alignment import open_local_aligner
from yakbox.speech.alignment import WindowSpeechAligner


def build_aligner(
    manifest: AudiobookManifest,
    *,
    prompted_timing: bool | None = None,
    prompt_sensitivity: bool | None = None,
) -> WindowSpeechAligner:
    policy = manifest.short_utterances
    prompted = policy.prompted_timing if prompted_timing is None else prompted_timing
    sensitivity = (
        policy.prompt_sensitivity if prompt_sensitivity is None else prompt_sensitivity
    )
    if manifest.runtime.enabled:
        from yakbox.local_runtime import (  # noqa: PLC0415 - load only for managed alignment
            LocalRuntimeOptions,
            PersistentMlxWhisperAligner,
        )

        return PersistentMlxWhisperAligner(
            manifest.root,
            model=policy.alignment_model,
            revision=policy.alignment_revision,
            timeout_seconds=policy.alignment_timeout_seconds,
            prompted_timing=prompted,
            decode_consensus=policy.decode_consensus,
            prompt_sensitivity=sensitivity,
            maximum_consensus_timing_delta_ms=(
                policy.maximum_consensus_timing_delta_ms
            ),
            hallucination_silence_threshold=policy.hallucination_silence_threshold,
            runtime_options=LocalRuntimeOptions(
                idle_timeout_seconds=manifest.runtime.idle_timeout_seconds,
                conditioning_cache_size=manifest.runtime.conditioning_cache_size,
                maximum_memory_bytes=manifest.runtime.maximum_memory_bytes,
            ),
        )
    return open_local_aligner(
        policy.alignment_backend,
        model=policy.alignment_model,
        revision=policy.alignment_revision,
        timeout_seconds=policy.alignment_timeout_seconds,
        prompted_timing=prompted,
        decode_consensus=policy.decode_consensus,
        prompt_sensitivity=sensitivity,
        maximum_consensus_timing_delta_ms=policy.maximum_consensus_timing_delta_ms,
        hallucination_silence_threshold=policy.hallucination_silence_threshold,
    )
