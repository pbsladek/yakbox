"""Resolve manifest profiles into speech requests and runtime configuration."""

from __future__ import annotations

import hashlib
import json
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

from yakbox.audiobook.cache import SpeechCacheUnavailableError
from yakbox.audiobook.manifest import (
    AudiobookManifest,
    BackendProfile,
    ChatterboxOptions,
    Drama3Options,
    FakeOptions,
    SGLangTurboOptions,
)
from yakbox.audiobook.memory_budget import AdaptiveBatchBudget
from yakbox.errors import ValidationError
from yakbox.speech import (
    AudioFormat,
    ChatterboxSynthesisOptions,
    SpeechSynthesisRequest,
    TextToSpeechService,
    open_speech_backend,
)
from yakbox.speech._turbo_contract import CHUNK_CHARACTERS
from yakbox.speech.fingerprints import speech_request_fingerprint


@dataclass(frozen=True, slots=True)
class BackendSession:
    backend: str
    isolated: bool
    device: str | None
    timeout: float
    threads: int

    @classmethod
    def for_profile(cls, profile: BackendProfile) -> BackendSession:
        options = profile.options
        if isinstance(options, ChatterboxOptions):
            return cls(
                profile.backend,
                profile.executor == "local-process",
                options.device,
                options.worker_timeout_seconds,
                options.threads_per_process,
            )
        return cls(profile.backend, False, None, 3600, 1)

    def open(
        self, manifest: AudiobookManifest, log_path: Path
    ) -> AbstractAsyncContextManager[TextToSpeechService]:
        runtime = manifest.runtime
        return open_speech_backend(
            self.backend,
            isolated_local=self.isolated,
            device=self.device,
            local_worker_timeout_seconds=self.timeout,
            local_threads_per_process=self.threads,
            local_worker_log_path=log_path,
            local_runtime_workspace=manifest.root
            if runtime.enabled and self.isolated
            else None,
            local_runtime_idle_timeout_seconds=runtime.idle_timeout_seconds,
            local_conditioning_cache_size=runtime.conditioning_cache_size,
            local_runtime_maximum_memory_bytes=runtime.maximum_memory_bytes,
        )


class ResolvedSpeech(NamedTuple):
    voice: str
    sample_rate: int | None
    project: str | None
    use_hd: bool
    reference_audio: Path | None
    chatterbox: ChatterboxSynthesisOptions | None
    drama3: Drama3Options | None = None


def resolved_speech(
    profile: BackendProfile, manifest: AudiobookManifest
) -> ResolvedSpeech:
    options = profile.options
    if isinstance(options, FakeOptions):
        return ResolvedSpeech(
            profile.voice, options.sample_rate, None, False, None, None
        )
    if isinstance(options, SGLangTurboOptions):
        return ResolvedSpeech(
            profile.voice,
            options.sample_rate,
            None,
            False,
            manifest.voice(profile.voice).reference_audio,
            None,
        )
    if isinstance(options, ChatterboxOptions):
        return ResolvedSpeech(
            profile.voice,
            None,
            None,
            False,
            manifest.voice(profile.voice).reference_audio,
            ChatterboxSynthesisOptions(
                cfg_weight=options.cfg_weight,
                exaggeration=options.exaggeration,
                seed=options.seed,
                variant=options.variant,
                model_directory=options.model_directory,
                model_fingerprint=options.model_fingerprint,
                temperature=options.temperature,
                top_p=options.top_p,
                repetition_penalty=options.repetition_penalty,
            ),
        )
    return ResolvedSpeech(
        profile.voice,
        44100,
        None,
        False,
        manifest.voice(profile.voice).reference_audio,
        None,
        options,
    )


def chunk_chatterbox(
    options: ChatterboxSynthesisOptions | None,
    *,
    chunk_id: str | None = None,
    chapter_id: str,
    chunk_index: int,
    text: str,
) -> ChatterboxSynthesisOptions | None:
    if options is None:
        return None
    material = json.dumps(
        {
            "base_seed": options.seed if options.seed is not None else 0,
            "chunk_id": chunk_id,
            "legacy_chapter_id": chapter_id if chunk_id is None else None,
            "legacy_chunk_index": chunk_index if chunk_id is None else None,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        },
        sort_keys=True,
    ).encode()
    seed = int.from_bytes(hashlib.sha256(material).digest()[:4], "big")
    return replace(options, seed=seed)


def chunk_request(
    manifest: AudiobookManifest,
    chapter_id: str,
    *,
    index: int,
    chunk_id: str,
    chunk: str,
    profile: BackendProfile,
) -> SpeechSynthesisRequest:
    voice, rate, project, use_hd, reference, chatterbox, drama3 = resolved_speech(
        profile, manifest
    )
    if profile.tts_markdown is not None:
        chunk, drama3 = profile.tts_markdown.render(
            chapter_id, chunk_id, chunk, drama=drama3
        )
        if (
            profile.backend == "chatterbox-turbo-sglang"
            and len(chunk) > CHUNK_CHARACTERS
        ):
            raise ValidationError(
                "TTS Markdown exceeds the Chatterbox Turbo input limit"
            )
    return SpeechSynthesisRequest(
        text=chunk,
        backend=profile.backend,
        output_format=AudioFormat.WAV,
        profile=profile.name,
        voice=voice,
        sample_rate=rate,
        project=project,
        use_hd=use_hd,
        reference_audio=reference,
        drama3=drama3,
        chatterbox=chunk_chatterbox(
            chatterbox,
            chunk_id=chunk_id,
            chapter_id=chapter_id,
            chunk_index=index + 1,
            text=chunk,
        ),
    )


@dataclass(slots=True)
class BuildSpeechSession:
    """Open a shared chapter renderer on demand and release its model references."""

    config: BackendSession
    manifest: AudiobookManifest
    log_path: Path
    stack: AsyncExitStack
    service: TextToSpeechService | None = None
    cache_only: bool = False
    batch_budget: AdaptiveBatchBudget | None = None

    async def get(self) -> TextToSpeechService:
        if self.cache_only:
            raise SpeechCacheUnavailableError(
                "Speech cache became unavailable after cache-only preflight"
            )
        if self.service is None:
            self.service = await self.stack.enter_async_context(
                self.config.open(self.manifest, self.log_path)
            )
        return self.service

    async def release(self) -> None:
        if self.service is not None:
            try:
                await self.stack.aclose()
            finally:
                self.service = None


def render_fingerprint(request: SpeechSynthesisRequest, profile: BackendProfile) -> str:
    """Bind local rendered bytes to the configured processor and executor."""
    digest = speech_request_fingerprint(request)
    if not isinstance(profile.options, ChatterboxOptions):
        return digest
    payload = ("local-render-v1", digest, profile.options.device, profile.executor)
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def phoneme_policy_fingerprint(manifest: AudiobookManifest) -> str:
    policy = manifest.whisper_qa
    if not policy.phoneme_alignment:
        return "disabled"
    payload = {
        "version": 1,
        "backend": policy.phoneme_backend,
        "model": policy.phoneme_model,
        "revision": policy.phoneme_revision,
        "language": policy.phoneme_language,
        "minimum_confidence": policy.minimum_phoneme_confidence,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
