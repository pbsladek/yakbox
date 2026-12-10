"""Content-addressed, privacy-safe cache for local Whisper alignments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from yakbox import _json_fields as fields
from yakbox._files import atomic_write_json, safe_child, sha256_file
from yakbox.contracts import is_schema_version
from yakbox.speech.alignment import (
    AlignmentResult,
    WindowSpeechAligner,
)
from yakbox.speech.alignment_document import read_alignment

_CACHE_VERSION = 1


class CachedWhisperAligner:
    """Cache exact aligner requests by audio, model, language, text hash, and range."""

    def __init__(self, delegate: WindowSpeechAligner, root: Path) -> None:
        self.delegate = delegate
        self.root = root.resolve()
        self.hits = 0
        self.misses = 0

    @property
    def fingerprint(self) -> str:
        """Return the wrapped aligner's stable runtime fingerprint."""
        return self.delegate.fingerprint

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> AlignmentResult:
        """Return a cached complete-file alignment or compute it once."""
        return await self._resolve(
            audio,
            expected_text,
            language=language,
            start_seconds=None,
            end_seconds=None,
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
        """Return a cached bounded alignment or compute it once."""
        return await self._resolve(
            audio,
            expected_text,
            language=language,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )

    async def _resolve(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
        start_seconds: float | None,
        end_seconds: float | None,
    ) -> AlignmentResult:
        key = _cache_key(
            audio,
            aligner_fingerprint=self.fingerprint,
            expected_text=expected_text,
            language=language,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
        path = safe_child(self.root, self.root / key[:2] / f"{key}.json")
        cached = _read_cache(path, expected_key=key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        if start_seconds is None or end_seconds is None:
            result = await self.delegate.align(
                audio,
                expected_text,
                language=language,
            )
        else:
            result = await self.delegate.align_window(
                audio,
                expected_text,
                language=language,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
        atomic_write_json(path, _cache_document(key, result))
        return result


def _cache_key(
    audio: Path,
    *,
    aligner_fingerprint: str,
    expected_text: str,
    language: str,
    start_seconds: float | None,
    end_seconds: float | None,
) -> str:
    payload = {
        "version": _CACHE_VERSION,
        "audio_sha256": sha256_file(audio),
        "aligner_fingerprint": aligner_fingerprint,
        "expected_sha256": hashlib.sha256(expected_text.encode()).hexdigest(),
        "language": language.casefold(),
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _cache_document(key: str, result: AlignmentResult) -> dict[str, object]:
    return {
        "cache_version": _CACHE_VERSION,
        "key": key,
        "alignment": {
            "tokens": [asdict(item) for item in result.tokens],
            "speech_regions": [asdict(item) for item in result.speech_regions],
            "backend": result.backend,
            "model": result.model,
            "fingerprint": result.fingerprint,
            "segments": [asdict(item) for item in result.segments],
            "issues": list(result.issues),
            "language": result.language,
            "timing_source": result.timing_source,
            "decode_passes": [
                {**asdict(item), "transcript": ""} for item in result.decode_passes
            ],
            "consensus_score": result.consensus_score,
            "maximum_timing_delta_ms": result.maximum_timing_delta_ms,
            "consensus_reason_codes": list(result.consensus_reason_codes),
            "prompt_sensitivity": result.prompt_sensitivity,
            "clip_start_seconds": result.clip_start_seconds,
            "clip_end_seconds": result.clip_end_seconds,
        },
    }


def _read_cache(path: Path, *, expected_key: str) -> AlignmentResult | None:
    try:
        raw = fields.mapping(json.loads(path.read_text(encoding="utf-8")))
        if (
            not is_schema_version(raw.get("cache_version"), _CACHE_VERSION)
            or raw.get("key") != expected_key
        ):
            return None
        saved = fields.mapping(raw["alignment"])
        # Earlier cache entries predate multi-pass consensus.
        return read_alignment(
            {
                "segments": [],
                "issues": [],
                "timing_source": "unprompted",
                "decode_passes": [],
                "consensus_reason_codes": [],
                "prompt_sensitivity": "not_tested",
                **saved,
            }
        )
    except KeyError, OSError, TypeError, ValueError, OverflowError:
        return None
