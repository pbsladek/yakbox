"""Wire representation shared by local synthesis transports."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from yakbox.errors import BuildError
from yakbox.speech.models import AudioFormat, SpeechArtifact


def encode_artifact(artifact: SpeechArtifact) -> dict[str, object]:
    return {
        "path": str(artifact.path),
        "backend": artifact.backend,
        "voice": artifact.voice,
        "output_format": artifact.output_format.value,
        "bytes_written": artifact.bytes_written,
        "sha256": artifact.sha256,
        "duration_seconds": artifact.duration_seconds,
        "sample_rate": artifact.sample_rate,
    }


def _string(raw: dict[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BuildError(f"Synthesis result has invalid {key}")
    return value


def decode_artifact(value: object) -> SpeechArtifact:
    if not isinstance(value, dict):
        raise BuildError("Synthesis result is invalid")
    size = value.get("bytes_written")
    rate = value.get("sample_rate")
    seconds = value.get("duration_seconds")
    digest = _string(value, "sha256")
    if type(size) is not int or size < 0:
        raise BuildError("Synthesis result has invalid bytes_written")
    if rate is not None and (type(rate) is not int or rate < 1):
        raise BuildError("Synthesis result has invalid sample_rate")
    if seconds is not None and (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or seconds < 0
        or seconds > sys.float_info.max
        or not math.isfinite(seconds)
    ):
        raise BuildError("Synthesis result has invalid duration_seconds")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise BuildError("Synthesis result has invalid sha256")
    try:
        fmt = AudioFormat(_string(value, "output_format"))
    except ValueError as error:
        raise BuildError("Synthesis result has invalid output_format") from error
    return SpeechArtifact(
        path=Path(_string(value, "path")).resolve(),
        backend=_string(value, "backend"),
        voice=_string(value, "voice"),
        output_format=fmt,
        bytes_written=size,
        sha256=digest,
        duration_seconds=float(seconds) if seconds is not None else None,
        sample_rate=rate,
    )
