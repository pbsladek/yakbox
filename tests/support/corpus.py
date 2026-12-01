"""Audio and voice registry builders for corpus tests."""

from __future__ import annotations

import wave
from pathlib import Path

from yakbox._files import sha256_file


def write_voice(path: Path, *, seconds: int = 20) -> None:
    rate = 16_000
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        for second in range(seconds):
            amplitude = 0 if second in {6, 13} else 2_000
            writer.writeframesraw(
                b"".join(
                    int(amplitude).to_bytes(2, "little", signed=True)
                    for _ in range(rate)
                )
            )


def write_voice_registry(
    path: Path,
    audio: Path,
    *,
    source_digest: str = "a" * 64,
    source_url: str = "https://example.invalid/source.wav",
) -> None:
    digest = sha256_file(audio)
    path.write_text(
        f'''schema_version = 1
rights_policy = "Public domain only"

[voices.reader-one]
file = "voice.wav"
sha256 = "{digest}"
reader = "Reader One"
reader_url = "https://example.invalid/reader"
source_work = "Example"
catalog_url = "https://example.invalid/catalog"
source_url = "{source_url}"
source_sha256 = "{source_digest}"
license_id = "LicenseRef-LibriVox-Public-Domain-US"
rights_url = "https://librivox.org/pages/public-domain/"
source_start_seconds = 0
duration_seconds = 20
sample_rate_hz = 16000
channels = 1
pcm_bits = 16
filters = []
''',
        encoding="utf-8",
    )
