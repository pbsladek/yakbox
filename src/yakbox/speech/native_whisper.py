"""Local, batched Whisper review of timed passages with text-free evidence."""

from __future__ import annotations

import json
import subprocess
import wave
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import atomic_write_json, safe_child, sha256_bytes, sha256_file
from yakbox.audio.processes import run_command
from yakbox.errors import ArtifactError, BackendUnavailableError, WorkerProtocolError
from yakbox.speech.alignment import canonical_tokens, lexical_tokens

_RATE = 16_000
_BATCH = 128
_SAMPLE_WIDTH = 2
type Aliases = Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class Clip:
    id: str
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Differences:
    missing: int
    extra: int
    changed: int

    @property
    def total(self) -> int:
        return self.missing + self.extra + self.changed


@dataclass(frozen=True)
class Evidence:
    differences: dict[str, Differences]
    cached: int


def _tokens(text: str, aliases: Aliases) -> tuple[str, ...]:
    words = canonical_tokens(
        lexical_tokens(text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")), aliases
    )
    return tuple(token for word in words for token in word.split("-"))


def _compare(expected: str, heard: str, aliases: Aliases) -> Differences:
    matcher = SequenceMatcher(
        a=_tokens(expected, aliases), b=_tokens(heard, aliases), autojunk=False
    )
    missing = extra = changed = 0
    for op, a, b, c, d in matcher.get_opcodes():
        if op != "equal":
            shared = min(b - a, d - c)
            changed += shared
            missing += b - a - shared
            extra += d - c - shared
    return Differences(missing, extra, changed)


def _read(wav: wave.Wave_read, clip: Clip) -> bytes:
    rate = wav.getframerate()
    start, end = round(clip.start * rate), round(clip.end * rate)
    if not 0 <= start < end <= wav.getnframes():
        raise ArtifactError("Invalid Whisper audio span")
    wav.setpos(start)
    pcm = wav.readframes(end - start)
    if len(pcm) != _SAMPLE_WIDTH * (end - start):
        raise ArtifactError("Incomplete Whisper audio span")
    return pcm


def _key(
    root: Path | None, identity: str, rate: int, pcm: bytes, clip: Clip
) -> Path | None:
    if root is None:
        return None
    key = sha256_bytes(f"{identity}:{rate}:{sha256_bytes(pcm)}:{clip.text}".encode())
    return safe_child(root, root / f"{key}.json")


def _store(cache: Path | None, diff: Differences) -> None:
    if cache:
        atomic_write_json(
            cache,
            {
                "key": cache.stem,
                "missing": diff.missing,
                "extra": diff.extra,
                "changed": diff.changed,
            },
        )


def _cached(path: Path) -> Differences | None:
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or data.get("key") != path.stem:
            return None
        counts = [data.get(k) for k in ("missing", "extra", "changed")]
        if all(type(v) is int and v >= 0 for v in counts):
            return Differences(*counts)
    except OSError, ValueError:
        pass
    return None


def _run(command: list[str], timeout: int) -> str:
    try:
        result = run_command(command, timeout=timeout)
    except OSError, subprocess.SubprocessError:
        raise BackendUnavailableError("Local Whisper review failed to run") from None
    if result.returncode:
        raise BackendUnavailableError("Check FFmpeg and the native Whisper runtime")
    return result.stdout


def _transcript(line: str, path: Path) -> str:
    try:
        item = json.loads(line)
    except ValueError:
        raise WorkerProtocolError("Invalid native Whisper response") from None
    transcript = item.get("text") if isinstance(item, dict) else None
    if (
        not isinstance(item, dict)
        or item.get("file") != str(path)
        or item.get("finish_reason") != "stop"
        or not isinstance(transcript, str)
    ):
        raise WorkerProtocolError("Incomplete or mismatched native Whisper result")
    return transcript


def _prepare(path: Path, pcm: bytes, rate: int) -> None:
    raw = path if rate == _RATE else path.with_suffix(".source.wav")
    with wave.open(str(raw), "wb") as output:
        output.setparams((1, _SAMPLE_WIDTH, rate, 0, "NONE", ""))
        output.writeframes(pcm)
    if raw != path:
        _run(
            ["ffmpeg", "-v", "error", "-i", str(raw), "-ar", str(_RATE), str(path)], 60
        )


@dataclass(frozen=True)
class NativeWhisper:
    binary: Path
    model: Path

    def _identity(self, language: str, aliases: Aliases) -> str:
        files = sorted(p for p in self.model.iterdir() if p.is_file())
        if not files:
            raise BackendUnavailableError("Select a local native Whisper checkpoint")
        return sha256_bytes(
            json.dumps(
                [
                    "native-review-v1",
                    sha256_file(self.binary),
                    language,
                    aliases,
                    [(p.name, sha256_file(p)) for p in files],
                ],
                sort_keys=True,
            ).encode()
        )

    def _batch(self, files: list[Path], language: str) -> list[str]:
        lines = _run(
            [
                str(self.binary.resolve()),
                "--model-path",
                str(self.model.resolve()),
                "--language",
                language,
                *map(str, files),
            ],
            1800,
        ).splitlines()
        if len(lines) != len(files):
            raise WorkerProtocolError("Expected one Whisper result per passage")
        return [_transcript(line, f) for line, f in zip(lines, files, strict=True)]

    def review(
        self,
        audio: Path,
        clips: list[Clip],
        *,
        cache_root: Path | None,
        language: str,
        aliases: Aliases,
    ) -> Evidence:
        """Cache only comparison counts by actual PCM and inputs."""
        language = language.split("-", maxsplit=1)[0].lower()
        identity = self._identity(language, aliases) if cache_root else ""
        results: dict[str, Differences] = {}
        cached = 0
        with wave.open(str(audio)) as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != _SAMPLE_WIDTH:
                raise ArtifactError("Whisper review requires mono PCM16")
            for group in batched(clips, _BATCH, strict=False):
                with TemporaryDirectory() as temp:
                    pending: dict[Path, tuple[Clip, Path | None]] = {}
                    for i, clip in enumerate(group):
                        pcm = _read(wav, clip)
                        rate = wav.getframerate()
                        cache = _key(cache_root, identity, rate, pcm, clip)
                        if cache and (match := _cached(cache)) is not None:
                            results[clip.id] = match
                            cached += 1
                            continue
                        path = Path(temp) / f"{i}.wav"
                        _prepare(path, pcm, rate)
                        pending[path] = clip, cache
                    if pending:
                        texts = self._batch(list(pending), language)
                        for (clip, cache), text in zip(
                            pending.values(), texts, strict=True
                        ):
                            diff = _compare(clip.text, text, aliases)
                            results[clip.id] = diff
                            _store(cache, diff)
        return Evidence(results, cached)
