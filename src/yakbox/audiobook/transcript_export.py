"""Generate timed listener transcripts from immutable release masters."""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import atomic_write_bytes
from yakbox.audio.crop import wav_duration_seconds
from yakbox.audiobook.delivery import (
    export_destination,
    publish_export,
    select_audio,
    verify_export_digest,
)
from yakbox.audiobook.manifest import find_target, load_release_targets
from yakbox.audiobook.release_export import (
    load_snapshot,
    snapshot_audio,
)
from yakbox.errors import ArtifactError, ValidationError
from yakbox.local_alignment import open_local_aligner
from yakbox.speech.alignment import (
    AlignmentResult,
    AlignmentToken,
    WindowSpeechAligner,
    lexical_tokens,
)
from yakbox.whisper_models import DEFAULT_WHISPER_MODEL, DEFAULT_WHISPER_REVISION

_WINDOW_SECONDS = 90.0
_OVERLAP_SECONDS = 1.0
_MAX_CAPTION_CHARS = 84
_MAX_CAPTION_SECONDS = 6.0
_CAPTION_GAP_SECONDS = 0.8


@dataclass(frozen=True, slots=True)
class TranscriptExport:
    directory: Path
    files: tuple[str, ...]
    recognizer_fingerprint: str


@dataclass(frozen=True, slots=True)
class Caption:
    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class TranscriptOptions:
    target: str = "default"
    chapter: str | None = None
    format: str = "both"
    model: str = DEFAULT_WHISPER_MODEL
    revision: str | None = None


async def export_transcripts(
    manifest: Path, release_id: str, destination: Path, options: TranscriptOptions
) -> TranscriptExport:
    """Verify archived masters, then publish complete chapter caption files."""
    formats = _formats(options.format)
    targets = load_release_targets(manifest)
    target = find_target(targets, options.target)
    snapshot, raw = load_snapshot(target.output_root, target.name, release_id)
    masters = snapshot_audio(raw, target.output_root, snapshot, "wav")
    files = (
        select_audio(masters, raw.get("chapters"), options.chapter)
        if options.chapter is not None
        else masters
    )
    for path, digest in files:
        verify_export_digest(path, digest)
    language = _snapshot_language(raw.get("book"))
    destination = export_destination(targets, destination)
    revision = options.revision
    if revision is None and options.model == DEFAULT_WHISPER_MODEL:
        revision = DEFAULT_WHISPER_REVISION
    aligner = open_local_aligner(
        "mlx-whisper",
        model=options.model,
        revision=revision,
        prompted_timing=False,
    )
    names = []
    with TemporaryDirectory(
        prefix=".yakbox-transcripts-", dir=destination.parent
    ) as work:
        folder = Path(work)
        for path, digest in files:
            captions = await _recognize_chapter(aligner, path, language)
            verify_export_digest(path, digest)
            for output_format in formats:
                name = f"{path.stem}.{output_format}"
                atomic_write_bytes(
                    folder / name, _serialize_captions(captions, output_format)
                )
                names.append(name)
        publish_export(folder, destination)
    return TranscriptExport(destination, tuple(names), aligner.fingerprint)


def _formats(output: str) -> tuple[str, ...]:
    if output == "both":
        return ("vtt", "srt")
    if output in {"vtt", "srt"}:
        return (output,)
    raise ValidationError("Transcript format must be vtt, srt, or both")


def _snapshot_language(raw: object) -> str:
    if (
        isinstance(raw, dict)
        and isinstance(language := raw.get("language"), str)
        and language
    ):
        return language
    return "en"


async def _recognize_chapter(
    aligner: WindowSpeechAligner, path: Path, language: str
) -> tuple[Caption, ...]:
    duration = wav_duration_seconds(path)
    caption_words: list[AlignmentToken] = []
    cursor = 0.0
    while cursor < duration:
        end = min(duration, cursor + _WINDOW_SECONDS)
        result = await aligner.align_window(
            path,
            "",
            language=language,
            start_seconds=max(0, cursor - _OVERLAP_SECONDS),
            end_seconds=min(duration, end + _OVERLAP_SECONDS),
        )
        for word in _window_words(result, cursor, end, duration=duration):
            if caption_words and _same_timed_word(caption_words[-1], word):
                continue
            caption_words.append(word)
        cursor = end
    if not caption_words:
        raise ArtifactError(f"No timed speech was recognized in {path.name}")
    return _captions(tuple(caption_words))


def _window_words(
    result: AlignmentResult, start: float, stop: float, *, duration: float
) -> tuple[AlignmentToken, ...]:
    display = _display_words(result)
    return tuple(
        AlignmentToken(
            text,
            max(0.0, word.start_seconds),
            min(duration, word.end_seconds),
            word.confidence,
        )
        for word, text in sorted(
            zip(result.tokens, display, strict=True),
            key=lambda item: item[0].start_seconds,
        )
        if _word_in_window(word, start, stop)
    )


def _word_in_window(word: AlignmentToken, start: float, stop: float) -> bool:
    head, tail = word.start_seconds, word.end_seconds
    return (
        math.isfinite(head)
        and math.isfinite(tail)
        and head < tail
        and start <= (head + tail) / 2 < stop
    )


def _display_words(result: AlignmentResult) -> tuple[str, ...]:
    transcript = tuple(result.transcript.split())
    canonical = tuple(word.text for word in result.tokens)
    if tuple(lexical_tokens(piece) for piece in transcript) == tuple(
        lexical_tokens(piece) for piece in canonical
    ):
        return transcript
    return tuple(" ".join(word.split()) for word in canonical)


def _same_timed_word(left: AlignmentToken, right: AlignmentToken) -> bool:
    return right.start_seconds < left.end_seconds and lexical_tokens(
        left.text
    ) == lexical_tokens(right.text)


def _captions(words: tuple[AlignmentToken, ...]) -> tuple[Caption, ...]:
    result: list[Caption] = []
    pending = [words[0]]
    length = len(words[0].text)
    for word in words[1:]:
        if (
            length + len(word.text) + 1 > _MAX_CAPTION_CHARS
            or word.end_seconds - pending[0].start_seconds > _MAX_CAPTION_SECONDS
            or word.start_seconds - pending[-1].end_seconds > _CAPTION_GAP_SECONDS
        ):
            result.append(_caption(pending))
            pending = [word]
            length = len(word.text)
            continue
        pending.append(word)
        length += len(word.text) + 1
    result.append(_caption(pending))
    return tuple(result)


def _caption(words: list[AlignmentToken]) -> Caption:
    text = textwrap.fill(
        " ".join(word.text for word in words), width=42, break_long_words=False
    )
    return Caption(
        words[0].start_seconds, max(word.end_seconds for word in words), text
    )


def _serialize_captions(captions: tuple[Caption, ...], output_format: str) -> bytes:
    blocks = ["WEBVTT"] if output_format == "vtt" else []
    decimal = "." if output_format == "vtt" else ","
    for index, caption in enumerate(captions, 1):
        start = round(caption.start * 1_000)
        end = max(start + 1, round(caption.end * 1_000))
        timing = f"{_timestamp(start, decimal)} --> {_timestamp(end, decimal)}"
        text = escape(caption.text, quote=False)
        blocks.append(f"{index}\n{timing}\n{text}")
    return ("\n\n".join(blocks) + "\n\n").encode()


def _timestamp(milliseconds: int, decimal: str) -> str:
    seconds, fraction = divmod(milliseconds, 1_000)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02}{decimal}{fraction:03}"
