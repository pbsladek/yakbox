"""Profile-scoped performance text anchored to canonical audiobook chunks."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from yakbox._files import atomic_write_bytes
from yakbox.errors import ValidationError
from yakbox.speech.alignment import lexical_tokens
from yakbox.speech.models import Drama3Options

_HEADING = re.compile(r"## ([^\s/]+)/([0-9a-f]{24})")
_POINT_CUE = re.compile(r"\[(?:laughs|sighs)\]")
_MIN_GAP_MS = 200
_MAX_GAP_MS = 2000


@dataclass(frozen=True, slots=True)
class PerformancePassage:
    text: str
    direction: str = ""
    gap_after_ms: int | None = None
    keep: bool = False

    def section(self, chapter: str, chunk_id: str) -> str:
        lines = [f"## {chapter}/{chunk_id}", ""]
        if self.direction:
            lines.append(f"> Direction: {self.direction}")
        if self.gap_after_ms is not None:
            lines.append(f"> Gap after: {self.gap_after_ms}ms")
        if self.keep:
            lines.append("> Keep: true")
        if lines[-1]:
            lines.append("")
        return "\n".join([*lines, self.text, ""])


def _passage(lines: list[str]) -> PerformancePassage:
    direction = ""
    gap = None
    keep = False
    while lines and lines[0].startswith(">"):
        line = lines.pop(0)
        if line.startswith("> Direction:") and not direction:
            direction = line.removeprefix("> Direction:").strip()
            if not direction:
                raise ValidationError("An empty TTS Markdown direction is invalid")
        elif line == "> Keep: true" and not keep:
            keep = True
        elif (
            match := re.fullmatch(r"> Gap after: ([0-9]{1,4})ms", line)
        ) and gap is None:
            gap = int(match[1])
            if not _MIN_GAP_MS <= gap <= _MAX_GAP_MS:
                raise ValidationError("TTS Markdown gap must be 200 to 2000ms")
        else:
            raise ValidationError("Unknown or duplicate TTS Markdown control")
    if not lines or any(line.startswith(">") for line in lines):
        raise ValidationError("Expected performance text after the optional direction")
    return PerformancePassage(" ".join(lines), direction, gap, keep)


@dataclass(frozen=True, slots=True)
class TtsMarkdown:
    path: Path
    passages: Mapping[tuple[str, str], PerformancePassage]

    def write(self) -> None:
        sections = (entry.section(*key) for key, entry in self.passages.items())
        atomic_write_bytes(self.path, "\n".join(sections).encode())

    def render(
        self,
        chapter: str,
        chunk_id: str,
        canonical: str,
        *,
        drama: Drama3Options | None,
    ) -> tuple[str, Drama3Options | None]:
        passage = self.passages.get((chapter, chunk_id))
        if passage is None:
            return canonical, drama
        text = passage.text
        if passage.gap_after_ms is not None and drama is None:
            raise ValidationError("Passage gaps require a Drama 3 profile")
        if passage.direction:
            if drama is None:
                raise ValidationError("Passage directions require a Drama 3 profile")
            drama = replace(drama, direction=passage.direction)
        if drama is not None and len(text) > drama.text_limit:
            raise ValidationError("TTS Markdown exceeds the Drama 3 input limit")
        spoken = _POINT_CUE.sub(" ", text) if drama else text
        if "[" in spoken or "]" in spoken:
            raise ValidationError(
                f"Unsupported TTS Markdown cue for {chapter}/{chunk_id}"
            )
        if lexical_tokens(spoken) != lexical_tokens(canonical):
            raise ValidationError(
                f"TTS Markdown changes spoken words for {chapter}/{chunk_id}"
            )
        return text, drama


def load_tts_markdown(path: Path) -> TtsMarkdown:
    if not path.name.endswith(".tts.md"):
        raise ValidationError("tts_markdown must name a .tts.md file")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise ValidationError("Cannot read UTF-8 TTS Markdown") from error
    passages: dict[tuple[str, str], list[str]] = {}
    current: list[str] | None = None
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        if match := _HEADING.fullmatch(line):
            key = (match[1], match[2])
            if key in passages:
                raise ValidationError(
                    f"Duplicate TTS Markdown heading at line {number}"
                )
            current = passages[key] = []
        elif line.startswith("#") or current is None:
            raise ValidationError(
                f"Expected TTS Markdown chunk heading at line {number}"
            )
        else:
            current.append(line)
    if not passages or not all(passages.values()):
        raise ValidationError("TTS Markdown requires text in every chunk section")
    return TtsMarkdown(
        path, MappingProxyType({k: _passage(v) for k, v in passages.items()})
    )
