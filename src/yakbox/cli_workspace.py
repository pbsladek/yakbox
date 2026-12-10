"""Workspace initialization and shell completion commands."""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import string
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import click
from click.shell_completion import ShellComplete, get_completion_class

from yakbox._files import atomic_write_bytes, safe_child
from yakbox.audiobook.manifest import BookMetadata
from yakbox.audiobook.manuscript_import import (
    IMPORT_FORMATS,
    ImportedManuscript,
    import_manuscript,
)
from yakbox.errors import ValidationError, YakboxError


def register_workspace_commands(
    main: click.Group,
    setup: click.Group,
    *,
    emit: Callable[[dict[str, object], str], None],
    fail: Callable[[Exception], NoReturn],
) -> None:
    """Register workspace helpers without importing the CLI composition root."""

    @main.command("init")
    @click.argument("directory", type=click.Path(path_type=Path), default=".")
    @click.option("--title", default="My Audiobook", help="Set the new book title.")
    @click.option("--author", default="Author Name", help="Set the new book author.")
    @click.option(
        "--narrator", default="Narrator Name", help="Set the narrator credit."
    )
    @click.option("--language", default="en", help="Set the book language metadata.")
    @click.option(
        "--demo",
        is_flag=True,
        help="Create an offline demo with the fake speech backend.",
    )
    @click.option(
        "--source",
        "sources",
        multiple=True,
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="Import Markdown, text, DOCX, or EPUB. Repeat in chapter order.",
    )
    @click.option(
        "--credits",
        is_flag=True,
        help="Create opening and closing credits from book metadata.",
    )
    def init_command(  # noqa: PLR0917 - Click supplies the callback parameters
        directory: Path,
        title: str,
        author: str,
        narrator: str,
        language: str,
        demo: bool,
        sources: tuple[Path, ...],
        credits: bool,
    ) -> None:
        """Initialize a minimal audiobook workspace."""
        for name, value in (
            ("title", title),
            ("author", author),
            ("narrator", narrator),
            ("language", language),
        ):
            if not value.strip():
                raise click.BadParameter("must not be blank", param_hint=f"--{name}")
        try:
            manifest, copied = _initialize_workspace(
                directory,
                BookMetadata(
                    title=title, author=author, narrator=narrator, language=language
                ),
                demo=demo,
                sources=sources,
                credits=credits,
                file_metadata=frozenset(
                    field
                    for field in ("title", "author", "language")
                    if click.get_current_context().get_parameter_source(field)
                    is click.core.ParameterSource.DEFAULT
                ),
            )
        except (YakboxError, OSError) as error:
            fail(error)
        backend = "fake" if demo else "chatterbox-local"
        next_command = (
            ("yakbox", "check", "--manifest", str(manifest))
            if demo
            else ("yakbox", "doctor", "--manifest", str(manifest), "--deep")
        )
        source_paths = "\n".join(f"  {path}" for path in copied)
        message = (
            f"Created {manifest}\n"
            f"Editable manuscript files\n{source_paths}\n"
            f"Next command · {shlex.join(next_command)}"
        )
        if not demo and importlib.util.find_spec("chatterbox") is None:
            message += (
                "\nInstall Yakbox with the local extra to enable Chatterbox. "
                "Run yakbox doctor before building."
            )
        emit(
            {
                "manifest": str(manifest),
                "source": str(copied[0]),
                "sources": [str(path) for path in copied],
                "backend": backend,
                "next_argv": list(next_command),
            },
            message,
        )

    @setup.command("completion")
    @click.option(
        "--shell",
        type=click.Choice(["bash", "zsh", "fish"]),
        required=True,
        help="Select the shell for the completion script.",
    )
    def completion_command(shell: str) -> None:
        """Print a shell completion script for the yakbox executable."""
        completion = get_completion_class(shell)
        if completion is None:
            raise click.BadParameter("unsupported shell", param_hint="--shell")
        # The target shell may be installed on a different machine.
        script = ShellComplete.source(
            completion(main, {}, "yakbox", "_YAKBOX_COMPLETE")
        )
        context = click.get_current_context().find_root()
        if context.params.get("json_output"):
            emit({"shell": shell, "script": script}, "")
        elif not context.params.get("quiet"):
            click.echo(script)


def _initialize_workspace(
    directory: Path,
    book: BookMetadata,
    *,
    demo: bool,
    sources: tuple[Path, ...] = (),
    credits: bool = False,
    file_metadata: frozenset[str] = frozenset(),
) -> tuple[Path, tuple[Path, ...]]:
    root = directory.resolve()
    manifest = safe_child(root, root / "yakbox.toml")
    pronunciation_path = safe_child(root, root / "pronunciations.toml")
    if manifest.exists():
        raise click.ClickException(f"Manifest already exists: {manifest}")
    imports, metadata = _source_imports(root, sources)
    if metadata is not None:
        book = replace(
            book,
            title=metadata.title or book.title
            if "title" in file_metadata
            else book.title,
            author=metadata.author or book.author
            if "author" in file_metadata
            else book.author,
            language=metadata.language or book.language
            if "language" in file_metadata
            else book.language,
        )
    if credits:
        imports = _with_credits(root, book, imports)
    paths = tuple(path for path, _ in imports)
    source_list = ", ".join(
        _toml_string(path.relative_to(root).as_posix()) for path in paths
    )
    profile = _starter_profile(demo)
    demo_targets = _DEMO_TARGETS if demo else ""
    template = f""""$schema" = "https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"
schema_version = 1
sources = [{source_list}]
pronunciations = "pronunciations.toml"

[book]
title = {_toml_string(book.title)}
author = {_toml_string(book.author or "Author Name")}
narrator = {_toml_string(book.narrator or "Narrator Name")}
language = {_toml_string(book.language)}

[voices.narrator]
display_name = "Narrator"
rights_basis = "not_applicable"

[profiles.default]
{profile}

[targets.default]
profile = "default"
output_root = "build/yakbox"
chunk_chars = 2800
mastering = true
wav_sample_rate = 44100
mp3_bitrate = "192k"
m4b = false
provider_concurrency = 5
media_concurrency = 2

{demo_targets}

[repairs]
mode = "context"
takes = 4
whisper_qa = true
rebuild_on_approval = true

[retention]
keep_successful_runs = 3
audition_days = 30
preview_days = 7
raw_until_release = true
"""
    pronunciations = """schema_version = 1

# [[terms]]
# written = "Example"
# spoken = "Egg zample"
# language = "en"
# match = "whole_word"
# case = "sensitive"
# priority = 100
# status = "approved"
# enabled = true
"""
    for path, payload in imports:
        if payload is not None and not path.exists():
            atomic_write_bytes(path, payload)
    if not pronunciation_path.exists():
        atomic_write_bytes(pronunciation_path, pronunciations.encode())
    atomic_write_bytes(manifest, template.encode())
    return manifest, paths


type _ManuscriptFiles = tuple[tuple[Path, bytes | None], ...]


def _source_imports(
    root: Path, sources: tuple[Path, ...]
) -> tuple[_ManuscriptFiles, ImportedManuscript | None]:
    source_root = safe_child(root, root / "source")
    if not sources:
        return (
            (
                (
                    safe_child(source_root, source_root / "book.md"),
                    b"# Chapter One\n\nReplace this text with your manuscript.\n",
                ),
            ),
            None,
        )
    names: set[str] = set()
    result: list[tuple[Path, bytes | None]] = []
    metadata: ImportedManuscript | None = None
    for source in sources:
        name, data, imported = _input_manuscript(source)
        key = name.casefold()
        if key in names:
            raise ValidationError(f"Duplicate manuscript filename: {name}")
        names.add(key)
        destination = safe_child(source_root, source_root / name)
        if destination.exists() and destination.read_bytes() != data:
            raise ValidationError(
                f"Manuscript destination already exists: {destination}"
            )
        result.append((destination, data))
        if metadata is None:
            metadata = imported
    return tuple(result), metadata


def _input_manuscript(source: Path) -> tuple[str, bytes, ImportedManuscript | None]:
    suffix = source.suffix.casefold()
    if suffix in IMPORT_FORMATS:
        imported = import_manuscript(source)
        return source.with_suffix(".md").name, imported.markdown, imported
    if suffix not in {".md", ".txt"}:
        raise ValidationError("Manuscript sources must use .md, .txt, .docx, or .epub")
    data = source.read_bytes()
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValidationError(
            f"Manuscript is not valid UTF-8: {source.name}"
        ) from error
    return source.name, data, None


def _with_credits(
    root: Path, book: BookMetadata, sources: tuple[tuple[Path, bytes | None], ...]
) -> tuple[tuple[Path, bytes | None], ...]:
    source_root = safe_child(root, root / "source")
    title = _credit_text(book.title)
    author = _credit_text(book.author or "Author Name")
    narrator = _credit_text(book.narrator or "Narrator Name")
    output = (
        (
            "opening-credits.md",
            f"# Opening Credits\n\n{title}, by {author}. Read by {narrator}.\n",
        ),
        (
            "closing-credits.md",
            f"# Closing Credits\n\nYou have been listening to {title}, by {author}. "
            f"Read by {narrator}.\n",
        ),
    )
    paths = {path.name.casefold() for path, _ in sources}
    credits: list[tuple[Path, bytes]] = []
    for name, text in output:
        destination = safe_child(source_root, source_root / name)
        if destination.name.casefold() in paths:
            raise ValidationError(
                f"Credit filename conflicts with a manuscript: {name}"
            )
        payload = text.encode()
        if destination.exists() and destination.read_bytes() != payload:
            raise ValidationError(f"Credit file already exists: {destination}")
        credits.append((destination, payload))
    return (credits[0], *sources, credits[1])


def _credit_text(value: str) -> str:
    pattern = f"[{re.escape(string.punctuation)}]"
    return re.sub(pattern, lambda match: chr(92) + match[0], " ".join(value.split()))


_DEMO_TARGETS = """[targets.draft]
extends = "default"
output_root = "build/yakbox-draft"
chunk_chars = 1200
mastering = false
through_stage = "synthesize"

[targets.proof]
extends = "default"
output_root = "build/yakbox-proof"
mastering = false

[targets.release]
extends = "default"
output_root = "build/yakbox-release"
m4b = true
quality_min_lufs = -23.0
quality_max_lufs = -16.0
quality_max_true_peak_dbfs = -1.0
quality_max_leading_silence_seconds = 2.0
quality_max_trailing_silence_seconds = 2.0"""


def _starter_profile(demo: bool) -> str:
    if demo:
        return 'backend = "fake"\nvoice = "narrator"\nsample_rate = 16000'
    return (
        'backend = "chatterbox-local"\nvoice = "narrator"\ndevice = "auto"\n'
        "max_processes = 1\nthreads_per_process = 1"
    )


def _toml_string(value: str) -> str:
    # TOML also requires escaping DEL, which JSON leaves untouched.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
