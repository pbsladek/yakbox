"""Offline completion of names from the current command's audiobook manifest."""

from __future__ import annotations

from pathlib import Path
from typing import override

import click
from click.core import ParameterSource
from click.shell_completion import CompletionItem

from yakbox._files import safe_child
from yakbox.audiobook.delivery import snapshot_chapter_titles
from yakbox.audiobook.manifest import find_target, load_manifest, load_release_targets
from yakbox.audiobook.release_export import (
    load_snapshot,
    resolve_release_id,
)
from yakbox.audiobook.sources import normalize_manifest
from yakbox.errors import YakboxError

_CHAPTER_OPTIONS = {"chapter", "chapter_id", "chapter_selector", "exclude_chapters"}
_RELEASE_REFERENCES = {"release_id", "since", "left", "right"}
_TARGET_NAMES = {"target", "targets", "target_name"}
_MANIFEST_NAMES = (
    _CHAPTER_OPTIONS | _RELEASE_REFERENCES | _TARGET_NAMES | {"profile", "profiles"}
)


class _ManifestName(click.types.StringParamType):
    @override
    def shell_complete(
        self, ctx: click.Context, param: click.Parameter, incomplete: str
    ) -> list[CompletionItem]:
        value = ctx.params.get("manifest")
        manifest = (
            Path(value)
            if isinstance(value, (str, Path))
            else discover_manifest(Path.cwd())
        )
        name = param.name or ""
        prefix = ""
        if name in _CHAPTER_OPTIONS and "," in incomplete:
            prefix, _, incomplete = incomplete.rpartition(",")
            prefix += ","
        try:
            candidates = _completion_names(ctx, manifest, name)
        except YakboxError, OSError, ValueError:
            return []
        return [
            CompletionItem(prefix + item)
            for item in sorted(candidates)
            if item.startswith(incomplete)
        ]


def _completion_names(ctx: click.Context, path: Path, name: str) -> tuple[str, ...]:
    target = _target_name(ctx)
    if name in _RELEASE_REFERENCES:
        return _release_ids(path, target)
    if name in _CHAPTER_OPTIONS:
        reference = _release_argument(ctx)
        if reference is not None:
            return _archived_chapter_ids(path, target, reference)
        manifest = load_manifest(path)
        document = normalize_manifest(manifest, target_name=target)
        return tuple(chapter.id for chapter in document.chapters)
    manifest = load_manifest(path)
    entries = manifest.targets if name in _TARGET_NAMES else manifest.profiles
    return tuple(item.name for item in entries)


def _release_argument(ctx: click.Context) -> str | None:
    reference = ctx.params.get("release_id")
    if isinstance(reference, str):
        return reference
    # An unfinished option can leave the release positional argument in ctx.args.
    if ctx.args and any(
        isinstance(param, click.Argument) and param.name == "release_id"
        for param in ctx.command.params
    ):
        return ctx.args[0]
    return None


def _target_name(ctx: click.Context) -> str:
    selected = (
        ctx.params.get("target")
        or ctx.params.get("targets")
        or ctx.params.get("target_name")
    )
    if isinstance(selected, tuple) and selected:
        selected = selected[0]
    return selected if isinstance(selected, str) else "default"


def _release_ids(path: Path, target: str) -> tuple[str, ...]:
    output = find_target(load_release_targets(path), target).output_root
    releases = safe_child(output, output / "release")
    ids = tuple(
        entry.parent.name
        for entry in releases.glob("*/release.json")
        if entry.is_file() and not entry.is_symlink() and not entry.parent.is_symlink()
    )
    return (*ids, "latest")


def _archived_chapter_ids(path: Path, target: str, reference: str) -> tuple[str, ...]:
    output = find_target(load_release_targets(path), target).output_root
    reference = resolve_release_id(path, target, reference)
    _, snapshot = load_snapshot(output, target, reference)
    return tuple(snapshot_chapter_titles(snapshot.get("chapters")))


def discover_manifest(directory: Path) -> Path:
    """Find the nearest project manifest from the requested directory."""
    root = directory.resolve()
    for parent in (root, *root.parents):
        path = parent / "yakbox.toml"
        if path.is_file():
            return path
    return root / "yakbox.toml"


def _discover_default(
    ctx: click.Context, param: click.Parameter, value: Path | None
) -> Path | None:
    if ctx.get_parameter_source(param.name or "") is ParameterSource.DEFAULT:
        return discover_manifest(Path.cwd())
    return value


def configure_cli_completion(root: click.Command) -> None:
    """Complete manifest targets and profiles on commands with a manifest input."""
    has_manifest = any(parameter.name == "manifest" for parameter in root.params)
    if has_manifest:
        for parameter in root.params:
            if parameter.name == "manifest" and parameter.default == "yakbox.toml":
                parameter.callback = _discover_default
            if parameter.type is click.STRING and parameter.name in _MANIFEST_NAMES:
                parameter.type = _ManifestName()
    if isinstance(root, click.Group):
        for command in root.commands.values():
            configure_cli_completion(command)
