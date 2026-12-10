"""Reviewed dialogue-routing and transformation Click commands."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

import click

from yakbox._files import atomic_write_bytes
from yakbox.audiobook import load_manifest, plan_audiobook
from yakbox.audiobook.dialogue import (
    dialogue_transformation_report,
    render_dialogue_routes,
    suggest_dialogue_routes,
)
from yakbox.audiobook.sources import normalize_manifest
from yakbox.cli_callbacks import CommandCallbacks, Emit, callbacks
from yakbox.cli_options import manifest_option
from yakbox.errors import ValidationError, YakboxError


def register_dialogue_commands(
    main: click.Group,
    *,
    emit: Emit,
    fail: Callable[[Exception], NoReturn],
) -> None:
    """Attach the predeclared reviewed-dialogue commands."""
    CommandCallbacks(emit, fail).register(main, dialogue_group)


@click.group("dialogue")
def dialogue_group() -> None:
    """Review speaker routes and transformed dialogue before synthesis."""


@dialogue_group.group("routes")
def dialogue_routes_group() -> None:
    """Generate and validate reviewed speaker-route sidecars."""


@dialogue_routes_group.command("suggest")
@manifest_option
@click.option(
    "--out",
    "output",
    type=click.Path(path_type=Path),
    default="dialogue-routes.toml",
    show_default=True,
    help="Workspace-relative path for the review-required TOML sidecar.",
)
@click.option("--force", is_flag=True, help="Replace an existing suggestion file.")
def dialogue_routes_suggest_command(
    manifest: Path,
    output: Path,
    force: bool,
) -> None:
    """Write source-located route suggestions for explicit human review."""
    try:
        loaded = load_manifest(manifest)
        suggestions = suggest_dialogue_routes(loaded)
        destination = (
            output if output.is_absolute() else loaded.root / output
        ).resolve()
        if not destination.is_relative_to(loaded.root):
            raise ValidationError("Dialogue route output must stay in the workspace")
        if destination.exists() and not force:
            raise ValidationError(
                f"Dialogue route output already exists: {destination}; use --force"
            )
        if not suggestions.routes:
            raise ValidationError("No reviewable dialogue routes were found")
        atomic_write_bytes(
            destination,
            render_dialogue_routes(
                suggestions, relative_to=destination.parent
            ).encode(),
        )
    except (YakboxError, OSError, ValueError) as error:
        callbacks().fail(error)
    callbacks().emit(
        {
            "path": str(destination),
            "suggested_routes": len(suggestions.routes),
            "unresolved_dialogue_paragraphs": suggestions.unresolved,
            "review_required": True,
        },
        f"Wrote {len(suggestions.routes)} route suggestion(s) to {destination}; "
        "review is required",
    )


@dialogue_routes_group.command("check")
@manifest_option
def dialogue_routes_check_command(manifest: Path) -> None:
    """Validate that every enabled sidecar route is approved and applicable."""
    try:
        loaded = load_manifest(manifest)
        if loaded.dialogue.routes is None:
            raise ValidationError("dialogue.routes is not configured")
        document = normalize_manifest(loaded)
        plan_audiobook(loaded, document)
    except YakboxError as error:
        callbacks().fail(error)
    callbacks().emit(
        {"path": str(loaded.dialogue.routes), "ready": True},
        f"Dialogue routes ready: {loaded.dialogue.routes}",
    )


@dialogue_group.command("preview")
@manifest_option
@click.option(
    "--out",
    "output",
    type=click.Path(path_type=Path),
    default="dialogue-preview.json",
    show_default=True,
    help="Workspace-relative path for the explicit-text JSON report.",
)
@click.option("--force", is_flag=True, help="Replace an existing preview report.")
def dialogue_preview_command(manifest: Path, output: Path, force: bool) -> None:
    """Write an explicit-text local preview of routed dialogue transformations."""
    try:
        loaded = load_manifest(manifest)
        destination = (
            output if output.is_absolute() else loaded.root / output
        ).resolve()
        if not destination.is_relative_to(loaded.root):
            raise ValidationError("Dialogue preview output must stay in the workspace")
        if destination.exists() and not force:
            raise ValidationError(
                f"Dialogue preview output already exists: {destination}; use --force"
            )
        report = dialogue_transformation_report(loaded)
        atomic_write_bytes(
            destination,
            (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
            overwrite=force,
        )
    except (YakboxError, OSError, ValueError) as error:
        callbacks().fail(error)
    callbacks().emit(
        {
            "path": str(destination),
            "paragraph_count": report["paragraph_count"],
            "stripped_tag_count": report["stripped_tag_count"],
        },
        f"Dialogue preview written to {destination}",
    )
