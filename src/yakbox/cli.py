from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import unicodedata
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, NoReturn

import click
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
from rich.table import Table

from yakbox._files import sha256_file
from yakbox._version import show_version
from yakbox.audio import inspect_audio
from yakbox.audio.clip import MAX_CLIP_FADE_MS, clip_wav
from yakbox.audiobook import (
    ArtifactKind,
    BuildProgress,
    BuildProgressCallback,
    BuildResult,
    apply_cache_cleanup,
    apply_cleanup,
    assemble_release,
    audit_pronunciations,
    audition_audiobook,
    check_release,
    diff_releases,
    explain_synthesis_chunk,
    export_shard_manifests,
    inventory_artifacts,
    inventory_synthesis_cache,
    load_manifest,
    plan_audiobook,
    plan_cache_cleanup,
    plan_cleanup,
    preflight_audiobook_build,
    preview_audiobook,
    purge_trash,
    repair_artifact_metadata,
    restore_trash,
    verify_shard_manifests,
)
from yakbox.audiobook.artifacts import verify_artifact
from yakbox.audiobook.build import (
    PreparedBuild,
    ReleaseListing,
    execute_prepared,
    list_releases,
    prepare_build,
    publication_label,
    publish_completed_build,
)
from yakbox.audiobook.manifest import MAX_MEDIA_CONCURRENCY, AudiobookManifest
from yakbox.audiobook.planner import BuildStage, _select_chapters
from yakbox.audiobook.release_assembly import assemble_snapshot
from yakbox.audiobook.release_export import export_release
from yakbox.audiobook.scene_preview import preview_scene
from yakbox.audiobook.sources import PronunciationAudit, normalize_manifest
from yakbox.audiobook.status import read_run_history
from yakbox.audiobook.transcript_export import TranscriptOptions, export_transcripts
from yakbox.chatterbox_models import VARIANTS, record_snapshot, verify_snapshot
from yakbox.cli_completion import configure_cli_completion
from yakbox.cli_dialogue import register_dialogue_commands
from yakbox.cli_help import configure_cli_help
from yakbox.cli_migrate import register_migration_commands
from yakbox.cli_options import (
    audio_output_options,
    explicit_text_options,
    text_file_option,
    timestamp_seconds,
)
from yakbox.cli_queue import register_queue_commands
from yakbox.cli_repair import register_repair_commands
from yakbox.cli_runtime import register_runtime_commands
from yakbox.cli_status import status_failures, status_timings, watch_status
from yakbox.cli_whisper import register_whisper_commands
from yakbox.cli_workspace import _toml_string, register_workspace_commands
from yakbox.config import YakboxConfig, load_config
from yakbox.contracts import runtime_metadata
from yakbox.diagnostics import DiagnosticStatus, run_doctor
from yakbox.direct_batch import synthesize_batch
from yakbox.direct_join import join_clips
from yakbox.direct_speech import synthesize_profile_text, synthesize_text
from yakbox.errors import (
    BuildError,
    ValidationError,
    YakboxError,
    stable_error_code,
)
from yakbox.playback import play_audio
from yakbox.speech import (
    AudioFormat,
    BackendCapabilities,
    ChatterboxSynthesisOptions,
    HostedUsageSnapshot,
    SpeechArtifact,
    SpeechSynthesisRequest,
    SpeechTransformationRequest,
    open_speech_backend,
    open_transformation_backend,
)
from yakbox.textutils import read_batch_rows

console = Console(stderr=False)
error_console = Console(stderr=True)


class Context:
    def __init__(self, *, json_output: bool, quiet: bool, verbose: bool) -> None:
        self.json_output = json_output
        self.quiet = quiet
        self.verbose = verbose


class YakboxGroup(click.Group):
    """Preserve machine-readable output even when Click rejects arguments."""

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,  # noqa: ANN401 - matches Click's dynamic override
    ) -> Any:  # noqa: ANN401 - Click's main() return type is dynamic
        arguments = list(args) if args is not None else sys.argv[1:]
        if not standalone_mode:
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        json_requested = "--json" in arguments
        try:
            result = super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=False,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        except click.ClickException as error:
            if json_requested:
                _emit_bootstrap_error(
                    code=_click_error_code(error),
                    message=error.format_message(),
                    exit_code=error.exit_code,
                    command=_command_hint(arguments),
                )
            error.show()
            raise SystemExit(error.exit_code) from error
        except click.Abort:
            if json_requested:
                _emit_bootstrap_error(
                    code="interrupted",
                    message="Operation interrupted",
                    exit_code=130,
                    status="aborted",
                    command=_command_hint(arguments),
                )
            click.echo("Aborted!", err=True)
            raise SystemExit(130) from None
        except Exception:
            if json_requested:
                _emit_bootstrap_error(
                    code="internal_error",
                    message="An unexpected internal error occurred",
                    exit_code=1,
                    command=_command_hint(arguments),
                )
            raise
        raise SystemExit(result if isinstance(result, int) else 0)


def _context() -> Context:
    context = click.get_current_context().find_root().obj
    if isinstance(context, Context):
        return context
    return Context(json_output=False, quiet=False, verbose=False)


@click.group(
    cls=YakboxGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=False,
)
@click.option(
    "--version",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=show_version,
    help="Show the version and build commit, then exit.",
)
@click.option("--json", "json_output", is_flag=True, help="Emit versioned JSON.")
@click.option("--no-color", is_flag=True, help="Disable color output.")
@click.option("-q", "--quiet", is_flag=True, help="Suppress non-error output.")
@click.option("-v", "--verbose", is_flag=True, help="Show safe diagnostic detail.")
@click.pass_context
def main(
    context: click.Context,
    json_output: bool,
    no_color: bool,
    quiet: bool,
    verbose: bool,
) -> None:
    """Build reproducible audiobooks and use speech backends directly."""
    if quiet and verbose:
        raise click.UsageError("--quiet and --verbose are mutually exclusive")
    if no_color or os.environ.get("NO_COLOR"):
        console.no_color = True
        error_console.no_color = True
    context.obj = Context(json_output=json_output, quiet=quiet, verbose=verbose)


@main.command("validate")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
def validate_command(manifest: Path) -> None:
    """Validate an audiobook manifest and normalized source."""
    try:
        loaded = load_manifest(manifest)
        document = normalize_manifest(loaded)
        attribution_findings: dict[str, dict[str, object]] = {}
        for target in loaded.targets:
            plan = plan_audiobook(loaded, document, target_name=target.name)
            for finding in plan.attribution_findings:
                value = finding.to_dict(root=loaded.root)
                attribution_findings[json.dumps(value, sort_keys=True)] = value
    except YakboxError as error:
        _fail(error)
    findings = list(attribution_findings.values())
    _emit(
        {
            "manifest": str(loaded.path),
            "chapters": len(document.chapters),
            "document_sha256": document.sha256,
            "attribution_finding_count": len(findings),
            "attribution_findings": findings,
        },
        f"Valid: {len(document.chapters)} chapter(s); "
        f"{len(findings)} attribution suggestion(s)",
    )


@main.command("chapters")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", help="Use this target's source normalization.")
@click.option("--chapter", help="Filter by chapter number, range, ID, or title.")
def chapters_command(manifest: Path, target: str | None, chapter: str | None) -> None:
    """List chapter IDs, titles, and spoken source ranges."""
    try:
        loaded = load_manifest(manifest)
        document = normalize_manifest(loaded, target_name=target)
        chapters = _select_chapters(document.chapters, chapter)
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    entries = [
        {
            "id": item.id,
            "order": item.order,
            "title": item.title,
            "source": item.source_path.relative_to(loaded.root).as_posix(),
            "start_line": min(segment.source.start_line for segment in item.segments),
            "end_line": max(segment.source.end_line for segment in item.segments),
        }
        for item in chapters
    ]
    _emit(
        {"chapters": entries},
        "\n".join(
            f"{item['order']}  {item['id']}  {item['title']}  "
            f"{item['source']}:{item['start_line']}-{item['end_line']}"
            for item in entries
        ),
    )


@main.command("plan")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option("--chapter", "--chapters")
def plan_command(manifest: Path, target: str, chapter: str | None) -> None:
    """Resolve a deterministic build plan without generating audio."""
    try:
        loaded = load_manifest(manifest)
        prepared = prepare_build(loaded, target_name=target, chapter_selector=chapter)
        plan = prepared.plan
        preflight = prepared.preflight()
    except (YakboxError, ValueError) as error:
        _fail(error)
    _emit(
        {
            **prepared.plan_document(),
            "change_summary": preflight.change_summary.to_dict(),
            "preflight": preflight.to_dict(),
        },
        f"{len(plan.nodes)} nodes; plan {plan.fingerprint[:12]}; "
        f"synthesize {preflight.pending_synthesis_chunks}/"
        f"{preflight.synthesis_chunks} chunk(s), "
        f"inspect {preflight.affected_join_count} affected join(s)"
        + (
            f" · {preflight.time_estimate.summary()}" if preflight.time_estimate else ""
        ),
    )


@main.group("pronunciations")
def pronunciations_group() -> None:
    """Inspect the pronunciation lexicon against speakable source text."""


@pronunciations_group.command("audit")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option(
    "--fail-unused",
    is_flag=True,
    help="Exit non-zero when an approved rule has no source matches.",
)
@click.option("--term", help="Show matches and shadowing for this written term.")
def pronunciations_audit_command(
    manifest: Path, fail_unused: bool, term: str | None
) -> None:
    """Report applied, unused, and priority-shadowed pronunciation rules."""
    try:
        loaded = load_manifest(manifest)
        audit = audit_pronunciations(
            loaded.sources,
            loaded.pronunciations,
            max_pause_ms=loaded.max_pause_ms,
            strip_attribution_tags=loaded.dialogue.strip_attribution_tags,
            dialogue_routes=loaded.dialogue.routes,
            expressive_tag_handling=loaded.dialogue.expressive_tag_handling,
            retain_first_attribution_per_scene=(
                loaded.dialogue.retain_first_attribution_per_scene
            ),
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    if term is not None:
        wanted = unicodedata.normalize("NFC", term.strip()).casefold()
        audit = PronunciationAudit(
            tuple(rule for rule in audit.rules if rule.written.casefold() == wanted)
        )
    report = audit.to_dict(root=loaded.root)
    message = _pronunciation_audit_message(audit, loaded.root, term)
    failed = fail_unused and audit.unused_rules > 0
    _emit(
        report,
        message,
        status="partial_failure" if failed else "ok",
        exit_code=1 if failed else 0,
    )
    if failed:
        raise click.exceptions.Exit(1)


def _pronunciation_audit_message(
    audit: PronunciationAudit, root: Path, term: str | None
) -> str:
    summary = (
        f"{len(audit.rules)} rule(s): {audit.unused_rules} unused, "
        f"{audit.shadowed_matches} shadowed match(es)"
    )
    if term is None:
        return summary
    lines = [summary]
    for rule in audit.rules:
        lines.append(f"{rule.written} → {rule.spoken} (priority {rule.priority})")
        lines.extend(
            f"  {item.path.relative_to(root)}:{item.start_line} applied"
            for item in rule.locations
        )
        for shadow in rule.shadowed_locations:
            blockers = ", ".join(
                f"{blocker.written} (priority {blocker.priority})"
                for blocker in shadow.blockers
            )
            source = shadow.source
            lines.append(
                f"  {source.path.relative_to(root)}:{source.start_line} "
                f"shadowed by {blockers}"
            )
    return "\n".join(lines)


@main.command("build")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option(
    "--target",
    "targets",
    multiple=True,
    default=("default",),
    help="Build this target. Repeat to build sequentially in the given order.",
)
@click.option(
    "--mode",
    type=click.Choice(["draft", "proof", "release"]),
    help="Select a target named draft, proof, or release.",
)
@click.option("--chapter", "--chapters")
@click.option(
    "--changed",
    is_flag=True,
    help="Build only chapters changed since the last success.",
)
@click.option(
    "--failed", is_flag=True, help="Build only chapters from the latest failed run."
)
@click.option(
    "--missing",
    is_flag=True,
    help="Build only chapters with missing or invalid artifacts.",
)
@click.option(
    "--since",
    metavar="RELEASE_ID_OR_PATH",
    help="With --changed, compare against a release manifest.",
)
@click.option("--profile")
@click.option("--resume/--no-resume", default=True, show_default=True)
@click.option("--dry-run", is_flag=True)
@click.option(
    "--from",
    "from_stage",
    type=click.Choice(
        ["synthesize", "master", "verify_manuscript", "encode_mp3", "inspect"]
    ),
)
@click.option(
    "--through",
    "through_stage",
    type=click.Choice(
        ["synthesize", "master", "verify_manuscript", "encode_mp3", "inspect"]
    ),
)
@click.option(
    "--stage",
    type=click.Choice(["synthesize", "master", "encode_mp3", "inspect"]),
    help="Run exactly one stage; cannot be combined with --from/--through.",
)
@click.option(
    "--no-progress", is_flag=True, help="Disable the interactive progress bar."
)
@click.option(
    "--exclude-chapter",
    "exclude_chapters",
    multiple=True,
    help="Skip this chapter selector. May be repeated.",
)
@click.option(
    "--media-jobs",
    type=click.IntRange(1, MAX_MEDIA_CONCURRENCY),
    help="Override media concurrency for this invocation.",
)
@click.option(
    "--publish",
    is_flag=True,
    help="Publish an immutable local snapshot after each successful full build.",
)
@click.option(
    "--memory-aware", is_flag=True, help="Bound local batches using measured memory."
)
@click.option("--label", help="Label the published snapshot.")
@click.option(
    "--cache-only", is_flag=True, help="Build only with verified cached speech."
)
@click.option(
    "--max-chapters",
    type=click.IntRange(min=1),
    help="With --missing, build at most this many missing chapters.",
)
@click.option(
    "--keep-going",
    is_flag=True,
    help="Continue with independent chapters after a failure.",
)
@click.option(
    "--refresh-from",
    type=click.Choice(["master", "encode_mp3"]),
    help="Regenerate media from this stage using verified existing inputs.",
)
def build_command(  # noqa: PLR0913,PLR0917 - Click injects CLI parameters.
    manifest: Path,
    targets: tuple[str, ...],
    mode: str | None,
    chapter: str | None,
    changed: bool,
    failed: bool,
    missing: bool,
    since: str | None,
    profile: str | None,
    resume: bool,
    dry_run: bool,
    from_stage: str | None,
    through_stage: str | None,
    stage: str | None,
    no_progress: bool,
    exclude_chapters: tuple[str, ...],
    media_jobs: int | None,
    publish: bool,
    cache_only: bool,
    memory_aware: bool,
    label: str | None,
    max_chapters: int | None,
    keep_going: bool,
    refresh_from: str | None,
) -> None:
    """Build raw, mastered WAV, MP3, and inspection artifacts."""
    options = _BuildCommandOptions(
        manifest=manifest,
        target=targets[0],
        mode=mode,
        chapter=chapter,
        changed=changed,
        failed=failed,
        missing=missing,
        since=since,
        profile=profile,
        resume=resume,
        dry_run=dry_run,
        from_stage=from_stage,
        through_stage=through_stage,
        stage=stage,
        no_progress=no_progress,
        exclude_chapters=exclude_chapters,
        media_jobs=media_jobs,
        publish=publish,
        cache_only=cache_only,
        memory_aware=memory_aware,
        label=label,
        max_chapters=max_chapters,
        keep_going=keep_going,
        refresh_from=refresh_from,
    )
    try:
        output = _run_builds(options, targets)
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit(
        output.data,
        output.message,
        status="partial_failure" if output.exit_code else "ok",
        exit_code=output.exit_code,
    )
    if output.exit_code:
        raise click.exceptions.Exit(output.exit_code)


@dataclass(frozen=True, slots=True)
class _BuildCommandOptions:
    manifest: Path
    target: str
    mode: str | None
    chapter: str | None
    changed: bool
    failed: bool
    missing: bool
    since: str | None
    profile: str | None
    resume: bool
    dry_run: bool
    from_stage: str | None
    through_stage: str | None
    stage: str | None
    no_progress: bool
    exclude_chapters: tuple[str, ...]
    media_jobs: int | None
    publish: bool
    cache_only: bool
    memory_aware: bool
    label: str | None
    max_chapters: int | None
    keep_going: bool
    refresh_from: str | None


@dataclass(frozen=True, slots=True)
class _ResolvedBuildRequest:
    target: str
    selection: str | None
    from_stage: str | None
    through_stage: str | None


@dataclass(frozen=True, slots=True)
class _BuildOutput:
    data: dict[str, object]
    message: str
    exit_code: int = 0


def _run_builds(
    options: _BuildCommandOptions, targets: tuple[str, ...]
) -> _BuildOutput:
    if options.label is not None and not options.publish:
        raise click.UsageError("--label requires --publish")
    publication_label(options.label)
    if len(set(targets)) != len(targets):
        raise click.UsageError("Build targets must be unique")
    if options.mode is not None and len(targets) > 1:
        raise click.UsageError("--mode cannot be combined with multiple targets")
    requests = tuple(
        _resolve_build_request(replace(options, target=target)) for target in targets
    )
    manifest = load_manifest(options.manifest)
    prepared = tuple(
        _prepare_cli_build(manifest, options, request) for request in requests
    )
    if options.cache_only and len(prepared) > 1:
        _check_cached_targets(prepared)
    built = [
        _run_cli_build(options, request, plan)
        for request, plan in zip(requests, prepared, strict=True)
    ]
    if len(built) == 1:
        return built[0]
    return _BuildOutput(
        {"builds": [item.data for item in built]},
        "\n".join(
            f"{request.target}: {item.message}"
            for request, item in zip(requests, built, strict=True)
        ),
        max(item.exit_code for item in built),
    )


def _check_cached_targets(prepared: tuple[PreparedBuild | None, ...]) -> None:
    for plan in prepared:
        if plan is not None:
            plan.preflight()


def _prepare_cli_build(
    manifest: AudiobookManifest,
    options: _BuildCommandOptions,
    request: _ResolvedBuildRequest,
) -> PreparedBuild | None:
    prepared = prepare_build(
        manifest,
        target_name=request.target,
        profile_override=options.profile,
        chapter_selector=options.chapter,
        from_stage=request.from_stage,
        through_stage=request.through_stage,
        exclude_chapters=options.exclude_chapters,
    )
    if options.publish and (
        prepared.from_stage is not BuildStage.SYNTHESIZE
        or prepared.through_stage is not BuildStage.INSPECT
    ):
        raise click.UsageError(
            "--publish requires a full build from synthesis through inspection"
        )
    prepared = replace(
        prepared,
        refresh=options.refresh_from is not None,
        keep_going=options.keep_going,
        cache_only=options.cache_only,
        target=replace(
            prepared.target,
            memory_aware=options.memory_aware or prepared.target.memory_aware,
        ),
    )
    if request.selection is not None:
        since = (
            _release_manifest_path(
                options.since, prepared.target.output_root / "release"
            )
            if options.since is not None
            else None
        )
        return prepared.select(request.selection, since, limit=options.max_chapters)
    return prepared


def _run_cli_build(
    options: _BuildCommandOptions,
    request: _ResolvedBuildRequest,
    prepared: PreparedBuild | None,
) -> _BuildOutput:
    if prepared is None:
        return _BuildOutput(
            {
                "schema_version": 1,
                "status": "up_to_date",
                "target": request.target,
                "selection": request.selection,
                "chapters": [],
            },
            f"No {request.selection} chapters to build",
        )
    if options.media_jobs is not None:
        prepared = replace(
            prepared,
            target=replace(prepared.target, media_concurrency=options.media_jobs),
        )
    with _build_progress(options, len(prepared.nodes)) as progress:
        result = asyncio.run(
            execute_prepared(
                prepared,
                dry_run=options.dry_run,
                resume=options.resume,
                progress=progress,
            )
        )
    data = _build_result_data(result)
    message = _build_result_message(result)
    if result.failed_nodes:
        return _BuildOutput(
            data, f"{message}\nFailed stages: {', '.join(result.failed_nodes)}", 1
        )
    if options.publish:
        publication = publish_completed_build(
            load_manifest(options.manifest), result, label=options.label
        )
        if publication.release_manifest is None:
            raise BuildError("Cannot publish build: " + " | ".join(publication.issues))
        data["release_manifest"] = str(publication.release_manifest)
        message += f"\nPublished {publication.release_manifest}"
    return _BuildOutput(data, message)


def _resolve_build_request(options: _BuildCommandOptions) -> _ResolvedBuildRequest:
    if options.mode is not None and options.target != "default":
        raise click.UsageError("--mode cannot be combined with a non-default --target")
    if options.stage is not None and (
        options.from_stage is not None or options.through_stage is not None
    ):
        raise click.UsageError("--stage cannot be combined with --from or --through")
    if sum((options.changed, options.failed, options.missing)) > 1:
        raise click.UsageError(
            "--changed, --failed, and --missing are mutually exclusive"
        )
    if options.max_chapters is not None and not options.missing:
        raise click.UsageError("--max-chapters requires --missing")
    if options.since is not None and not options.changed:
        raise click.UsageError("--since requires --changed")
    selection = next(
        (
            name
            for name, selected in (
                ("changed", options.changed),
                ("failed", options.failed),
                ("missing", options.missing),
            )
            if selected
        ),
        None,
    )
    if options.refresh_from is not None:
        _validate_refresh_options(options, selection)
    if options.publish:
        _validate_publish_options(options, selection)
    return _ResolvedBuildRequest(
        target=options.mode or options.target,
        selection=selection,
        from_stage=options.refresh_from or options.stage or options.from_stage,
        through_stage=options.stage or options.through_stage,
    )


def _validate_publish_options(
    options: _BuildCommandOptions, selection: str | None
) -> None:
    if options.dry_run or options.chapter or options.exclude_chapters or selection:
        raise click.UsageError(
            "--publish requires a full build without dry runs or chapter filters"
        )
    if options.profile is not None:
        raise click.UsageError("--publish uses the configured target profile")


def _validate_refresh_options(
    options: _BuildCommandOptions, selection: str | None
) -> None:
    if options.from_stage or options.stage or selection or options.publish:
        raise click.UsageError(
            "--refresh-from cannot be combined with --from, --stage, "
            "--changed, --failed, --missing, or --publish"
        )


@contextmanager
def _build_progress(
    options: _BuildCommandOptions,
    total: int,
) -> Generator[BuildProgressCallback | None]:
    enabled = (
        not options.no_progress
        and not options.dry_run
        and not _context().json_output
        and not _context().quiet
        and sys.stderr.isatty()
    )
    if not enabled:
        yield None
        return
    display = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=error_console,
    )
    display.start()
    task = display.add_task("Building audiobook", total=total)

    def update(event: BuildProgress) -> None:
        if event.event == "started":
            display.update(task, description=f"{event.stage}: {event.node_id}")
        else:
            display.update(task, completed=event.completed)

    try:
        yield update
    finally:
        display.stop()


def _build_result_data(result: BuildResult) -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": result.run_id,
        "status": result.status,
        "target": result.target,
        "plan_fingerprint": result.plan_fingerprint,
        "artifacts": [str(item.path) for item in result.artifacts],
        "reused_nodes": list(result.reused_nodes),
        "failed_nodes": list(result.failed_nodes),
        "hosted_usage": _usage_value(result.hosted_usage),
        "preflight": result.preflight.to_dict(),
        "resumed": result.resumed,
    }


def _build_result_message(result: BuildResult) -> str:
    summary = (
        f"Build {result.status}: {len(result.artifacts)} artifact(s), "
        f"{len(result.reused_nodes)} reused; synthesize "
        f"{result.preflight.pending_synthesis_chunks}/"
        f"{result.preflight.synthesis_chunks} chunk(s)"
    )
    if result.status != "planned":
        return summary
    lines = [summary]
    if result.preflight.time_estimate is not None:
        lines.append(result.preflight.time_estimate.summary())
    for work in result.preflight.chapter_work:
        stages = ", ".join(work.pending_stages) or "all selected stages reusable"
        lines.append(
            f"{work.chapter_id}: {work.chunks_to_generate} new, "
            f"{work.cached_chunks} cached, {work.approved_repairs} approved repair "
            f"chunk(s) · {stages}"
        )
    return "\n".join(lines)


@main.command("audition")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option("--profile", "--profiles", "profiles", multiple=True, required=True)
@click.option("--chapter", "--chapters")
@explicit_text_options
@click.option(
    "--play", is_flag=True, help="Open generated samples in the default audio player."
)
@click.option(
    "--matrix",
    multiple=True,
    metavar="KEY=VALUE[,VALUE...]",
    help="Render the deterministic Cartesian product of profile settings.",
)
def audition_command(  # noqa: PLR0917 - Click injects one parameter per CLI option.
    manifest: Path,
    target: str,
    profiles: tuple[str, ...],
    chapter: str | None,
    text: str | None,
    text_file: Path | None,
    matrix: tuple[str, ...],
    play: bool,
) -> None:
    """Render a short profile comparison for local listening."""
    try:
        sample = _optional_text(text, text_file)
        if sample is not None and chapter is not None:
            raise ValidationError(
                "Provide a chapter selector or explicit audition text, not both"
            )
        records = asyncio.run(
            audition_audiobook(
                load_manifest(manifest),
                profiles=profiles,
                target_name=target,
                text=sample,
                chapter_selector=chapter,
                matrix=matrix,
            )
        )
        if play:
            for record in records:
                play_audio(record.path)
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {
            "artifacts": [
                record.to_dict(root=manifest.resolve().parent) for record in records
            ]
        },
        "\n".join(str(record.path) for record in records),
    )


@main.command("preview")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option("--profile")
@click.option("--chapter", "--chapters")
@click.option("--lines", help="Render one chapter's source line range (START-END).")
@explicit_text_options
@click.option(
    "--play",
    is_flag=True,
    help="Open the generated preview in the default audio player.",
)
def preview_command(  # noqa: PLR0917 - Click injects one parameter per CLI option.
    manifest: Path,
    target: str,
    profile: str | None,
    chapter: str | None,
    text: str | None,
    text_file: Path | None,
    play: bool,
    lines: str | None,
) -> None:
    """Generate a bounded preview without mutating production artifacts."""

    try:
        sample = _optional_text(text, text_file)
        if sample is not None and chapter is not None:
            raise ValidationError(
                "Provide a chapter selector or explicit preview text, not both"
            )
        loaded = load_manifest(manifest)
        if lines is None:
            record = asyncio.run(
                preview_audiobook(
                    loaded,
                    target_name=target,
                    profile_override=profile,
                    text=sample,
                    chapter_selector=chapter,
                )
            )
        else:
            if chapter is None:
                raise click.UsageError("--lines requires --chapter")
            record = asyncio.run(
                preview_scene(
                    loaded,
                    target_name=target,
                    profile_override=profile,
                    chapter_selector=chapter,
                    lines=_preview_line_range(lines),
                )
            )
        if play:
            play_audio(record.path)
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {"artifact": record.to_dict(root=manifest.resolve().parent)},
        f"Wrote preview {record.path}",
    )


def _preview_line_range(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]{0,8})(?:-([1-9][0-9]{0,8}))?", value.strip())
    if match is not None:
        first = int(match[1])
        last = int(match[2] or first)
        if first <= last:
            return first, last
    raise click.BadParameter(
        "Enter a source line or ascending START-END range", param_hint="--lines"
    )


@main.command("inspect")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.argument("paths", nargs=-1, type=click.Path(path_type=Path))
@click.option("--target", default="default", show_default=True)
def inspect_command(manifest: Path, paths: tuple[Path, ...], target: str) -> None:
    """Inspect generated audio with FFprobe."""
    try:
        loaded = load_manifest(manifest)
        selected = paths or tuple(
            record.path
            for record in inventory_artifacts(loaded.target(target).output_root).records
            if record.media_type and record.media_type.startswith("audio/")
        )
        inspections = [inspect_audio(path).to_dict() for path in selected]
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit({"inspections": inspections}, f"Inspected {len(inspections)} file(s)")


@main.command("assemble")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option("--chapter", help="Assemble an excerpt from these chapter masters.")
@click.option(
    "--release",
    "release_id",
    help="Assemble from this saved release instead of working audio.",
)
def assemble_command(
    manifest: Path, target: str, chapter: str | None, release_id: str | None
) -> None:
    """Assemble the optional configured M4B release."""
    if chapter is not None and release_id is not None:
        raise click.UsageError("--chapter and --release are mutually exclusive")
    try:
        destination = (
            assemble_snapshot(manifest, target_name=target, release_id=release_id)
            if release_id is not None
            else assemble_release(
                load_manifest(manifest), target_name=target, chapter_selector=chapter
            )
        )
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit({"path": str(destination)}, f"Assembled {destination}")


@main.group("release")
def release_group() -> None:
    """Validate and publish immutable release evidence."""


@release_group.command("check")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option(
    "--write-manifest",
    is_flag=True,
    help=(
        "Publish a new immutable release directory and release manifest after "
        "validation."
    ),
)
@click.option("--label", help="Label the published snapshot.")
def release_check_command(
    manifest: Path, target: str, write_manifest: bool, label: str | None
) -> None:
    """Validate release readiness; optionally publish immutable evidence."""
    try:
        result = check_release(
            load_manifest(manifest),
            target_name=target,
            write_manifest=write_manifest,
            label=label,
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        result.to_dict(),
        "Release complete" if result.complete else "\n".join(result.issues),
        status="ok" if result.complete else "partial_failure",
        exit_code=0 if result.complete else 1,
    )
    if not result.complete:
        raise click.exceptions.Exit(1)


@release_group.command("list")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
def release_list_command(manifest: Path, target: str) -> None:
    """List saved audiobook releases, newest first."""
    try:
        releases = list_releases(manifest, target)
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit(
        {
            **runtime_metadata("audiobook-release-list"),
            "target": target,
            "releases": [
                {
                    "release_id": item.release_id,
                    "published_at": item.published_at.isoformat(),
                    "target": item.target,
                    "formats": list(item.formats),
                    "statistics": item.statistics.to_dict(),
                    **({"label": item.label} if item.label is not None else {}),
                    "manifest": item.manifest_path.relative_to(
                        manifest.resolve().parent
                    ).as_posix(),
                }
                for item in releases
            ],
        },
        "\n".join(map(_release_listing_line, releases))
        or f"No saved releases for {target}",
    )


def _release_listing_line(item: ReleaseListing) -> str:
    stats = item.statistics
    parts = [
        item.release_id,
        item.published_at.isoformat(),
        item.target,
        ", ".join(item.formats),
        f"{stats.chapter_count} chapter(s)",
    ]
    if stats.duration_seconds is not None:
        minutes, seconds = divmod(round(stats.duration_seconds), 60)
        hours, minutes = divmod(minutes, 60)
        parts.append(f"{hours}:{minutes:02}:{seconds:02}")
    for format_name, size in (("WAV", stats.wav_bytes), ("MP3", stats.mp3_bytes)):
        if size is not None:
            parts.append(f"{format_name} {size / (1024**2):.2f} MiB")
    if item.label is not None:
        parts.append(item.label)
    return "  ".join(parts)


@release_group.command("export")
@click.argument("release_id")
@click.option("--manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default")
@click.option(
    "--to",
    "destination",
    type=click.Path(path_type=Path),
    required=True,
    help="Create this new directory or ZIP with the exported audio and checksums.",
)
@click.option(
    "--format",
    "audio_format",
    type=click.Choice(["mp3", "wav", "flac"]),
    default="mp3",
    help="Copy MP3 or WAV, or encode lossless FLAC from the archived WAV.",
)
@click.option(
    "--zip", "archive", is_flag=True, help="Write one ZIP with audio and checksums."
)
@click.option(
    "--playlist", is_flag=True, help="Include an M3U8 playlist in chapter order."
)
@click.option("--chapter", help="Export chapters by number, range, ID, or title.")
@click.option("--include-cover", is_flag=True, help="Include the archived cover.")
@click.option(
    "--filename-style",
    type=click.Choice(["id", "title"]),
    default="id",
    help="Use chapter IDs or names such as '03 - The Night Train.mp3'.",
)
def release_export_command(
    *,
    release_id: str,
    manifest: Path,
    target: str,
    destination: Path,
    audio_format: str,
    archive: bool,
    playlist: bool,
    chapter: str | None,
    include_cover: bool,
    filename_style: str,
) -> None:
    """Export verified chapter files from an immutable release."""
    if archive and destination.suffix.casefold() != ".zip":
        raise click.UsageError("--zip requires a .zip destination")
    try:
        result = export_release(
            manifest,
            release_id,
            target_name=target,
            destination=destination,
            audio_format=audio_format,
            archive=archive,
            playlist=playlist,
            chapter_selector=chapter,
            include_cover=include_cover,
            filename_style=filename_style,
        )
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit(
        {
            "release_id": release_id,
            "target": target,
            "format": audio_format,
            "archive" if archive else "directory": str(result.path),
            "files": list(result.files),
            **(
                {"cover": result.cover if archive else str(result.path / result.cover)}
                if result.cover is not None
                else {}
            ),
            "checksums": "SHA256SUMS" if archive else str(result.path / "SHA256SUMS"),
            **(
                {
                    "playlist": "playlist.m3u8"
                    if archive
                    else str(result.path / "playlist.m3u8")
                }
                if playlist
                else {}
            ),
        },
        f"Exported {len(result.files)} chapter(s) to {result.path}",
    )


@release_group.command("transcripts")
@click.argument("release_id")
@click.option(
    "--manifest",
    type=click.Path(path_type=Path),
    default="yakbox.toml",
    help="Read release locations from this audiobook manifest.",
)
@click.option("--target", default="default", help="Select the published edition.")
@click.option("--chapter", help="Export only these chapters.")
@click.option(
    "--to",
    "destination",
    type=click.Path(path_type=Path),
    required=True,
    help="Create this directory with the transcript files.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["vtt", "srt", "both"]),
    default="both",
    show_default=True,
    help="Choose the caption file format.",
)
@click.option(
    "--model", help="Use a local MLX Whisper model or cached model identifier."
)
@click.option("--revision", help="Select the cached model revision.")
def release_transcripts_command(
    *,
    release_id: str,
    manifest: Path,
    target: str,
    chapter: str | None,
    destination: Path,
    output_format: str,
    model: str | None,
    revision: str | None,
) -> None:
    """Write timed captions from a published release's final chapter audio."""
    options = TranscriptOptions(
        target=target, chapter=chapter, format=output_format, revision=revision
    )
    if model is not None:
        options = replace(options, model=model)
    try:
        result = asyncio.run(
            export_transcripts(manifest, release_id, destination, options)
        )
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit(
        {
            "release_id": release_id,
            "directory": str(result.directory),
            "files": list(result.files),
            "recognizer_fingerprint": result.recognizer_fingerprint,
        },
        f"Exported {len(result.files)} transcript file(s) to {result.directory}",
    )


@release_group.command("diff")
@click.argument("left")
@click.argument("right")
@click.option(
    "--manifest",
    type=click.Path(path_type=Path),
    default="yakbox.toml",
    show_default=True,
)
@click.option("--target", default="default", show_default=True)
def release_diff_command(
    left: str,
    right: str,
    manifest: Path,
    target: str,
) -> None:
    """Compare two release IDs or release.json paths."""
    try:
        loaded = load_manifest(manifest)
        release_root = loaded.target(target).output_root / "release"
        left_path = _release_manifest_path(left, release_root)
        right_path = _release_manifest_path(right, release_root)
        result = diff_releases(left_path, right_path)
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        result.to_dict(),
        (
            "Releases are identical"
            if result.identical
            else f"{len(result.added_artifacts)} added, "
            f"{len(result.removed_artifacts)} removed, "
            f"{len(result.changed_artifacts)} changed artifact(s), "
            f"{len(result.metadata_changes)} metadata change(s)"
        ),
    )


@main.command("status")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option(
    "--watch",
    is_flag=True,
    help="Refresh build progress every two seconds until Ctrl+C.",
)
@click.option(
    "--latest", is_flag=True, help="Return only the newest target run summary."
)
@click.option(
    "--limit", type=click.IntRange(min=1), help="Return at most this many target runs."
)
@click.option(
    "--interval",
    type=click.FloatRange(min=0, min_open=True),
    help="Refresh watch mode at this interval in seconds (default: 2).",
)
@click.option(
    "--exit-when-done",
    is_flag=True,
    help="Stop watching when the latest run finishes; exit 1 if it did not complete.",
)
@click.option(
    "--timings", is_flag=True, help="Show stage and chapter time for saved runs."
)
def status_command(  # noqa: PLR0917 - Click injects one parameter per CLI option.
    manifest: Path,
    target: str,
    watch: bool,
    latest: bool,
    limit: int | None,
    interval: float | None,
    exit_when_done: bool,
    timings: bool,
) -> None:
    """Show run and managed-artifact status."""
    if watch and (_context().json_output or _context().quiet):
        raise click.UsageError("--watch cannot be combined with --json or --quiet")
    if latest and limit is not None:
        raise click.UsageError("--latest and --limit are mutually exclusive")
    if watch and (latest or limit is not None or timings):
        raise click.UsageError(
            "--latest, --limit, and --timings cannot be combined with --watch"
        )
    if not watch and (interval is not None or exit_when_done):
        raise click.UsageError("--interval and --exit-when-done require --watch")
    if interval is not None and not math.isfinite(interval):
        raise click.BadParameter("must be finite", param_hint="--interval")
    try:
        loaded = load_manifest(manifest)
        loaded.target(target)
        if watch:
            succeeded = watch_status(
                loaded.root,
                target,
                console,
                interval=interval if interval is not None else 2,
                exit_when_done=exit_when_done,
            )
            if not succeeded:
                raise click.exceptions.Exit(1)
            return
        runs = read_run_history(
            loaded.root,
            target,
            limit=1 if latest or (timings and limit is None) else limit,
        )
        extra, detail = _saved_status_details(
            loaded, target=target, runs=runs, latest=latest, timings=timings
        )
        inventory = inventory_artifacts(loaded.target(target).output_root)
    except (YakboxError, OSError, json.JSONDecodeError) as error:
        _fail(error)
    _emit(
        {
            "runs": runs,
            **extra,
            "managed_artifacts": len(inventory.records),
            "managed_bytes": inventory.managed_bytes,
            "unknown_files": [str(path) for path in inventory.unknown_files],
        },
        f"{len(runs)} run(s), {len(inventory.records)} managed artifact(s), "
        f"{inventory.managed_bytes} bytes" + (f"\n{detail}" if detail else ""),
        soft_wrap=bool(detail),
    )


def _saved_status_details(
    manifest: AudiobookManifest,
    *,
    target: str,
    runs: tuple[dict[str, object], ...],
    latest: bool,
    timings: bool,
) -> tuple[dict[str, object], str]:
    extra: dict[str, object] = {}
    lines = []
    if timings:
        reports, message = status_timings(manifest.root, runs)
        extra["timings"] = reports
        lines.append(message)
    if latest and runs and runs[0].get("status") == "failed":
        failures, message = status_failures(
            manifest.root, manifest.path, target, runs[0]
        )
        extra["failures"] = failures
        lines.append(message)
    return extra, "\n".join(lines)


@main.command("explain")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option("--chapter", "--chapters")
@click.option("--artifact")
def explain_command(
    manifest: Path, target: str, chapter: str | None, artifact: str | None
) -> None:
    """Explain planned fingerprints and artifact reuse."""
    try:
        loaded = load_manifest(manifest)
        document = normalize_manifest(loaded, target_name=target)
        plan = plan_audiobook(
            loaded, document, target_name=target, chapter_selector=chapter
        )
        preflight = preflight_audiobook_build(
            loaded,
            target_name=target,
            chapter_selector=chapter,
        )
        reasons = dict(preflight.change_summary.reasons)
        nodes = [
            node
            for node in plan.nodes
            if artifact is None or artifact in {node.id, str(node.output)}
        ]
        if artifact is not None and not nodes:
            raise ValidationError(f"No planned artifact matches: {artifact}")
        states = {
            node.id: (
                "reusable",
                reasons.get(node.id, "verified artifact matches"),
            )
            if node.id in preflight.reusable_node_ids
            else (
                "scheduled",
                reasons.get(node.id, "required artifact is missing or invalid"),
            )
            for node in nodes
        }
    except (YakboxError, ValueError) as error:
        _fail(error)
    _emit(
        {
            "plan_fingerprint": plan.fingerprint,
            "nodes": [
                {
                    "id": node.id,
                    "stage": node.stage.value,
                    "fingerprint": node.fingerprint,
                    "dependencies": list(node.dependencies),
                    "output": str(node.output),
                    "exists": node.output.exists(),
                    "state": states[node.id][0],
                    "reason": states[node.id][1],
                }
                for node in nodes
            ],
        },
        "\n".join(
            f"{node.id}: {node.fingerprint[:12]} "
            f"({states[node.id][0]}: {states[node.id][1]})"
            for node in nodes
        ),
    )


@main.command("doctor")
@click.argument("manifest", required=False, type=click.Path(path_type=Path))
@click.option("--target")
@click.option("--backend")
@click.option("--deep", is_flag=True)
@click.option("--strict", is_flag=True, help="Return failure for diagnostic warnings.")
@click.option(
    "--whisper",
    "check_whisper",
    is_flag=True,
    help="Check the local MLX Whisper package and pinned model.",
)
def doctor_command(  # noqa: PLR0917 - Click injects CLI parameters.
    manifest: Path | None,
    target: str | None,
    backend: str | None,
    deep: bool,
    check_whisper: bool,
    strict: bool,
) -> None:
    """Run read-only installation and workspace diagnostics."""
    try:
        report = asyncio.run(
            run_doctor(
                manifest,
                target=target,
                backend=backend,
                deep=deep,
                whisper=check_whisper,
            )
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    accepted = report.healthy and not (
        strict
        and any(item.status is DiagnosticStatus.WARN for item in report.diagnostics)
    )
    if _context().json_output:
        _emit(
            report.to_dict(),
            "",
            status="ok" if accepted else "partial_failure",
            exit_code=0 if accepted else 1,
        )
    elif not _context().quiet:
        table = Table("Check", "Status", "Summary", "Action")
        for item in report.diagnostics:
            table.add_row(item.id, item.status.value, item.summary, item.action or "")
        console.print(table)
    if not accepted:
        raise click.exceptions.Exit(1)


@main.group("artifacts")
def artifacts_group() -> None:
    """Inspect and safely clean generated artifacts."""


@artifacts_group.command("list")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default")
@click.option("--kind", type=click.Choice([item.value for item in ArtifactKind]))
@click.option(
    "--voice", help="Filter artifacts by logical voice, including mixed audio."
)
@click.option(
    "--limit", type=click.IntRange(min=1), help="Return at most this many artifacts."
)
def artifacts_list_command(
    manifest: Path, target: str, kind: str | None, voice: str | None, limit: int | None
) -> None:
    loaded = _manifest(manifest)
    report = inventory_artifacts(loaded.target(target).output_root)
    records = [
        record
        for record in report.records
        if kind is None or record.kind is ArtifactKind(kind)
    ]
    if voice is not None:
        records = [
            record
            for record in records
            if record.logical_voice == voice or voice in record.logical_voices
        ]
    if limit is not None:
        records = records[:limit]
    _emit(
        {"artifacts": [record.to_dict(root=loaded.root) for record in records]},
        "\n".join(f"{record.kind.value:10} {record.path}" for record in records)
        or "No managed artifacts",
    )


@artifacts_group.command("usage")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default")
def artifacts_usage_command(manifest: Path, target: str) -> None:
    loaded = _manifest(manifest)
    report = inventory_artifacts(loaded.target(target).output_root)
    _emit(
        {
            "managed_bytes": report.managed_bytes,
            "total_bytes": report.total_bytes,
            "unknown_files": [str(path) for path in report.unknown_files],
        },
        f"Managed {report.managed_bytes} of {report.total_bytes} bytes",
    )


@artifacts_group.group("cache")
def artifacts_cache_group() -> None:
    """Inspect and prune reusable synthesis chunks."""


@artifacts_cache_group.command("list")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
def artifacts_cache_list_command(manifest: Path) -> None:
    loaded = _manifest(manifest)
    inventory = inventory_synthesis_cache(loaded.root)
    _emit(
        inventory.to_dict(root=loaded.root),
        f"{len(inventory.entries)} cached chunk(s), "
        f"{inventory.total_bytes} bytes, {inventory.invalid_entries} invalid",
    )


@artifacts_cache_group.command("inspect")
@click.argument("fingerprint")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
def artifacts_cache_inspect_command(fingerprint: str, manifest: Path) -> None:
    """Show privacy-safe request metadata for one cache entry."""
    loaded = _manifest(manifest)
    entry = next(
        (
            item
            for item in inventory_synthesis_cache(loaded.root).entries
            if item.fingerprint == fingerprint
        ),
        None,
    )
    if entry is None:
        _fail(ValidationError(f"Unknown synthesis cache fingerprint: {fingerprint}"))
    value = entry.to_dict(root=loaded.root)
    _emit(value, f"{fingerprint}: {'valid' if entry.valid else 'invalid'}")


@artifacts_cache_group.command("why-miss")
@click.argument("chunk_id")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
def artifacts_cache_why_miss_command(
    chunk_id: str,
    manifest: Path,
    target: str,
) -> None:
    """Explain the exact settings that caused a chunk cache miss."""
    try:
        value = explain_synthesis_chunk(
            load_manifest(manifest),
            chunk_id=chunk_id,
            target_name=target,
        )
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    reasons = value.get("reasons")
    detail = (
        ", ".join(str(item) for item in reasons) if isinstance(reasons, list) else ""
    )
    _emit(value, f"{chunk_id}: {value['status']}" + (f" ({detail})" if detail else ""))


@artifacts_cache_group.command("clean")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--max-age-days", type=click.IntRange(min=0))
@click.option("--max-bytes", type=click.IntRange(min=0))
@click.option("--apply", "apply_changes", is_flag=True)
def artifacts_cache_clean_command(
    manifest: Path,
    max_age_days: int | None,
    max_bytes: int | None,
    apply_changes: bool,
) -> None:
    """Plan cache cleanup; delete only when --apply is explicit."""
    loaded = _manifest(manifest)
    try:
        plan = plan_cache_cleanup(
            loaded.root,
            max_age_days=max_age_days,
            max_bytes=max_bytes,
        )
        removed = apply_cache_cleanup(plan) if apply_changes else 0
    except (YakboxError, OSError) as error:
        _fail(error)
    value = plan.to_dict(workspace=loaded.root)
    value["applied"] = apply_changes
    value["removed"] = removed
    _emit(
        value,
        (
            f"Removed {removed} cached chunk(s), reclaimed up to "
            f"{plan.bytes_reclaimed} bytes"
            if apply_changes
            else f"Would remove {len(plan.candidates)} cached chunk(s), "
            f"reclaiming {plan.bytes_reclaimed} bytes; pass --apply"
        ),
    )


@artifacts_group.command("verify")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default")
@click.option(
    "--repair-metadata",
    is_flag=True,
    help="Explicitly accept valid current bytes and refresh digest metadata.",
)
def artifacts_verify_command(
    manifest: Path,
    target: str,
    repair_metadata: bool,
) -> None:
    loaded = _manifest(manifest)
    artifact_root = loaded.target(target).output_root
    report = inventory_artifacts(artifact_root)
    failures: list[dict[str, str | None]] = []
    repaired: list[str] = []
    for record in report.records:
        valid, error = verify_artifact(record)
        if valid:
            continue
        if repair_metadata and error in {
            "size differs from manifest",
            "digest differs from manifest",
        }:
            try:
                repair_artifact_metadata(record, root=artifact_root)
            except YakboxError as repair_error:
                failures.append({"path": str(record.path), "error": str(repair_error)})
            else:
                repaired.append(str(record.path))
            continue
        failures.append({"path": str(record.path), "error": error})
    _emit(
        {
            "verified": len(report.records) - len(failures),
            "repaired": repaired,
            "failures": failures,
        },
        "All managed artifacts verified"
        if not failures
        else "\n".join(f"{item['path']}: {item['error']}" for item in failures),
        status="partial_failure" if failures else "ok",
        exit_code=1 if failures else 0,
    )
    if failures:
        raise click.exceptions.Exit(1)


@artifacts_group.command("clean")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default")
@click.option("--kind", type=click.Choice([item.value for item in ArtifactKind]))
@click.option("--older-than", type=click.IntRange(min=0))
@click.option("--keep-runs", type=click.IntRange(min=0))
@click.option("--apply", "apply_plan", is_flag=True)
def artifacts_clean_command(  # noqa: PLR0917 - Click injects CLI parameters.
    manifest: Path,
    target: str,
    kind: str | None,
    older_than: int | None,
    keep_runs: int | None,
    apply_plan: bool,
) -> None:
    loaded = _manifest(manifest)
    try:
        current_plan = plan_audiobook(
            loaded,
            normalize_manifest(loaded, target_name=target),
            target_name=target,
        )
        plan = plan_cleanup(
            loaded.root,
            loaded.target(target).output_root,
            kind=ArtifactKind(kind) if kind else None,
            older_than_days=older_than,
            target=target,
            keep_successful_runs=(
                keep_runs
                if keep_runs is not None
                else loaded.retention.keep_successful_runs
            ),
            audition_days=loaded.retention.audition_days,
            preview_days=loaded.retention.preview_days,
            raw_until_release=loaded.retention.raw_until_release,
            current_paths=tuple(
                node.output
                for node in current_plan.nodes
                if node.stage.value in {"master", "encode_mp3", "inspect"}
            ),
        )
        trash = apply_cleanup(plan) if apply_plan else None
    except YakboxError as error:
        _fail(error)
    _emit(
        {
            **plan.to_dict(),
            "applied": apply_plan,
            "trash": str(trash) if trash else None,
        },
        "\n".join(
            [
                f"Quarantined in {trash}" if trash else "Cleanup preview",
                *(f"{kind}: {size} bytes" for kind, size in plan.bytes_by_kind.items()),
                f"{plan.bytes_reclaimable} payload bytes eligible for quarantine. "
                "Quarantine frees 0 bytes. Purge to reclaim space.",
            ]
        ),
    )


@artifacts_group.group("trash")
def artifacts_trash_group() -> None:
    """Restore or permanently purge quarantine entries."""


@artifacts_trash_group.command("list")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
def artifacts_trash_list_command(manifest: Path) -> None:
    loaded = _manifest(manifest)
    trash = loaded.root / ".yakbox" / "trash"
    entries = (
        sorted(path.name for path in trash.iterdir() if path.is_dir())
        if trash.exists()
        else []
    )
    _emit({"entries": entries}, "\n".join(entries) or "Trash is empty")


@artifacts_trash_group.command("restore")
@click.argument("cleanup_id")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option(
    "--path",
    "relative_path",
    type=click.Path(path_type=Path),
    help="Restore only this path relative to the artifact root.",
)
def artifacts_trash_restore_command(
    cleanup_id: str,
    manifest: Path,
    relative_path: Path | None,
) -> None:
    loaded = _manifest(manifest)
    try:
        count = restore_trash(
            loaded.root,
            cleanup_id,
            relative_path=relative_path,
        )
    except YakboxError as error:
        _fail(error)
    _emit(
        {
            "cleanup_id": cleanup_id,
            "path": str(relative_path) if relative_path else None,
            "restored": count,
        },
        f"Restored {count} artifact(s)",
    )


@artifacts_trash_group.command("purge")
@click.argument("cleanup_id", required=False)
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option(
    "--all",
    "purge_all",
    is_flag=True,
    help="Permanently remove every quarantined cleanup entry.",
)
@click.option(
    "--yes",
    is_flag=True,
    required=True,
    help="Confirm that permanent deletion is intentional.",
)
def artifacts_trash_purge_command(
    cleanup_id: str | None, manifest: Path, purge_all: bool, yes: bool
) -> None:
    del yes
    if (cleanup_id is None) == (not purge_all):
        raise click.UsageError("Provide CLEANUP_ID or --all, but not both")
    loaded = _manifest(manifest)
    try:
        count = purge_trash(loaded.root, cleanup_id)
    except YakboxError as error:
        _fail(error)
    _emit({"purged": count}, f"Permanently removed {count} quarantine entrie(s)")


@main.command("tts")
@click.argument("text", required=False)
@text_file_option
@click.option("--backend")
@click.option("--voice", default="narrator", show_default=True)
@click.option("--profile")
@click.option(
    "--manifest",
    type=click.Path(path_type=Path),
    help="Use voice settings and pronunciations from this audiobook.",
)
@click.option(
    "--reference-audio",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Use this authorized recording for standalone local Chatterbox synthesis.",
)
@audio_output_options("speech.wav")
@click.option(
    "--variant",
    type=click.Choice(VARIANTS),
    default="original",
    help="Select a Chatterbox model variant.",
)
@click.option(
    "--model-directory",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Load a recorded local Chatterbox snapshot.",
)
@click.option("--model-fingerprint", help="Require this recorded model fingerprint.")
@click.option(
    "--seed",
    type=click.IntRange(min=0, max=2**32 - 1),
    help="Set the local Chatterbox sampling seed.",
)
@click.option(
    "--speed",
    type=click.FloatRange(0.5, 2.0),
    default=1.0,
    show_default=True,
    help="Change the playback tempo while preserving pitch.",
)
def tts_command(  # noqa: PLR0917 - Click injects CLI parameters.
    text: str | None,
    text_file: Path | None,
    backend: str | None,
    voice: str,
    profile: str | None,
    out: Path,
    output_format: str,
    overwrite: bool,
    variant: str,
    model_directory: Path | None,
    model_fingerprint: str | None,
    manifest: Path | None,
    reference_audio: Path | None,
    seed: int | None,
    speed: float,
) -> None:
    """Synthesize a single text using the shared speech service."""
    content = _read_text(text, text_file)
    format_value = AudioFormat(output_format)
    if format_value is AudioFormat.MP3 and (
        click.get_current_context().get_parameter_source("out")
        is click.core.ParameterSource.DEFAULT
    ):
        out = out.with_suffix(".mp3")
    try:
        options = ChatterboxSynthesisOptions(
            variant=variant,
            seed=seed,
            model_directory=model_directory,
            model_fingerprint=model_fingerprint,
        )
        use_options = (
            variant != "original"
            or model_directory is not None
            or model_fingerprint is not None
        )
        if manifest is not None:
            _validate_profile_tts_options(backend, use_options, reference_audio)
            artifact, usage = asyncio.run(
                synthesize_profile_text(
                    content,
                    load_manifest(manifest),
                    profile,
                    destination=out,
                    output_format=format_value,
                    overwrite=overwrite,
                    seed=seed,
                    speed=speed,
                )
            )
        else:
            selected = backend or (
                "chatterbox-local"
                if reference_audio is not None or seed is not None
                else _load_config().default_backend
            )
            if selected.casefold() == "fake" and (
                use_options or reference_audio is not None or seed is not None
            ):
                raise ValidationError(
                    "Model options, a seed, and reference audio require Chatterbox"
                )
            artifact, usage = asyncio.run(
                _direct_tts(
                    content,
                    backend=selected,
                    voice=voice,
                    profile=profile,
                    out=out,
                    output_format=format_value,
                    overwrite=overwrite,
                    chatterbox=options if use_options or seed is not None else None,
                    reference_audio=reference_audio,
                    speed=speed,
                )
            )
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {**_artifact_value(artifact), "hosted_usage": _usage_value(usage)},
        f"Wrote {artifact.path}",
    )


def _validate_profile_tts_options(
    backend: str | None, use_options: bool, reference: Path | None
) -> None:
    voice_source = click.get_current_context().get_parameter_source("voice")
    if (
        backend is not None
        or reference is not None
        or use_options
        or voice_source is click.core.ParameterSource.COMMANDLINE
    ):
        raise click.UsageError(
            "--manifest supplies the backend, voice, and model settings"
        )


@main.command("vc")
@click.argument("input_audio", type=click.Path(exists=True, path_type=Path))
@click.option("--backend", default="local", show_default=True)
@click.option("--voice", default="narrator", show_default=True)
@click.option("--profile")
@click.option("--reference-audio", type=click.Path(exists=True, path_type=Path))
@audio_output_options("converted.wav", include_format=False)
def vc_command(  # noqa: PLR0917 - Click injects one parameter per CLI option.
    input_audio: Path,
    backend: str,
    voice: str,
    profile: str | None,
    reference_audio: Path | None,
    out: Path,
    overwrite: bool,
) -> None:
    """Transform an audio file using a shared transformation service."""
    try:
        artifact = asyncio.run(
            _direct_vc(
                input_audio,
                backend=backend,
                voice=voice,
                profile=profile,
                reference_audio=reference_audio,
                out=out,
                overwrite=overwrite,
            )
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(_artifact_value(artifact), f"Wrote {artifact.path}")


@main.command("batch")
@click.argument("script_file", type=click.Path(exists=True, path_type=Path))
@click.option("--backend")
@click.option("--voice", default="narrator")
@click.option("--out-dir", type=click.Path(path_type=Path), default="batch_output")
@click.option(
    "--resume", is_flag=True, help="Reuse verified outputs from prior batch attempts."
)
@click.option(
    "--manifest",
    type=click.Path(path_type=Path),
    help="Resolve the script's per-row profiles from this audiobook.",
)
@click.option("--only", help="Render only these comma-separated row IDs or filenames.")
@click.option(
    "--format",
    "audio_format",
    type=click.Choice(["wav", "mp3"]),
    default="wav",
    show_default=True,
    help="Select the output format for each row.",
)
def local_batch_command(
    *,
    script_file: Path,
    backend: str | None,
    voice: str,
    out_dir: Path,
    resume: bool,
    manifest: Path | None,
    only: str | None,
    audio_format: str,
) -> None:
    """Run a sequential local batch using the shared input format."""
    if manifest is not None and (
        backend is not None
        or click.get_current_context().get_parameter_source("voice")
        is click.core.ParameterSource.COMMANDLINE
    ):
        raise click.UsageError("--manifest supplies batch backends and voices")
    selected = backend or (
        "fake" if manifest is not None else _load_config().default_backend
    )
    if selected.casefold() not in {"fake", "local", "chatterbox", "chatterbox-local"}:
        raise click.UsageError(
            "The local-only batch command does not support configured backend "
            f"{selected!r}; "
            "choose fake or chatterbox-local"
        )
    try:
        rows = read_batch_rows(script_file)
        artifacts, reused = asyncio.run(
            synthesize_batch(
                rows,
                backend=selected,
                voice=voice,
                output=out_dir,
                resume=resume,
                manifest=load_manifest(manifest) if manifest is not None else None,
                output_format=AudioFormat(audio_format),
                only=only,
            )
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {"artifacts": [_artifact_value(item) for item in artifacts], "reused": reused},
        f"Wrote {len(artifacts) - reused} file(s), reused {reused}",
    )


@main.command("join")
@click.argument(
    "clips",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--out",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Write the joined PCM WAV to this path.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Replace an existing output after a successful join.",
)
def join_command(clips: tuple[Path, ...], out: Path, overwrite: bool) -> None:
    """Join standalone PCM WAV clips in the given order."""
    try:
        joined = join_clips(clips, out, overwrite=overwrite)
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {"path": str(joined), "clips": len(clips), "sha256": sha256_file(joined)},
        f"Joined {len(clips)} clips into {joined}",
    )


@main.command("clip")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--start", required=True, help="Start in seconds, MM:SS, or HH:MM:SS.")
@click.option("--end", required=True, help="End in seconds, MM:SS, or HH:MM:SS.")
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--overwrite", is_flag=True, help="Replace an existing output.")
@click.option(
    "--fade-ms",
    type=click.IntRange(0, MAX_CLIP_FADE_MS),
    default=0,
    help="Fade both clip edges for this many milliseconds.",
)
def clip_command(
    *, source: Path, start: str, end: str, out: Path, overwrite: bool, fade_ms: int
) -> None:
    """Extract a timestamp range from a PCM WAV recording."""
    try:
        result = clip_wav(
            source,
            out,
            start=timestamp_seconds(start, parameter="--start"),
            end=timestamp_seconds(end, parameter="--end"),
            overwrite=overwrite,
            fade_ms=fade_ms,
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {"path": str(result), "sha256": sha256_file(result)},
        f"Wrote {result}",
    )


@main.command("verify")
@click.argument(
    "audio", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path)
)
def verify_command(audio: tuple[Path, ...]) -> None:
    """Inspect local audio files."""
    try:
        reports = [inspect_audio(path).to_dict() for path in audio]
    except YakboxError as error:
        _fail(error)
    _emit({"inspections": reports}, f"Verified {len(reports)} file(s)")


@main.command("models")
@click.option(
    "--record",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Record a trusted local Chatterbox snapshot.",
)
@click.option(
    "--verify",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Verify a previously recorded local snapshot.",
)
@click.option(
    "--variant",
    type=click.Choice(VARIANTS),
    default="original",
    help="Select the model snapshot variant.",
)
@click.option("--repository", help="Record the source Hugging Face owner/name.")
@click.option("--revision", help="Record the full immutable source commit.")
@click.option(
    "--license",
    "license_id",
    type=click.Choice(("MIT", "Apache-2.0")),
    help="Record the reviewed model license; required for MLX conversions.",
)
@click.option(
    "--profile-snippet",
    metavar="NAME",
    help="With --verify, print a TOML profile with this name.",
)
def models_command(
    *,
    record: Path | None,
    verify: Path | None,
    variant: str,
    repository: str | None,
    revision: str | None,
    license_id: str | None,
    profile_snippet: str | None,
) -> None:
    """Report local model-package availability without loading models."""
    if profile_snippet is not None and (verify is None or not profile_snippet.strip()):
        raise click.UsageError("--profile-snippet needs a name and --verify")
    if record is not None and verify is not None:
        raise click.UsageError("Choose --record or --verify")
    if record is not None or verify is not None:
        try:
            if record is not None:
                if repository is None or revision is None:
                    raise click.UsageError(
                        "--record requires --repository and --revision"
                    )
                value = record_snapshot(
                    record,
                    variant=variant,
                    repository=repository,
                    revision=revision,
                    license_id=license_id,
                )
            elif verify is not None:
                value = verify_snapshot(verify, variant=variant)
        except (YakboxError, OSError) as error:
            _fail(error)
        message = f"Verified {variant} snapshot: {value['fingerprint']}"
        if profile_snippet is not None and verify is not None:
            message = _model_profile_snippet(profile_snippet, verify.resolve(), value)
            value = {**value, "profile_snippet": message}
        _emit(value, message, soft_wrap=profile_snippet is not None)
        return
    if repository is not None or revision is not None or license_id is not None:
        raise click.UsageError(
            "--repository, --revision, and --license require --record"
        )
    available = importlib.util.find_spec("chatterbox") is not None
    _emit(
        {"chatterbox_installed": available},
        "Chatterbox installed" if available else "Chatterbox not installed",
    )


@main.group("backends")
def backends_group() -> None:
    """Inspect available speech backends."""


@backends_group.command("list")
def backends_list_command() -> None:
    _emit(
        {
            "backends": [
                {"name": "fake", "available": True},
                {
                    "name": "chatterbox-local",
                    "available": _module("chatterbox") or _module("mlx_audio"),
                },
            ]
        },
        "fake\nchatterbox-local",
    )


@backends_group.command("capabilities")
@click.argument("name")
def backends_capabilities_command(name: str) -> None:

    async def load() -> BackendCapabilities:
        async with open_speech_backend(name) as service:
            return service.capabilities

    try:
        capabilities = asyncio.run(load())
    except YakboxError as error:
        _fail(error)
    _emit(asdict(capabilities), str(capabilities))


@main.group("shards")
def shards_group() -> None:
    """Export and verify deterministic build shards."""


@shards_group.command("export")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.option("--target", default="default", show_default=True)
@click.option("--count", type=click.IntRange(min=1), required=True)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=".yakbox/shards",
    show_default=True,
)
def shards_export_command(
    manifest: Path, target: str, count: int, out_dir: Path
) -> None:
    try:
        loaded = load_manifest(manifest)
        document = normalize_manifest(loaded, target_name=target)
        plan = plan_audiobook(loaded, document, target_name=target)
        directory = (
            out_dir if out_dir.is_absolute() else loaded.root / out_dir
        ).resolve()
        paths = export_shard_manifests(plan, directory, count=count, root=loaded.root)
    except (YakboxError, ValueError, OSError) as error:
        _fail(error)
    _emit(
        {"shards": [str(path) for path in paths]},
        f"Exported {len(paths)} shard manifest(s) to {directory}",
    )


@shards_group.command("verify")
@click.argument("manifest", type=click.Path(path_type=Path), default="yakbox.toml")
@click.argument(
    "shard_files", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path)
)
def shards_verify_command(manifest: Path, shard_files: tuple[Path, ...]) -> None:
    loaded = _manifest(manifest)
    try:
        shards = verify_shard_manifests(shard_files, root=loaded.root)
    except YakboxError as error:
        _fail(error)
    _emit(
        {
            "verified": len(shards),
            "plan_fingerprint": shards[0].plan_fingerprint,
        },
        f"Verified {len(shards)} complete shard(s)",
    )


def _model_profile_snippet(
    name: str, directory: Path, record: dict[str, object]
) -> str:
    variant = str(record["variant"])
    lines = [
        f"[profiles.{_toml_string(name)}]",
        'backend = "chatterbox-local"',
        'voice = "narrator"',
        f"variant = {_toml_string(variant)}",
        f"model_directory = {_toml_string(str(directory))}",
        f"model_fingerprint = {_toml_string(str(record['fingerprint']))}",
    ]
    if variant == "mlx-turbo":
        lines.append('device = "auto"')
    return "\n".join(lines)


async def _direct_tts(
    text: str,
    *,
    backend: str,
    voice: str,
    profile: str | None,
    out: Path,
    output_format: AudioFormat,
    overwrite: bool,
    chatterbox: ChatterboxSynthesisOptions | None = None,
    reference_audio: Path | None = None,
    speed: float = 1.0,
) -> tuple[SpeechArtifact, HostedUsageSnapshot | None]:
    request = SpeechSynthesisRequest(
        text=text,
        voice=voice,
        backend=backend,
        profile=profile,
        output_format=output_format,
        chatterbox=chatterbox,
        reference_audio=reference_audio,
    )
    session = open_speech_backend(
        backend,
        device="auto" if chatterbox and chatterbox.variant == "mlx-turbo" else None,
    )
    return await synthesize_text(
        request, session, destination=out, overwrite=overwrite, speed=speed
    )


async def _direct_vc(
    input_audio: Path,
    *,
    backend: str,
    voice: str,
    profile: str | None,
    reference_audio: Path | None,
    out: Path,
    overwrite: bool,
) -> SpeechArtifact:
    async with open_transformation_backend(backend) as service:
        return await service.transform_to_file(
            SpeechTransformationRequest(
                input_path=input_audio,
                voice=voice,
                backend=backend,
                profile=profile,
                reference_audio=reference_audio,
            ),
            out,
            overwrite=overwrite,
        )


def _read_text(text: str | None, text_file: Path | None) -> str:
    if text is not None and text_file is not None:
        raise click.UsageError("Provide either TEXT or --text-file, not both")
    if text_file is not None:
        try:
            if str(text_file) == "-":
                return sys.stdin.read()
            return text_file.read_text(encoding="utf-8")
        except UnicodeError as error:
            raise click.BadParameter(
                "must contain valid UTF-8 text; save the input as UTF-8",
                param_hint="--text-file",
            ) from error
        except OSError as error:
            raise click.BadParameter(
                "cannot read input; check that the file exists and is readable",
                param_hint="--text-file",
            ) from error
    if text is None:
        raise click.UsageError("Provide TEXT or --text-file")
    return text


def _optional_text(text: str | None, text_file: Path | None) -> str | None:
    if text is None and text_file is None:
        return None
    return _read_text(text, text_file)


def _load_config() -> YakboxConfig:
    try:
        return load_config()
    except YakboxError as error:
        _fail(error)


def _manifest(path: Path) -> AudiobookManifest:
    try:
        return load_manifest(path)
    except YakboxError as error:
        _fail(error)


def _release_manifest_path(value: str, release_root: Path) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    return (release_root / value / "release.json").resolve()


def _emit(
    value: dict[str, object],
    message: str,
    *,
    status: str = "ok",
    exit_code: int = 0,
    soft_wrap: bool = False,
) -> None:
    context = _context()
    if context.json_output:
        payload = {
            **runtime_metadata("cli-output"),
            "command": _command_identifier(),
            "status": status,
            "exit_code": exit_code,
            "data": value,
        }
        click.echo(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    elif not context.quiet and message:
        console.print(message, soft_wrap=soft_wrap, markup=not soft_wrap)


def _emit_bootstrap_error(
    *,
    code: str,
    message: str,
    exit_code: int,
    status: str = "error",
    command: str | None = None,
) -> NoReturn:
    click.echo(
        json.dumps(
            {
                **runtime_metadata("cli-output"),
                "command": command or _command_identifier(),
                "status": status,
                "exit_code": exit_code,
                "error": {
                    "code": code,
                    "message": message.replace("\n", " ")[:2_048],
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    raise SystemExit(exit_code)


def _click_error_code(error: click.ClickException) -> str:
    if isinstance(error, click.NoSuchOption):
        return "unknown_option"
    if isinstance(error, click.MissingParameter):
        return "missing_parameter"
    if isinstance(error, click.BadParameter):
        return "invalid_argument"
    if isinstance(error, click.UsageError):
        return "usage_error"
    return "cli_error"


def _fail(error: Exception) -> NoReturn:
    context = _context()
    message = str(error).replace("\n", " ")[:2048]
    if context.json_output:
        click.echo(
            json.dumps(
                {
                    **runtime_metadata("cli-output"),
                    "command": _command_identifier(),
                    "status": "error",
                    "exit_code": 1,
                    "error": {
                        "code": stable_error_code(error),
                        "message": message,
                    },
                },
                sort_keys=True,
            )
        )
        raise click.exceptions.Exit(1)
    raise click.ClickException(message)


def _command_identifier() -> str:
    context = click.get_current_context(silent=True)
    names: list[str] = []
    while context is not None and context.parent is not None:
        if context.info_name:
            names.append(context.info_name)
        context = context.parent
    return " ".join(reversed(names)) or "unknown"


def _command_hint(arguments: Sequence[str]) -> str:
    command: click.Command = main
    names: list[str] = []
    for argument in arguments:
        if not isinstance(command, click.Group):
            break
        child = command.commands.get(argument)
        if child is not None:
            names.append(argument)
            command = child
    return " ".join(names) or "unknown"


def _artifact_value(artifact: SpeechArtifact) -> dict[str, object]:
    return {
        "path": str(artifact.path),
        "backend": artifact.backend,
        "voice": artifact.voice,
        "format": artifact.output_format.value,
        "bytes_written": artifact.bytes_written,
        "sha256": artifact.sha256,
    }


def _usage_value(value: HostedUsageSnapshot | None) -> dict[str, object] | None:
    if value is None:
        return None
    return {
        "logical_items": value.logical_items,
        "provider_attempts": value.provider_attempts,
        "submitted_characters": value.submitted_characters,
        "estimated_spend": (
            str(value.estimated_spend) if value.estimated_spend is not None else None
        ),
        "currency": str(value.currency) if value.currency is not None else None,
        "ambiguous_attempts": value.ambiguous_attempts,
        "basis": "estimate" if value.estimated_spend is not None else "usage_only",
    }


def _module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


register_dialogue_commands(main, emit=_emit, fail=_fail)
register_migration_commands(main, emit=_emit, fail=_fail)
register_queue_commands(main, emit=_emit, fail=_fail)
register_repair_commands(main, emit=_emit, fail=_fail)
register_runtime_commands(main, emit=_emit, fail=_fail)
register_whisper_commands(main, emit=_emit, fail=_fail)
register_workspace_commands(main, emit=_emit, fail=_fail)
configure_cli_help(main)
configure_cli_completion(main)
