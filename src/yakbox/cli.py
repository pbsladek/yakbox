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
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal, NoReturn, TextIO, cast, overload, override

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
    ReleaseCheck,
    ReleaseListing,
    execute_prepared,
    list_releases,
    prepare_build,
    publication_label,
    publish_completed_build,
)
from yakbox.audiobook.manifest import (
    MAX_MEDIA_CONCURRENCY,
    AudiobookManifest,
    find_target,
    load_release_targets,
)
from yakbox.audiobook.planner import select_chapters
from yakbox.audiobook.release_assembly import assemble_snapshot, export_snapshot_m4b
from yakbox.audiobook.release_export import export_release, resolve_release_id
from yakbox.audiobook.scene_preview import preview_scene
from yakbox.audiobook.sources import PronunciationAudit, normalize_manifest
from yakbox.audiobook.status import read_run_history
from yakbox.audiobook.transcript_export import TranscriptOptions, export_transcripts
from yakbox.chatterbox_models import VARIANTS, record_snapshot, verify_snapshot
from yakbox.cli_callbacks import CommandCallbacks, OutputStatus
from yakbox.cli_completion import configure_cli_completion, discover_manifest
from yakbox.cli_dialogue import register_dialogue_commands
from yakbox.cli_help import BuildHelpCommand, TaskGroup, configure_cli_help
from yakbox.cli_migrate import register_migration_commands
from yakbox.cli_options import (
    audio_output_options,
    explicit_text_options,
    manifest_option,
    requests_json,
    resolve_audio_output,
    text_file_option,
    timestamp_seconds,
)
from yakbox.cli_queue import register_queue_commands
from yakbox.cli_repair import register_repair_commands
from yakbox.cli_runtime import register_runtime_commands
from yakbox.cli_status import (
    current_status,
    run_status,
    status_failures,
    status_timings,
    wait_for_run,
    watch_status,
)
from yakbox.cli_tts_markdown import direct_command, tts_markdown_command
from yakbox.cli_whisper import register_whisper_commands
from yakbox.cli_workspace import _toml_string, register_workspace_commands
from yakbox.config import YakboxConfig, load_config
from yakbox.contracts import runtime_metadata
from yakbox.diagnostics import DiagnosticStatus, run_doctor
from yakbox.direct_batch import synthesize_batch
from yakbox.direct_join import join_clips
from yakbox.direct_speech import synthesize_profile_text, synthesize_text
from yakbox.errors import (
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
    def __init__(self, *, json_output: bool, quiet: bool) -> None:
        self.json_output = json_output
        self.quiet = quiet


@dataclass(slots=True)
class _Invocation:
    context: click.Context | None = None


_INVOCATION_CONTEXT: ContextVar[_Invocation | None] = ContextVar(
    "cli_invocation_context", default=None
)


class YakboxGroup(click.Group):
    """Preserve machine-readable output even when Click rejects arguments."""

    @override
    def format_commands(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        workflow = (
            "init",
            "check",
            "preview",
            "plan",
            "build",
            "status",
            "release",
            "wait",
        )
        tools = ("audio", "project", "artifacts", "repair", "queue", "setup", "doctor")
        for title, names in (("Audiobook workflow", workflow), ("Tools", tools)):
            with formatter.section(title):
                formatter.write_dl(
                    [
                        (name, command.get_short_help_str())
                        for name in names
                        if (command := self.get_command(ctx, name)) is not None
                    ]
                )

    @overload
    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: Literal[True] = True,
        windows_expand_args: bool = True,
        **extra: object,
    ) -> NoReturn: ...

    @overload
    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: object,
    ) -> object: ...

    @override
    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: object,
    ) -> object:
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
        json_requested = requests_json(self, arguments)
        invocation = _Invocation()
        token = _INVOCATION_CONTEXT.set(invocation)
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
                    command=_usage_command(error, invocation),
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
                    command=_command_identifier(invocation.context),
                )
            click.echo("Aborted!", err=True)
            raise SystemExit(130) from None
        except Exception:
            if json_requested:
                _emit_bootstrap_error(
                    code="internal_error",
                    message="An unexpected internal error occurred",
                    exit_code=1,
                    command=_command_identifier(invocation.context),
                )
            raise
        finally:
            _INVOCATION_CONTEXT.reset(token)
        raise SystemExit(result if isinstance(result, int) else 0)


def _context() -> Context:
    context = click.get_current_context().find_root().obj
    if isinstance(context, Context):
        return context
    return Context(json_output=False, quiet=False)


@click.group(
    cls=YakboxGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=False,
    epilog="Try yakbox init my-book --source manuscript.docx",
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
@click.pass_context
def main(
    context: click.Context,
    json_output: bool,
    no_color: bool,
    quiet: bool,
) -> None:
    """Build reproducible audiobooks and use speech backends directly."""
    console.no_color = error_console.no_color = no_color or bool(
        os.environ.get("NO_COLOR")
    )
    context.obj = Context(json_output=json_output, quiet=quiet)


@main.group("audio", cls=TaskGroup, short_help="Generate, edit, and inspect audio.")
def audio_group() -> None:
    """Generate, edit, and inspect audio files."""


@main.group(
    "project", cls=TaskGroup, short_help="Explore the manuscript and build plan."
)
def project_group() -> None:
    """Explore the manuscript, diagnose a build, and manage project formats."""


@main.group(
    "setup", cls=TaskGroup, short_help="Manage models, runtimes, and completion."
)
def setup_group() -> None:
    """Manage local models, runtimes, and shell completion."""


@main.group(
    "release", cls=TaskGroup, short_help="Check, publish, and deliver releases."
)
def release_group() -> None:
    """Check, publish, and deliver audiobook releases."""


@main.command("check", short_help="Check the manifest and manuscript.")
@manifest_option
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


@project_group.command("chapters")
@manifest_option
@click.option("--target", help="Use this target's source normalization.")
@click.option("--chapter", help="Filter by chapter number, range, ID, or title.")
def chapters_command(manifest: Path, target: str | None, chapter: str | None) -> None:
    """List chapter IDs, titles, and spoken source ranges."""
    try:
        loaded = load_manifest(manifest)
        document = normalize_manifest(loaded, target_name=target)
        chapters = select_chapters(document.chapters, chapter)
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


@project_group.group("pronunciations")
def pronunciations_group() -> None:
    """Inspect the pronunciation lexicon against speakable source text."""


@pronunciations_group.command("audit")
@manifest_option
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


@main.command("build", cls=BuildHelpCommand, short_help="Build chapter audio.")
@manifest_option
@click.option(
    "--target",
    "targets",
    multiple=True,
    default=("default",),
    help="Build this target. Repeat to build sequentially in the given order.",
)
@click.option("--chapter")
@click.option(
    "--select",
    "selection",
    multiple=True,
    type=click.Choice(["changed", "failed", "missing"]),
    help="Select chapters by what changed, failed, or needs output.",
)
@click.option(
    "--since",
    metavar="RELEASE_ID_OR_PATH",
    help="With --select changed, compare against a release.",
)
@click.option("--profile")
@click.option(
    "--no-resume", is_flag=True, help="Start a new run using reusable artifacts."
)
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
    type=click.Choice(
        ["synthesize", "master", "verify_manuscript", "encode_mp3", "inspect"]
    ),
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
    "--memory-aware", is_flag=True, help="Bound local batches using measured memory."
)
@click.option(
    "--cache-only", is_flag=True, help="Build only with verified cached speech."
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    help="With --select missing, limit the number of chapters.",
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
def build_command(  # noqa: PLR0917 - Click supplies the callback parameters
    manifest: Path,
    targets: tuple[str, ...],
    chapter: str | None,
    selection: tuple[str, ...],
    since: str | None,
    profile: str | None,
    from_stage: str | None,
    through_stage: str | None,
    stage: str | None,
    exclude_chapters: tuple[str, ...],
    media_jobs: int | None,
    cache_only: bool,
    memory_aware: bool,
    limit: int | None,
    keep_going: bool,
    refresh_from: str | None,
    no_resume: bool = False,
    no_progress: bool = False,
) -> None:
    """Generate and reuse chapter audio for the selected target."""
    if len(selection) > 1:
        raise click.UsageError("Use --select once per invocation")
    options = _BuildCommandOptions(
        manifest=manifest,
        chapter=chapter,
        selection=next(iter(selection), None),
        since=since,
        profile=profile,
        resume=not no_resume,
        dry_run=click.get_current_context().info_name == "plan",
        from_stage=from_stage,
        through_stage=through_stage,
        stage=stage,
        no_progress=no_progress,
        exclude_chapters=exclude_chapters,
        media_jobs=media_jobs,
        cache_only=cache_only,
        memory_aware=memory_aware,
        limit=limit,
        keep_going=keep_going,
        refresh_from=refresh_from,
    )
    try:
        output = _run_builds(options, targets)
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit_build(output)


def _emit_build(output: _BuildOutput) -> None:
    _emit(
        output.data,
        output.message,
        status="partial_failure" if output.exit_code else "ok",
        exit_code=output.exit_code,
        soft_wrap=True,
    )
    if output.exit_code:
        raise click.exceptions.Exit(output.exit_code)


main.add_command(
    BuildHelpCommand(
        "plan",
        callback=build_command.callback,
        params=[
            option
            for option in build_command.params
            if option.name not in {"no_resume", "no_progress"}
        ],
        help="Show what a build would do, including reuse and estimated time.",
        short_help="Show pending work and estimated time.",
    )
)


@dataclass(frozen=True, slots=True)
class _BuildCommandOptions:
    manifest: Path
    chapter: str | None = None
    selection: str | None = None
    since: str | None = None
    profile: str | None = None
    resume: bool = True
    dry_run: bool = False
    from_stage: str | None = None
    through_stage: str | None = None
    stage: str | None = None
    no_progress: bool = False
    exclude_chapters: tuple[str, ...] = ()
    media_jobs: int | None = None
    cache_only: bool = False
    memory_aware: bool = False
    limit: int | None = None
    keep_going: bool = False
    refresh_from: str | None = None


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
    if len(set(targets)) != len(targets):
        raise click.UsageError("Build targets must be unique")
    requests = tuple(_resolve_build_request(options, target) for target in targets)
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


def _check_cached_targets(prepared: tuple[PreparedBuild, ...]) -> None:
    for plan in prepared:
        if plan.nodes:
            plan.preflight()


def _prepare_cli_build(
    manifest: AudiobookManifest,
    options: _BuildCommandOptions,
    request: _ResolvedBuildRequest,
) -> PreparedBuild:
    prepared = prepare_build(
        manifest,
        target_name=request.target,
        profile_override=options.profile,
        chapter_selector=options.chapter,
        from_stage=request.from_stage,
        through_stage=request.through_stage,
        exclude_chapters=options.exclude_chapters,
    )
    prepared = replace(
        prepared,
        refresh=options.refresh_from is not None,
        keep_going=options.keep_going,
        cache_only=options.cache_only,
        target=replace(
            prepared.target,
            memory_aware=options.memory_aware or prepared.target.memory_aware,
            media_concurrency=options.media_jobs or prepared.target.media_concurrency,
        ),
    )
    if request.selection is not None:
        since = (
            _release_manifest_path(
                resolve_release_id(manifest.path, request.target, options.since),
                prepared.target.output_root / "release",
            )
            if options.since is not None
            else None
        )
        selected = prepared.select(request.selection, since, limit=options.limit)
        return selected if selected is not None else prepared.for_chapters(frozenset())
    return prepared


def _run_cli_build(
    options: _BuildCommandOptions,
    request: _ResolvedBuildRequest,
    prepared: PreparedBuild,
) -> _BuildOutput:
    if not prepared.plan.nodes and not options.dry_run:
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
    result = _execute_cli_build(options, prepared)
    if options.dry_run:
        return _plan_output(result, prepared, request.selection)
    return _completed_build_output(result)


def _execute_cli_build(
    options: _BuildCommandOptions, prepared: PreparedBuild
) -> BuildResult:
    with _build_progress(options, len(prepared.nodes)) as progress:
        return asyncio.run(
            execute_prepared(
                prepared,
                dry_run=options.dry_run,
                resume=options.resume,
                progress=progress,
            )
        )


def _plan_output(
    result: BuildResult, prepared: PreparedBuild, selection: str | None
) -> _BuildOutput:
    empty = not prepared.plan.nodes
    data = {
        **prepared.plan_document(),
        "status": "up_to_date" if empty else "planned",
        "selection": selection,
        "preflight": result.preflight.to_dict(),
        "change_summary": result.preflight.change_summary.to_dict(),
    }
    return _BuildOutput(
        data,
        f"No {selection} chapters to build" if empty else _plan_message(result),
    )


def _completed_build_output(result: BuildResult) -> _BuildOutput:
    data = _build_result_data(result)
    message = _build_result_message(result)
    if result.failed_nodes:
        return _BuildOutput(
            data, f"{message}\nFailed stages: {', '.join(result.failed_nodes)}", 1
        )
    return _BuildOutput(data, message)


def _resolve_build_request(
    options: _BuildCommandOptions, target: str
) -> _ResolvedBuildRequest:
    if options.stage is not None and (
        options.from_stage is not None or options.through_stage is not None
    ):
        raise click.UsageError("--stage cannot be combined with --from or --through")
    if options.limit is not None and options.selection != "missing":
        raise click.UsageError("--limit requires --select missing")
    if options.since is not None and options.selection != "changed":
        raise click.UsageError("--since requires --select changed")
    if options.refresh_from and (
        options.from_stage or options.stage or options.selection
    ):
        raise click.UsageError(
            "--refresh-from cannot be combined with --from, --stage, or --select"
        )
    return _ResolvedBuildRequest(
        target=target,
        selection=options.selection,
        from_stage=options.refresh_from or options.stage or options.from_stage,
        through_stage=options.stage or options.through_stage,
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
    audio = tuple(
        item
        for item in result.artifacts
        if item.kind in (ArtifactKind.RAW, ArtifactKind.MASTER, ArtifactKind.DELIVERY)
    )
    reused_ids = frozenset(result.reused_nodes)
    reused = sum(item.id in reused_ids for item in audio)
    summary = (
        f"Build {result.status} · {len(audio) - reused} audio files written, "
        f"{reused} reused"
    )
    for kind in (ArtifactKind.DELIVERY, ArtifactKind.MASTER, ArtifactKind.RAW):
        directory = next(
            (item.path.parent for item in audio if item.kind is kind), None
        )
        if directory is not None:
            return f"{summary}\nAudio output · {directory}"
    return summary


def _plan_message(result: BuildResult) -> str:
    lines = [
        f"Plan for {result.target} · {result.preflight.pending_nodes} pending stages · "
        f"{result.preflight.pending_synthesis_chunks} speech chunks to generate"
    ]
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


@audio_group.command("compare")
@manifest_option
@click.option("--target", default="default", show_default=True)
@click.option("--profile", "profiles", multiple=True, required=True)
@click.option("--chapter")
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
def audition_command(  # noqa: PLR0917 - Click supplies the callback parameters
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


@main.command("preview", short_help="Listen to a short sample.")
@manifest_option
@click.option("--target", default="default", show_default=True)
@click.option("--profile")
@click.option("--chapter")
@click.option("--lines", help="Render one chapter's source line range (START-END).")
@explicit_text_options
@click.option(
    "--play",
    is_flag=True,
    help="Open the generated preview in the default audio player.",
)
def preview_command(  # noqa: PLR0917 - Click supplies the callback parameters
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
        if lines is not None and chapter is None:
            raise click.UsageError("--lines requires --chapter")
        if sample is not None:
            record = asyncio.run(
                preview_audiobook(
                    loaded,
                    target_name=target,
                    profile_override=profile,
                    text=sample,
                )
            )
        else:
            record = asyncio.run(
                preview_scene(
                    loaded,
                    target_name=target,
                    profile_override=profile,
                    chapter_selector=chapter,
                    lines=_preview_line_range(lines) if lines is not None else None,
                )
            )
        if play:
            play_audio(record.path)
    except (YakboxError, OSError, ValueError) as error:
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


@audio_group.command("inspect")
@click.argument(
    "paths",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def inspect_command(paths: tuple[Path, ...]) -> None:
    """Show the duration, format, and audio properties of files."""
    _inspect_files(paths, verify=False)


@release_group.command("assemble")
@manifest_option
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
            assemble_snapshot(
                manifest,
                target_name=target,
                release_id=resolve_release_id(manifest, target, release_id),
            )
            if release_id is not None
            else assemble_release(
                load_manifest(manifest), target_name=target, chapter_selector=chapter
            )
        )
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit({"path": str(destination)}, f"Assembled {destination}")


@release_group.command("check")
@manifest_option
@click.option("--target", default="default")
def release_check_command(manifest: Path, target: str) -> None:
    """Check whether the working audio is ready to publish."""
    try:
        result = check_release(load_manifest(manifest), target_name=target)
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit_build(
        _BuildOutput(
            result.to_dict(),
            "Ready to publish. Run yakbox release publish to create a snapshot."
            if result.complete
            else "\n".join(result.issues),
            0 if result.complete else 1,
        )
    )


@release_group.command("publish")
@manifest_option
@click.option("--target", default="default")
@click.option("--label", help="Label the published snapshot.")
@click.option(
    "--build",
    "build_first",
    is_flag=True,
    help="Complete a full build before publishing.",
)
@click.option(
    "--cache-only", is_flag=True, help="With --build, use verified cached speech."
)
@click.option(
    "--keep-going",
    is_flag=True,
    help="With --build, continue independent chapters after a failure.",
)
def release_publish_command(
    *,
    manifest: Path,
    target: str,
    label: str | None,
    build_first: bool,
    cache_only: bool,
    keep_going: bool,
) -> None:
    """Publish an immutable local snapshot of the completed target."""
    if not build_first and (cache_only or keep_going):
        raise click.UsageError("--cache-only and --keep-going require --build")
    try:
        label = publication_label(label)
        loaded = load_manifest(manifest)
        if build_first:
            options = _BuildCommandOptions(
                manifest, cache_only=cache_only, keep_going=keep_going
            )
            output = _build_and_publish(loaded, target, options, label=label)
        else:
            result = check_release(
                loaded, target_name=target, write_manifest=True, label=label
            )
            output = _publication_output(result)
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit_build(output)


def _build_and_publish(
    manifest: AudiobookManifest,
    target: str,
    options: _BuildCommandOptions,
    *,
    label: str | None,
) -> _BuildOutput:
    request = _resolve_build_request(options, target)
    prepared = _prepare_cli_build(manifest, options, request)
    selected = {node.stage for node in prepared.nodes}
    missing = dict.fromkeys(
        node.stage.value for node in prepared.plan.nodes if node.stage not in selected
    )
    if missing:
        raise ValidationError(
            f"Target {target!r} omits stages required for publication: "
            + ", ".join(missing)
        )
    build = _execute_cli_build(options, prepared)
    if build.failed_nodes:
        issues = (f"Failed stages: {', '.join(build.failed_nodes)}",)
        result = ReleaseCheck(False, issues, (), ())
    else:
        result = publish_completed_build(
            load_manifest(manifest.path), build, label=label
        )
    return _publication_output(result, build=build)


def _publication_output(
    result: ReleaseCheck, *, build: BuildResult | None = None
) -> _BuildOutput:
    data = result.to_dict()
    path = result.release_manifest
    if path is not None:
        data["release_id"] = path.parent.name
    if build is not None:
        data["build"] = _build_result_data(build)
    message = (
        f"Published {path.parent.name}\n{path}" if path else "\n".join(result.issues)
    )
    return _BuildOutput(data, message, 0 if path else 1)


@release_group.command("list")
@manifest_option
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
@click.argument("release_id", metavar="RELEASE_ID_OR_LATEST")
@manifest_option
@click.option("--target", default="default")
@click.option(
    "--out",
    "destination",
    type=click.Path(path_type=Path),
    required=True,
    help="Create a new directory, ZIP archive, or M4B file.",
)
@click.option(
    "--format",
    "audio_format",
    type=click.Choice(["mp3", "wav", "flac", "m4b"]),
    help="Choose the audio format. Defaults to M4B for .m4b output, MP3 otherwise.",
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
    audio_format: str | None,
    playlist: bool,
    chapter: str | None,
    include_cover: bool,
    filename_style: str,
) -> None:
    """Deliver chapter files or an M4B from an immutable release."""
    suffix = destination.suffix.lower()
    archive = suffix == ".zip"
    selected = _release_export_format(suffix, audio_format)
    if selected == "m4b" and (
        playlist or chapter is not None or include_cover or filename_style != "id"
    ):
        raise click.UsageError(
            "Chapter filters and delivery extras require a directory or ZIP"
        )
    try:
        release_id = resolve_release_id(manifest, target, release_id)
        if selected == "m4b":
            path = export_snapshot_m4b(manifest, target, release_id, destination)
            _emit(
                {
                    "release_id": release_id,
                    "target": target,
                    "format": selected,
                    "path": str(path),
                },
                f"Exported {path}",
                soft_wrap=True,
            )
            return
        result = export_release(
            manifest,
            release_id,
            target_name=target,
            destination=destination,
            audio_format=selected,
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
            "format": selected,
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


def _release_export_format(suffix: str, audio_format: str | None) -> str:
    if suffix == ".m4b":
        if audio_format not in (None, "m4b"):
            raise click.UsageError("Output extension conflicts with --format")
        return "m4b"
    if audio_format == "m4b":
        raise click.UsageError("M4B export requires an .m4b output")
    if suffix in {".mp3", ".wav", ".flac"}:
        raise click.UsageError("Export chapter files to a directory or .zip file")
    return audio_format or "mp3"


@release_group.command("transcripts")
@click.argument("release_id")
@manifest_option
@click.option("--target", default="default", help="Select the published edition.")
@click.option("--chapter", help="Export only these chapters.")
@click.option(
    "--out",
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
            export_transcripts(
                manifest,
                resolve_release_id(manifest, target, release_id),
                destination,
                options,
            )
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
@manifest_option
@click.option("--target", default="default", show_default=True)
def release_diff_command(
    left: str,
    right: str,
    manifest: Path,
    target: str,
) -> None:
    """Compare two release IDs or release.json paths."""
    try:
        edition = find_target(load_release_targets(manifest), target)
        release_root = edition.output_root / "release"
        left_path = _release_manifest_path(
            resolve_release_id(manifest, target, left), release_root
        )
        right_path = _release_manifest_path(
            resolve_release_id(manifest, target, right), release_root
        )
        result = diff_releases(
            left_path, right_path, legacy_m4b_bitrate=edition.m4b_bitrate
        )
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
@manifest_option
@click.option("--target", default="default", show_default=True)
@click.option(
    "--watch",
    is_flag=True,
    help="Refresh build progress every two seconds until Ctrl+C.",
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
    "--timings", is_flag=True, help="Show stage and chapter time for saved runs."
)
def status_command(  # noqa: PLR0917 - Click supplies the callback parameters
    manifest: Path,
    target: str,
    watch: bool,
    limit: int | None,
    interval: float | None,
    timings: bool,
) -> None:
    """Show run and managed-artifact status."""
    if watch and (_context().json_output or _context().quiet):
        raise click.UsageError("--watch cannot be combined with --json or --quiet")
    if watch and (limit is not None or timings):
        raise click.UsageError("--limit and --timings cannot be combined with --watch")
    if not watch and interval is not None:
        raise click.UsageError("--interval requires --watch")
    if interval is not None and not math.isfinite(interval):
        raise click.BadParameter("must be finite", param_hint="--interval")
    try:
        manifest = manifest.expanduser().resolve()
        edition = find_target(load_release_targets(manifest), target)
        if watch:
            watch_status(
                manifest.parent,
                target,
                console,
                interval=interval if interval is not None else 2,
            )
            return
        runs = read_run_history(
            manifest.parent,
            target,
            limit=limit or 1,
        )
        extra, detail = _saved_status_details(
            manifest, target=target, runs=runs, timings=timings
        )
        inventory = inventory_artifacts(edition.output_root)
        current, summary = current_status(manifest, target)
    except (YakboxError, OSError, json.JSONDecodeError) as error:
        _fail(error)
    _emit_build(
        _BuildOutput(
            {
                "runs": runs,
                **current,
                **extra,
                "managed_artifacts": len(inventory.records),
                "managed_bytes": inventory.managed_bytes,
                "unknown_files": [str(path) for path in inventory.unknown_files],
            },
            f"{summary}\n{len(runs)} saved run(s), "
            f"{len(inventory.records)} managed artifact(s), "
            f"{inventory.managed_bytes} bytes" + (f"\n{detail}" if detail else ""),
            int("readiness_error" in current),
        )
    )


def _saved_status_details(
    manifest: Path,
    *,
    target: str,
    runs: tuple[dict[str, object], ...],
    timings: bool,
) -> tuple[dict[str, object], str]:
    extra: dict[str, object] = {}
    lines = []
    if len(runs) > 1:
        lines.extend(f"{run['run_id']} · {run['status']}" for run in runs)
    if timings:
        reports, message = status_timings(manifest.parent, runs)
        extra["timings"] = reports
        lines.append(message)
    if runs and runs[0].get("status") == "failed":
        failures, message = status_failures(manifest.parent, manifest, target, runs[0])
        extra["failures"] = failures
        lines.append(message)
    return extra, "\n".join(lines)


@main.command("wait", short_help="Wait for a specific build to finish.")
@manifest_option
@click.argument("run_id", required=False)
@click.option(
    "--next",
    "next_run",
    is_flag=True,
    help="Wait for a run started after this command.",
)
@click.option("--target", help="Select the target. With --next, defaults to default.")
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=3600.0,
    help="Stop waiting after this many seconds.",
)
@click.option(
    "--interval",
    type=click.FloatRange(min=0, min_open=True),
    default=2.0,
    help="Check progress at this interval in seconds.",
)
def wait_command(
    *,
    manifest: Path,
    run_id: str | None,
    next_run: bool,
    target: str | None,
    timeout: float,
    interval: float,
) -> None:
    """Wait for one build and return its final state."""
    if (run_id is not None) == next_run:
        raise click.UsageError("Supply RUN_ID or --next")
    if not math.isfinite(timeout) or not math.isfinite(interval):
        raise click.UsageError("--timeout and --interval must be finite")
    try:
        loaded = load_manifest(manifest)
        if next_run and target is None:
            target = "default"
        if target is not None:
            loaded.target(target)
        progress = wait_for_run(
            loaded.root,
            target,
            run_id,
            timeout=timeout,
            interval=interval,
        )
    except (YakboxError, OSError, ValueError) as error:
        _fail(error)
    _emit_build(
        _BuildOutput(
            run_status(progress),
            f"Run {progress.run_id} · {progress.state}",
            int(progress.state != "complete"),
        )
    )


@project_group.command("explain")
@manifest_option
@click.option("--target", default="default", show_default=True)
@click.option("--chapter")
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


@main.command("doctor", short_help="Check installation and device readiness.")
@click.option(
    "--manifest",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Include diagnostics for this project.",
)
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
def doctor_command(  # noqa: PLR0917 - Click supplies the callback parameters
    manifest: Path | None,
    target: str | None,
    backend: str | None,
    deep: bool,
    check_whisper: bool,
    strict: bool,
) -> None:
    """Run read-only installation and workspace diagnostics."""
    if manifest is None:
        closest = discover_manifest(Path.cwd())
        manifest = closest if closest.is_file() else None
    if target is not None and manifest is None:
        raise click.UsageError(
            "--target requires a project. Pass --manifest or run inside a book."
        )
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
    elif not _context().quiet or not accepted:
        table = Table("Check", "Status", "Summary", "Action")
        for item in report.diagnostics:
            if (
                item.status is DiagnosticStatus.FAIL
                or (strict and item.status is DiagnosticStatus.WARN)
                or not _context().quiet
            ):
                table.add_row(
                    item.id, item.status.value, item.summary, item.action or ""
                )
        (console if accepted else error_console).print(table)
    if not accepted:
        raise click.exceptions.Exit(1)


@main.group("artifacts")
def artifacts_group() -> None:
    """Inspect and safely clean generated artifacts."""


@artifacts_group.command("list")
@manifest_option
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
@manifest_option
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
@manifest_option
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
@manifest_option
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
@manifest_option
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
@manifest_option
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
@manifest_option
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


@artifacts_group.command("inspect")
@manifest_option
@click.option("--target", default="default")
def artifacts_inspect_command(manifest: Path, target: str) -> None:
    """Show audio properties for this project's managed files."""
    try:
        loaded = load_manifest(manifest)
        inventory = inventory_artifacts(loaded.target(target).output_root)
    except (YakboxError, OSError) as error:
        _fail(error)
    _inspect_files(
        tuple(
            record.path
            for record in inventory.records
            if record.media_type and record.media_type.startswith("audio/")
        ),
        verify=False,
    )


@artifacts_group.command("clean")
@manifest_option
@click.option("--target", default="default")
@click.option("--kind", type=click.Choice([item.value for item in ArtifactKind]))
@click.option("--older-than", type=click.IntRange(min=0))
@click.option("--keep-runs", type=click.IntRange(min=0))
@click.option("--apply", "apply_plan", is_flag=True)
def artifacts_clean_command(  # noqa: PLR0917 - Click supplies the callback parameters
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
@manifest_option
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
@manifest_option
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
@manifest_option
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


@audio_group.command("speak")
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
def tts_command(  # noqa: PLR0917 - Click supplies the callback parameters
    text: str | None,
    text_file: Path | None,
    backend: str | None,
    voice: str,
    profile: str | None,
    out: Path,
    output_format: str | None,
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
    if profile is not None and manifest is None:
        manifest = discover_manifest(Path.cwd())
        if not manifest.is_file():
            raise click.UsageError(
                "--profile requires a project. Pass --manifest or run inside a book."
            )
    out, output_format = resolve_audio_output(out, output_format)
    content = _read_text(text, text_file)
    format_value = AudioFormat(output_format)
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
            "The project profile supplies the backend, voice, and model settings"
        )


@audio_group.command("convert")
@click.argument("input_audio", type=click.Path(exists=True, path_type=Path))
@click.option("--backend", default="local", show_default=True)
@click.option("--voice", default="narrator", show_default=True)
@click.option("--profile")
@click.option("--reference-audio", type=click.Path(exists=True, path_type=Path))
@audio_output_options("converted.wav", include_format=False)
def vc_command(  # noqa: PLR0917 - Click supplies the callback parameters
    input_audio: Path,
    backend: str,
    voice: str,
    profile: str | None,
    reference_audio: Path | None,
    out: Path,
    overwrite: bool,
) -> None:
    """Transform an audio file using a shared transformation service."""
    out, _ = resolve_audio_output(out, None, allowed=("wav",))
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


@audio_group.command("batch")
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


@audio_group.command("join")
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
    out, _ = resolve_audio_output(out, None, allowed=("wav",))
    try:
        joined = join_clips(clips, out, overwrite=overwrite)
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(
        {"path": str(joined), "clips": len(clips), "sha256": sha256_file(joined)},
        f"Joined {len(clips)} clips into {joined}",
    )


@audio_group.command("clip")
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
    out, _ = resolve_audio_output(out, None, allowed=("wav",))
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


@audio_group.command("verify")
@click.argument(
    "paths",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def verify_command(paths: tuple[Path, ...]) -> None:
    """Fail if any file is unsuitable for audiobook production."""
    _inspect_files(paths, verify=True)


def _inspect_files(paths: tuple[Path, ...], *, verify: bool) -> None:
    try:
        reports = [inspect_audio(path) for path in paths]
    except (YakboxError, OSError) as error:
        _fail(error)
    lines = []
    for report in reports:
        validity = "PASS" if report.valid else "FAIL"
        lines.append(
            f"{report.path} · {validity} · {report.duration_seconds:.2f}s · "
            f"{report.format_name}/{report.codec} · "
            f"{report.sample_rate} Hz · {report.channels} channel(s)"
        )
        lines.extend(f"  {issue}" for issue in report.issues)
    exit_code = int(verify and any(not report.valid for report in reports))
    _emit_build(
        _BuildOutput(
            {"inspections": [report.to_dict() for report in reports]},
            "\n".join(lines) or "No managed audio files",
            exit_code,
        )
    )


@setup_group.group("models")
def models_group() -> None:
    """Install and verify local speech and analysis models."""


@models_group.group("chatterbox")
def chatterbox_models_group() -> None:
    """Check Chatterbox availability and manage recorded snapshots."""


@chatterbox_models_group.command("status")
def chatterbox_status_command() -> None:
    """Report whether Chatterbox is installed without loading it."""
    available = importlib.util.find_spec("chatterbox") is not None
    _emit(
        {"chatterbox_installed": available},
        "Chatterbox installed" if available else "Chatterbox not installed",
    )


@chatterbox_models_group.command("record")
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option(
    "--variant",
    type=click.Choice(VARIANTS),
    default="original",
    help="Select the snapshot variant.",
)
@click.option(
    "--repository", required=True, help="Record the source Hugging Face owner/name."
)
@click.option(
    "--revision", required=True, help="Record the full immutable source commit."
)
@click.option(
    "--license",
    "license_id",
    type=click.Choice(("MIT", "Apache-2.0")),
    help="Record the reviewed license. Required for MLX conversions.",
)
def chatterbox_record_command(
    directory: Path,
    variant: str,
    repository: str,
    revision: str,
    license_id: str | None,
) -> None:
    """Record the provenance of a trusted local Chatterbox snapshot."""
    try:
        value = record_snapshot(
            directory,
            variant=variant,
            repository=repository,
            revision=revision,
            license_id=license_id,
        )
    except (YakboxError, OSError) as error:
        _fail(error)
    _emit(value, f"Recorded {variant} snapshot {value['fingerprint']}")


@chatterbox_models_group.command("verify")
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option(
    "--variant",
    type=click.Choice(VARIANTS),
    default="original",
    help="Select the snapshot variant.",
)
@click.option(
    "--profile-snippet", metavar="NAME", help="Print a TOML profile with this name."
)
def chatterbox_verify_command(
    directory: Path, variant: str, profile_snippet: str | None
) -> None:
    """Verify a recorded Chatterbox snapshot."""
    if profile_snippet is not None and not profile_snippet.strip():
        raise click.BadParameter("must not be blank", param_hint="--profile-snippet")
    try:
        value = verify_snapshot(directory, variant=variant)
    except (YakboxError, OSError) as error:
        _fail(error)
    if profile_snippet is not None:
        message = _model_profile_snippet(profile_snippet, directory.resolve(), value)
        _emit({**value, "profile_snippet": message}, message, soft_wrap=True)
    else:
        _emit(value, f"Verified {variant} snapshot {value['fingerprint']}")


@setup_group.group("backends")
def backends_group() -> None:
    """Inspect available speech backends."""


@backends_group.command("list")
def backends_list_command() -> None:
    _emit(
        {
            "backends": [
                {"name": "fake", "available": True},
                {"name": "chatterbox-turbo-sglang", "available": True},
                {"name": "drama3", "available": True},
                {
                    "name": "chatterbox-local",
                    "available": _module("chatterbox") or _module("mlx_audio"),
                },
            ]
        },
        "fake\nchatterbox-turbo-sglang\ndrama3\nchatterbox-local",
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


@project_group.group("shards")
def shards_group() -> None:
    """Export and verify deterministic build shards."""


@shards_group.command("export")
@manifest_option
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
@manifest_option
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
                return cast(TextIO, sys.stdin).read()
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
    status: OutputStatus = "ok",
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
    elif message and exit_code:
        error_console.print(message, soft_wrap=True, markup=False)
    elif not context.quiet and message:
        console.print(message, soft_wrap=soft_wrap, markup=not soft_wrap)


def _emit_bootstrap_error(
    *,
    code: str,
    message: str,
    exit_code: int,
    status: Literal["error", "aborted"] = "error",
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


def _command_identifier(context: click.Context | None = None) -> str:
    context = context or click.get_current_context(silent=True)
    names: list[str] = []
    while context is not None and context.parent is not None:
        if context.info_name:
            names.append(context.info_name)
        context = context.parent
    return " ".join(reversed(names)) or "unknown"


def _usage_command(error: click.ClickException, invocation: _Invocation) -> str:
    context = error.ctx if isinstance(error, click.UsageError) else None
    return _command_identifier(context or invocation.context)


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


def _configure_output_options(group: click.Group) -> None:
    for command in group.commands.values():
        command.params.extend(
            click.Option(
                flags,
                is_flag=True,
                expose_value=False,
                callback=_enable_output_option,
                help=description,
            )
            for flags, description in (
                (["--json", "json_output"], "Emit versioned JSON."),
                (["--quiet", "-q"], "Suppress non-error output."),
                (["--no-color"], "Disable color output."),
            )
        )
        if isinstance(command, click.Group):
            _configure_output_options(command)


def _enable_output_option(
    ctx: click.Context,
    parameter: click.Parameter,
    value: bool,
) -> None:
    invocation = _INVOCATION_CONTEXT.get()
    if invocation is not None:
        invocation.context = ctx
    root = ctx.find_root()
    context = root.obj
    if not value or not isinstance(context, Context):
        return
    if parameter.name == "no_color":
        console.no_color = error_console.no_color = True
        return
    if parameter.name is not None:
        setattr(context, parameter.name, True)
        root.params[parameter.name] = True


CommandCallbacks(_emit, _fail).register(
    project_group, tts_markdown_command, direct_command
)
register_dialogue_commands(project_group, emit=_emit, fail=_fail)
register_migration_commands(project_group, emit=_emit, fail=_fail)
register_queue_commands(main, emit=_emit, fail=_fail)
register_repair_commands(main, emit=_emit, fail=_fail)
register_runtime_commands(setup_group, emit=_emit, fail=_fail)
register_whisper_commands(audio_group, models_group, emit=_emit, fail=_fail)
register_workspace_commands(
    main, setup_group, emit=partial(_emit, soft_wrap=True), fail=_fail
)
_configure_output_options(main)
configure_cli_help(main)
configure_cli_completion(main)
