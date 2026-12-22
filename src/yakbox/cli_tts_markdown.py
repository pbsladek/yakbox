"""Export editable, profile-specific performance scripts."""

from pathlib import Path

import click

from yakbox._files import atomic_write_bytes, safe_child
from yakbox.audiobook.build import prepare_build
from yakbox.audiobook.direction import DirectionResult, LocalDirector, direct_chapter
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.planner import BuildStage, SpeechChunk
from yakbox.cli_callbacks import callbacks
from yakbox.cli_options import manifest_option
from yakbox.errors import ValidationError, YakboxError
from yakbox.speech.native_whisper import NativeWhisper


@click.command("tts-markdown")
@manifest_option
@click.option(
    "--target",
    default="default",
    show_default=True,
    help="Target whose routing and chunking to use.",
)
@click.option("--chapter", help="Limit the template to the selected chapter.")
@click.option("--profile", help="Export passages routed to this profile.")
@click.option(
    "--all-profiles", is_flag=True, help="Export all routed voices in reading order."
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    required=True,
    help="New workspace-relative .tts.md file.",
)
def tts_markdown_command(
    manifest: Path,
    target: str,
    chapter: str | None,
    profile: str | None,
    out: Path,
    *,
    all_profiles: bool,
) -> None:
    """Write an editable performance script relative to the manifest directory."""
    try:
        if profile is not None and all_profiles:
            raise ValidationError("Choose either --profile or --all-profiles")
        loaded = load_manifest(manifest)
        destination = safe_child(loaded.root, loaded.root / out)
        if not destination.name.endswith(".tts.md"):
            raise ValidationError("--out must name a .tts.md file")
        if any(destination.is_relative_to(t.output_root) for t in loaded.targets):
            raise ValidationError("Write the performance script outside build outputs")
        prepared = prepare_build(loaded, target_name=target, chapter_selector=chapter)
        name = loaded.profile(profile or prepared.plan.profile).name
        sections = [
            f"## {node.chapter_id}/{part.id}\n\n{part.text}\n"
            for node in prepared.nodes
            if node.stage is BuildStage.SYNTHESIZE
            for part in node.iter_parts()
            if isinstance(part, SpeechChunk)
            and (all_profiles or part.route.profile == name)
        ]
        if not sections:
            raise ValidationError("No speech chunks routed to the selected profile")
        atomic_write_bytes(destination, "\n".join(sections).encode())
    except (YakboxError, OSError) as error:
        callbacks().fail(error)
    callbacks().emit(
        {"path": str(destination), "chunks": len(sections)}, str(destination)
    )


@click.command("direct")
@manifest_option
@click.option(
    "--target", default="default", show_default=True, help="Drama 3 build target."
)
@click.option("--chapter", required=True, help="One chapter number or ID.")
@click.option(
    "--reference-manifest",
    type=click.Path(path_type=Path, exists=True),
    help="Optional performance to compare with the current Drama 3 reading.",
)
@click.option(
    "--focus",
    type=click.Choice(["delivery", "pacing", "both"]),
    default="delivery",
    show_default=True,
    help="Suggest acting changes, speech gaps, or both.",
)
@click.option(
    "--reference-target",
    default="default",
    show_default=True,
    help="Reference build target.",
)
@click.option(
    "--current-assembly",
    type=click.Path(path_type=Path, exists=True),
    help="Saved timeline for the current Drama 3 take.",
)
@click.option(
    "--whisper-bin",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Local SGLang-Omni whisper_transcribe executable.",
)
@click.option(
    "--whisper-model",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    help="Local native Whisper checkpoint directory.",
)
@click.option("--only-flagged", is_flag=True, help="Direct only flagged passages.")
@click.option(
    "--review-only", is_flag=True, help="Review audio without Qwen or a draft."
)
@click.option(
    "--python",
    "interpreter",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Python executable in the local Qwen environment.",
)
@click.option(
    "--model",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    help="Local Qwen2.5-Omni model directory.",
)
@click.option("--brief", default="", help="Acting notes for the chapter.")
@click.option(
    "--point-cues",
    is_flag=True,
    help="Let Qwen suggest a laugh or sigh at an explicit narrated action.",
)
@click.option(
    "--keep-chunk",
    multiple=True,
    help="Preserve this approved passage ID. Repeat as needed.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    help="New workspace-relative .tts.md file.",
)
def direct_command(
    *,
    manifest: Path,
    target: str,
    chapter: str,
    reference_manifest: Path | None,
    focus: str,
    point_cues: bool,
    reference_target: str,
    current_assembly: Path | None,
    interpreter: Path | None,
    model: Path | None,
    whisper_bin: Path | None,
    whisper_model: Path | None,
    only_flagged: bool,
    review_only: bool,
    brief: str,
    keep_chunk: tuple[str, ...],
    out: Path | None,
) -> None:
    """Review a Drama 3 reading or draft a script with local Qwen2.5-Omni."""
    try:
        loaded = load_manifest(manifest)
        if (whisper_bin is None) != (whisper_model is None):
            raise ValidationError("Supply --whisper-bin and --whisper-model together")
        whisper = (
            NativeWhisper(whisper_bin, whisper_model)
            if whisper_bin and whisper_model
            else None
        )
        director = None
        if review_only:
            if (
                interpreter
                or model
                or out
                or only_flagged
                or focus != "delivery"
                or point_cues
                or brief
            ):
                raise ValidationError("Use --review-only without direction options")
        else:
            if not interpreter or not model or not out:
                raise ValidationError("Direction requires --python, --model and --out")
            director = LocalDirector(interpreter, model)
        result = direct_chapter(
            loaded,
            load_manifest(reference_manifest) if reference_manifest else None,
            director,
            target=target,
            chapter=chapter,
            reference_target=reference_target,
            current_assembly=current_assembly,
            brief=brief,
            keep=keep_chunk,
            out=out,
            focus=focus,
            point_cues=point_cues,
            only_flagged=only_flagged,
            whisper=whisper,
        )
    except (YakboxError, OSError) as error:
        callbacks().fail(error)
    _emit_direction(result, loaded.root, out)


def _emit_direction(result: DirectionResult, root: Path, out: Path | None) -> None:
    data: dict[str, object] = {}
    lines: list[str] = []
    if review := result.review:
        summary = review.summary()
        data["review"] = summary
        lines.append(
            f"Reviewed {len(review.readings)} passages, {review.cached} cached, "
            f"{summary['selected']} candidates"
        )
        for cid, reading in review.readings.items():
            if reading.flags or reading.differences.total:
                notes = ", ".join(reading.flags) or "single substitution"
                suffix = " (protected)" if reading.protected else ""
                lines.append(f"{reading.start_seconds:.2f}s {cid}  {notes}{suffix}")
        if baseline := result.reference_review:
            data["reference_review"] = baseline.summary()
            lines.append(
                f"Whisper differences, reference {baseline.differences}, "
                f"current {review.differences}"
            )
            for cid, current in review.readings.items():
                before = baseline.readings[cid].differences.total
                if current.differences.total > before:
                    lines.append(
                        f"{current.start_seconds:.2f}s {cid}  "
                        f"more differences ({before} to {current.differences.total})"
                    )
    if out:
        path = str((root / out).resolve())
        data.update(
            path=path,
            directions=result.directions,
            gaps=result.gaps,
            point_cues=result.cues,
        )
        lines.append(
            f"Wrote {result.directions} directions, {result.gaps} gaps and "
            f"{result.cues} point cues to {path}"
        )
    callbacks().emit(data, "\n".join(lines))
