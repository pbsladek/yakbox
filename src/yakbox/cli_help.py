"""Central help text and discoverability rules for the Click interface."""

from __future__ import annotations

from typing import override

import click

COMMAND_HELP = {
    "artifacts list": "List managed artifacts and their recorded metadata.",
    "artifacts usage": "Summarize managed and unknown artifact storage usage.",
    "artifacts cache list": "List reusable synthesis-cache entries.",
    "artifacts verify": "Verify artifact sizes and digests against their sidecars.",
    "artifacts clean": "Plan or apply reversible cleanup of managed artifacts.",
    "artifacts trash list": "List quarantined cleanup entries available to restore.",
    "artifacts trash restore": "Restore one quarantined cleanup entry safely.",
    "artifacts trash purge": "Permanently delete selected quarantined entries.",
    "setup backends list": "Report configured speech backends and availability.",
    "setup backends capabilities": "Show the capabilities of one speech backend.",
    "project shards export": "Export deterministic build shards for distributed work.",
    "project shards verify": "Verify complete, non-overlapping build shard manifests.",
}

OPTION_HELP = {
    "apply_changes": "Delete the cache entries in the displayed cleanup plan.",
    "apply_plan": "Move the displayed cleanup candidates into quarantine.",
    "artifact": "Explain the plan node that owns this artifact path.",
    "backend": "Select a configured speech backend by name.",
    "chapter": "Select one chapter ID, comma list, or supported chapter range.",
    "count": "Split the plan into this many deterministic shards.",
    "deep": "Inspect local runtime and device readiness without loading a model.",
    "from_stage": "Start at this build stage after verifying prerequisites.",
    "keep_runs": "Protect this many recent successful build runs from cleanup.",
    "kind": "Limit artifacts to this artifact-kind value.",
    "max_age_days": "Select cache entries at least this many days old.",
    "max_bytes": "Reduce selected cache storage to at most this many bytes.",
    "no_progress": "Disable the interactive progress display on stderr.",
    "older_than": "Select artifacts older than this many days.",
    "out": "Write the generated audio to this path.",
    "out_dir": "Write generated files beneath this directory.",
    "output_format": "Select the generated audio container format.",
    "overwrite": "Replace an existing destination only after successful generation.",
    "profile": "Override the manifest's configured backend profile.",
    "profiles": "Render each named backend profile; the option may be repeated.",
    "reference_audio": "Use this authorized reference recording for voice cloning.",
    "sample_rate": "Request this output sample rate in hertz.",
    "target": "Select the named manifest build target.",
    "text": "Use this explicit text instead of selecting manuscript content.",
    "text_file": "Read UTF-8 text from this file, or use '-' for stdin.",
    "through_stage": "Stop after this build stage.",
    "voice": "Select the logical or backend voice name.",
    "yes": "Confirm an irreversible operation.",
}

OPTION_OVERRIDES = {
    ("audio batch", "backend"): "Select fake or chatterbox-local.",
    ("preview", "chapter"): "Preview one chapter by number, ID, or title.",
    (
        "audio compare",
        "chapter",
    ): "Compare voices on one chapter by number, ID, or title.",
    ("release diff", "target"): "Select the target within the supplied manifest.",
}

EXAMPLES = {
    "audio": "yakbox audio inspect chapter.wav",
    "artifacts": "yakbox artifacts verify",
    "build": "yakbox build --chapter 1-3",
    "plan": "yakbox plan --select changed",
    "preview": "yakbox preview --chapter 1 --play",
    "project": "yakbox project chapters",
    "queue": "yakbox queue add --manifest my-book/yakbox.toml",
    "release": "yakbox release publish --label 'First edition'",
    "repair": "yakbox repair locate chapter-one 01:10",
    "setup": "yakbox setup models whisper status",
}

_COMMAND_ORDER = {
    "audio": ("speak", "compare", "inspect", "verify", "clip", "join"),
    "project": ("chapters", "explain", "dialogue", "pronunciations"),
    "release": ("check", "publish", "list", "export", "assemble"),
    "setup": ("models", "runtime", "completion"),
}

_ADVANCED_BUILD_OPTIONS = {
    "cache_only",
    "from_stage",
    "keep_going",
    "media_jobs",
    "memory_aware",
    "no_progress",
    "no_resume",
    "profile",
    "refresh_from",
    "stage",
    "through_stage",
}


class BuildHelpCommand(click.Command):
    """Keep everyday selections separate from tuning and stage controls."""

    @override
    def format_options(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        standard = []
        advanced = []
        for parameter in self.get_params(ctx):
            if isinstance(parameter, click.Option) and (
                entry := parameter.get_help_record(ctx)
            ):
                (
                    advanced if parameter.name in _ADVANCED_BUILD_OPTIONS else standard
                ).append(entry)
        for title, entries in (
            ("Options", standard),
            ("Advanced build options", advanced),
        ):
            if entries:
                with formatter.section(title):
                    formatter.write_dl(entries)


class TaskGroup(click.Group):
    """List the most common commands first in each task group."""

    @override
    def list_commands(self, ctx: click.Context) -> list[str]:
        names = super().list_commands(ctx)
        order = _COMMAND_ORDER.get(self.name or "", ())
        return [name for name in order if name in names] + [
            name for name in names if name not in order
        ]


def configure_cli_help(root: click.Command) -> None:
    """Apply central help and default-display policy to every visible command."""

    def visit(command: click.Command, path: tuple[str, ...]) -> None:
        command_path = " ".join(path)
        if example := EXAMPLES.get(command_path):
            command.epilog = f"Example · {example}"
        command.help = command.help or COMMAND_HELP.get(command_path)
        for parameter in command.params:
            if not isinstance(parameter, click.Option) or parameter.hidden:
                continue
            if not parameter.help:
                parameter.help = OPTION_OVERRIDES.get(
                    (command_path, parameter.name),
                    OPTION_HELP.get(parameter.name),
                )
            default = parameter.default
            if type(default).__name__ != "Sentinel" and default not in (
                None,
                False,
                (),
            ):
                parameter.show_default = True
        if isinstance(command, click.Group):
            for name, child in command.commands.items():
                if not child.hidden:
                    visit(child, (*path, name))

    visit(root, ())
