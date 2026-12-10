"""Reusable Click option families for cross-command policy consistency."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path

import click


def manifest_option[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Use the nearest project manifest unless the caller supplies a path."""
    return click.option(
        "--manifest",
        type=click.Path(path_type=Path, dir_okay=False),
        default="yakbox.toml",
        help="Use this manifest or discover yakbox.toml in parent directories.",
    )(function)


def text_file_option[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Add the shared UTF-8 file-or-stdin text source option."""
    return click.option(
        "--text-file",
        type=click.Path(path_type=Path),
        help="Read UTF-8 text from this file, or use '-' for stdin.",
    )(function)


def explicit_text_options[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Add explicit text and file options used by preview-style commands."""
    decorated = click.option(
        "--text",
        help="Use this explicit text instead of selecting manuscript content.",
    )(function)
    return text_file_option(decorated)


def audio_output_options[**P, R](
    default: str,
    *,
    include_format: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Create a shared atomic destination, format, and overwrite decorator."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        decorated = click.option(
            "--out",
            type=click.Path(path_type=Path),
            default=default,
            help="Write the generated audio to this path.",
        )(function)
        if include_format:
            decorated = click.option(
                "--format",
                "output_format",
                type=click.Choice(["wav", "mp3"]),
                help="Select the container. Defaults to the output extension or WAV.",
            )(decorated)
        return click.option(
            "--overwrite",
            is_flag=True,
            help="Replace an existing destination after successful generation.",
        )(decorated)

    return decorate


def resolve_audio_output(
    destination: Path,
    output_format: str | None,
    *,
    allowed: tuple[str, ...] = ("wav", "mp3"),
) -> tuple[Path, str]:
    """Resolve the output container before writing any audio."""
    suffix = destination.suffix.lower().lstrip(".")
    uses_default = (
        click.get_current_context().get_parameter_source("out")
        is click.core.ParameterSource.DEFAULT
    )
    if suffix and suffix not in allowed:
        raise click.BadParameter(
            f"Expected a {', '.join(allowed)} file", param_hint="--out"
        )
    if (
        output_format is not None
        and suffix
        and suffix != output_format
        and not uses_default
    ):
        raise click.BadParameter(
            "Output extension conflicts with --format", param_hint="--out"
        )
    selected = output_format or suffix or allowed[0]
    if uses_default and suffix != selected:
        destination = destination.with_suffix(f".{selected}")
    return destination, selected


def timestamp_seconds(value: str, *, parameter: str) -> float:
    """Read a finite audio timestamp in seconds or clock notation."""
    try:
        if ":" not in value:
            seconds = float(value)
        elif match := re.fullmatch(r"(?:(\d+):)?(\d+):([0-5]\d(?:\.\d+)?)", value):
            hours, minutes, remainder = match.groups()
            if hours is not None and re.fullmatch(r"[0-5][0-9]", minutes) is None:
                raise ValueError
            seconds = 3600 * int(hours or 0) + 60 * int(minutes) + float(remainder)
        else:
            raise ValueError
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    except ValueError, OverflowError:
        pass
    raise click.BadParameter(
        "Enter nonnegative seconds, MM:SS, or HH:MM:SS", param_hint=parameter
    )


def requests_json(command: click.Command, arguments: list[str]) -> bool:
    """Recognize the output flag even if Click stops at an earlier usage error."""
    remaining = iter(arguments)
    for argument in remaining:
        if argument == "--":
            break
        if argument == "--json":
            return True
        option_name, separator, _ = argument.partition("=")
        if option_name.startswith("-"):
            option = next(
                (
                    p
                    for p in command.params
                    if isinstance(p, click.Option) and option_name in p.opts
                ),
                None,
            )
            if option and not option.is_flag and not option.count:
                for _index in range(option.nargs - bool(separator)):
                    next(remaining, None)
        elif isinstance(command, click.Group):
            command = command.commands.get(argument, command)
    return False
