"""Reusable Click option families for cross-command policy consistency."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path

import click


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
                default="wav",
                help="Select the generated audio container format.",
            )(decorated)
        return click.option(
            "--overwrite",
            is_flag=True,
            help="Replace an existing destination after successful generation.",
        )(decorated)

    return decorate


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
