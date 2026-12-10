"""Output and error handling owned by one registered Click command tree."""

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from typing import Literal, NoReturn, Protocol

import click

type OutputStatus = Literal["ok", "partial_failure", "aborted"]


class Emit(Protocol):
    def __call__(
        self,
        value: dict[str, object],
        message: str,
        *,
        status: OutputStatus = "ok",
        exit_code: int = 0,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class CommandCallbacks:
    emit: Emit
    fail: Callable[[Exception], NoReturn]

    def register(self, group: click.Group, *commands: click.Command) -> None:
        for template in commands:
            command = _copy_command(template)
            command.context_settings["obj"] = self
            group.add_command(command)


def callbacks() -> CommandCallbacks:
    result = click.get_current_context().find_object(CommandCallbacks)
    if result is None:
        raise RuntimeError("CLI command has no registered callbacks")
    return result


def _copy_command(template: click.Command) -> click.Command:
    # Help and completion mutate parameters after command registration.
    command = copy(template)
    command.params = [copy(parameter) for parameter in template.params]
    command.context_settings = dict(template.context_settings)
    if isinstance(command, click.Group):
        command.commands = {
            name: _copy_command(child) for name, child in command.commands.items()
        }
    return command
