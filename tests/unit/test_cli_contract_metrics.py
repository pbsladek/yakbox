from __future__ import annotations

from pathlib import Path

import click

from yakbox.cli import main

ROOT = Path(__file__).parents[2]

EXPECTED_LEAF_COMMANDS = {
    "artifacts cache clean",
    "artifacts cache inspect",
    "artifacts cache list",
    "artifacts cache why-miss",
    "artifacts clean",
    "artifacts inspect",
    "artifacts list",
    "artifacts trash list",
    "artifacts trash purge",
    "artifacts trash restore",
    "artifacts usage",
    "artifacts verify",
    "audio analysis calibrate",
    "audio analysis inspect-joins",
    "audio analysis inspect-phonemes",
    "audio analysis qualify-voices",
    "audio analysis reinspect",
    "audio analysis transcribe",
    "audio analysis verify-manuscript",
    "audio batch",
    "audio clip",
    "audio compare",
    "audio convert",
    "audio inspect",
    "audio join",
    "audio short-review approve",
    "audio short-review list",
    "audio short-review play",
    "audio short-review reject",
    "audio short-test",
    "audio speak",
    "audio verify",
    "build",
    "check",
    "doctor",
    "init",
    "plan",
    "preview",
    "project chapters",
    "project dialogue preview",
    "project dialogue routes check",
    "project dialogue routes suggest",
    "project direct",
    "project explain",
    "project migrate manifest",
    "project pronunciations audit",
    "project shards export",
    "project shards verify",
    "project tts-markdown",
    "queue add",
    "queue list",
    "queue pause",
    "queue resume",
    "queue run",
    "release assemble",
    "release check",
    "release diff",
    "release export",
    "release list",
    "release publish",
    "release transcripts",
    "repair approve",
    "repair batch approve",
    "repair batch begin",
    "repair batch finalize",
    "repair batch generate",
    "repair cache why-miss",
    "repair generate",
    "repair locate",
    "repair plan",
    "setup backends capabilities",
    "setup backends list",
    "setup completion",
    "setup models chatterbox record",
    "setup models chatterbox status",
    "setup models chatterbox verify",
    "setup models phonemes install",
    "setup models phonemes status",
    "setup models whisper install",
    "setup models whisper path",
    "setup models whisper status",
    "setup models whisper verify",
    "setup runtime install",
    "setup runtime start",
    "setup runtime status",
    "setup runtime stop",
    "setup runtime verify",
    "status",
    "wait",
}


def _all_commands() -> tuple[tuple[str, click.Command], ...]:
    commands: list[tuple[str, click.Command]] = []

    def visit(command: click.Command, path: tuple[str, ...]) -> None:
        commands.append((" ".join(path), command))
        if isinstance(command, click.Group):
            for name, child in command.commands.items():
                if not child.hidden:
                    visit(child, (*path, name))

    visit(main, ())
    return tuple(commands)


def _commands() -> tuple[tuple[str, click.Command], ...]:
    return tuple(
        (path, command)
        for path, command in _all_commands()
        if not isinstance(command, click.Group)
    )


def test_public_command_tree_is_an_explicit_contract() -> None:
    assert {path for path, _command in _commands()} == EXPECTED_LEAF_COMMANDS


def test_every_public_command_and_option_has_semantic_help() -> None:
    missing_commands = [
        path or "<root>" for path, command in _all_commands() if not command.help
    ]
    missing_options = [
        f"{path} --{parameter.name.replace('_', '-')}"
        for path, command in _all_commands()
        for parameter in command.params
        if isinstance(parameter, click.Option)
        and not parameter.hidden
        and not parameter.help
    ]

    assert missing_commands == []
    assert missing_options == []


def test_every_meaningful_option_default_is_visible() -> None:
    hidden_defaults = [
        f"{path} --{parameter.name.replace('_', '-')}"
        for path, command in _all_commands()
        for parameter in command.params
        if isinstance(parameter, click.Option)
        and not parameter.hidden
        and type(parameter.default).__name__ != "Sentinel"
        and parameter.default not in (None, False, ())
        and not parameter.show_default
    ]

    assert hidden_defaults == []


def test_cli_module_size_and_hosted_policy_do_not_regress() -> None:
    source = (ROOT / "src" / "yakbox" / "cli.py").read_text(encoding="utf-8")
    production = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "src" / "yakbox").rglob("*.py")
    )

    assert len(source.splitlines()) <= 3_000
    assert ".resemble_api_key" not in production
