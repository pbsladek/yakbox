"""Run the published tiny-book quickstart with the installed wheel."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def run_quickstart(workspace: Path) -> Path:
    guide = Path(__file__).resolve().parents[1] / "docs/getting-started.md"
    section = guide.read_text(encoding="utf-8").split("## Build a tiny book\n", 1)[1]
    block = re.search(
        r"^```console\n(.+?)\n```$", section.split("\n## ", 1)[0], re.M | re.S
    )
    assert block is not None, "Tiny-book quickstart has no console block"
    executable = Path(sys.executable).with_name("yakbox")
    environment = {
        "PATH": os.environ["PATH"],
        "YAKBOX_CONFIG": str(workspace / "config.toml"),
        "PYTHONNOUSERSITE": "1",
    }
    directory = workspace
    for line in block[1].splitlines():
        match shlex.split(line):
            case ["cd", relative]:
                directory = (directory / relative).resolve()
                assert directory.is_relative_to(workspace) and directory.is_dir()
            case ["yakbox", *arguments]:
                subprocess.run(  # noqa: S603 - installed CLI with documented arguments
                    [executable, *arguments],
                    cwd=directory,
                    env=environment,
                    check=True,
                    timeout=90,
                )
            case []:
                continue
            case _:
                raise AssertionError(f"Unsupported quickstart command: {line}")
    return directory


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="yakbox-quickstart-") as temporary:
        project = run_quickstart(Path(temporary).resolve())
        output = project / "build/yakbox"
        (manifest,) = (output / "release").glob("*/release.json")
        release = json.loads(manifest.read_bytes())
        (chapter,) = release["chapters"]
        assert chapter["title"] == "Chapter One"
        for group, extension in (("master_wavs", "wav"), ("delivery_mp3s", "mp3")):
            (artifact,) = release[group]
            path = output / artifact["path"]
            assert path.resolve().is_relative_to(manifest.parent)
            assert path.name == f"{chapter['id']}.{extension}"
            assert path.stat().st_size > 0
            assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]


if __name__ == "__main__":
    main()
