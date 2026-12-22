from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest
from click.testing import CliRunner
from packaging.requirements import Requirement

from yakbox.audiobook.manifest import load_manifest
from yakbox.cli import main


@pytest.mark.parametrize(
    "arguments",
    [
        ("--help",),
        ("init", "--help"),
        ("plan", "--help"),
        ("audio", "compare", "--help"),
        ("build", "--help"),
        ("release", "check", "--help"),
        ("artifacts", "clean", "--help"),
        ("artifacts", "trash", "restore", "--help"),
        ("doctor", "--help"),
    ],
)
def test_documented_command_surfaces_have_configuration_free_help(
    arguments: tuple[str, ...],
) -> None:
    result = CliRunner().invoke(main, list(arguments))
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output


def test_documentation_links_resolve() -> None:
    root = Path(__file__).parents[2]
    guides = [
        root / "README.md",
        *sorted((root / "docs").glob("*.md")),
        *sorted((root / "examples").rglob("README.md")),
    ]
    for guide in guides:
        for link in re.findall(
            r"\[[^]]+]\(([^)]+)\)", guide.read_text(encoding="utf-8")
        ):
            if link.startswith(("https://", "http://", "#")):
                continue
            path = link.partition("#")[0]
            assert (guide.parent / path).exists(), f"{guide.relative_to(root)}: {link}"


@pytest.mark.parametrize(
    "path", ["README.md", "docs/getting-started.md", "docs/installing-and-releasing.md"]
)
def test_installation_pins_match_the_version_and_are_updated_by_release_please(
    path: str,
) -> None:
    root = Path(__file__).parents[2]
    config = json.loads((root / "release-please-config.json").read_text())
    assert path in config["packages"]["."]["extra-files"]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    blocks = re.findall(
        r"x-release-please-start-version -->(.*?)<!-- x-release-please-end",
        (root / path).read_text(),
        re.DOTALL,
    )
    assert blocks
    for block in blocks:
        for install in block.split("uv tool install ")[1:]:
            if "yakbox[local" in install:
                assert (
                    "--overrides constraints/chatterbox-security-overrides.txt"
                    in install
                )
                assert "--excludes constraints/chatterbox-excludes.txt" in install
        versions = re.findall(r"\d+\.\d+\.\d+", block)
        assert versions and set(versions) == {version}
        for line in block.splitlines():
            # The updater matches once per line and reads wheel tags as prereleases.
            assert len(re.findall(r"\d+\.\d+\.\d+", line)) <= 1
            assert re.search(r"\d+\.\d+\.\d+-", line) is None


def test_example_index_links_resolve() -> None:
    root = Path(__file__).parents[2]
    index = root / "examples" / "README.md"
    links = re.findall(r"\[[^]]+]\(([^)]+\.md)\)", index.read_text(encoding="utf-8"))

    assert len(links) == 6
    assert all((index.parent / link).is_file() for link in links)


def test_every_packaged_example_validates_and_plans_every_target() -> None:
    root = Path(__file__).parents[2]
    manifests = tuple(sorted((root / "examples").glob("*/yakbox.toml")))
    runner = CliRunner()

    assert len(manifests) == 6
    for manifest_path in manifests:
        validated = runner.invoke(main, ["check", "--manifest", str(manifest_path)])
        assert validated.exit_code == 0, f"{manifest_path}: {validated.output}"
        loaded = load_manifest(manifest_path)
        for target in loaded.targets:
            planned = runner.invoke(
                main,
                ["plan", "--manifest", str(manifest_path), "--target", target.name],
            )
            assert planned.exit_code == 0, (
                f"{manifest_path} target {target.name}: {planned.output}"
            )
            assert "Plan for" in planned.output


def test_actions_are_commit_pinned_and_release_attests_artifacts() -> None:
    root = Path(__file__).parents[2]
    workflows = (
        *sorted((root / ".github" / "workflows").glob("*.yml")),
        *sorted((root / ".github" / "actions").rglob("action.yml")),
    )
    assert workflows
    for workflow in workflows:
        content = workflow.read_text(encoding="utf-8")
        actions = re.findall(r"uses:\s+[^@\s]+@([^\s#]+)", content)
        assert actions, workflow
        assert all(re.fullmatch(r"[0-9a-f]{40}", revision) for revision in actions), (
            workflow
        )

    release = (root / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert release.count("actions/attest@") == 2
    assert "yakbox.release_workflow preflight" in release
    assert "sbom-path: release-metadata/yakbox.cdx.json" in release
    assert "yakbox-worker-whisper.cdx.json" in (
        root / "src" / "yakbox" / "release_preflight.py"
    ).read_text(encoding="utf-8")
    assert "attestations: write" in release
    assert "id-token: write" in release


def test_ci_installs_ffmpeg_on_every_supported_runner_and_allows_only_local_ipc() -> (
    None
):
    root = Path(__file__).parents[2]
    workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    project = (root / "pyproject.toml").read_text(encoding="utf-8")

    for runner in ("Linux", "macOS"):
        assert f"runner.os == '{runner}'" in workflow
    assert "windows-latest" not in workflow
    assert "choco install" not in workflow
    assert 'python: "3.12"' not in workflow
    assert 'python: "3.13"' not in workflow
    for path in (root / ".github" / "workflows").glob("*.yml"):
        content = path.read_text(encoding="utf-8")
        assert 'python-version: "3.12"' not in content
        assert 'python-version: "3.13"' not in content
    assert "--disable-socket" not in project
    assert "localhost,127.0.0.0/8,::1/128" in project
    assert "--allow-unix-socket" in project


def test_local_audio_install_excludes_the_unused_gradio_stack() -> None:
    root = Path(__file__).parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    locked = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    names = {package["name"] for package in locked["package"]}

    assert "chatterbox-tts" in names
    assert names.isdisjoint({"gradio", "orjson", "brotli", "starlette"})
    assert project["tool"]["uv"]["exclude-dependencies"] == ["gradio"]
    exclusions = root / "constraints" / "chatterbox-excludes.txt"
    assert exclusions.read_text(encoding="utf-8").splitlines() == ["gradio"]


def test_local_extra_and_distributed_security_overrides_stay_aligned() -> None:
    root = Path(__file__).parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = {
        "cryptography",
        "diffusers",
        "filelock",
        "numpy",
        "onnx",
        "pillow",
        "safetensors",
        "setuptools",
        "torch",
        "torchaudio",
        "transformers",
        "urllib3",
    }
    local = {
        Requirement(value).name
        for value in project["project"]["optional-dependencies"]["local"]
    }
    configured = {
        Requirement(value).name: Requirement(value)
        for value in project["tool"]["uv"]["override-dependencies"]
    }
    override_lines = (
        (root / "constraints" / "chatterbox-security-overrides.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    distributed_requirements = {
        Requirement(line).name: Requirement(line)
        for line in override_lines
        if line and not line.startswith("#")
    }
    locked = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in locked["package"]}

    assert expected - {"cryptography", "filelock", "urllib3"} <= local
    assert configured.keys() == expected
    assert distributed_requirements.keys() == expected
    for name, requirement in distributed_requirements.items():
        package = packages[name]
        if name == "pillow":
            url = package["source"]["url"]
            digest = package["sdist"]["hash"].removeprefix("sha256:")
            assert re.fullmatch(r"[0-9a-f]{64}", digest)
            assert configured[name].url == requirement.url == f"{url}#sha256={digest}"
        else:
            assert str(requirement.specifier) == f"=={package['version']}"


@pytest.mark.parametrize(
    ("project_path", "requirements"),
    [
        (
            ".",
            (
                "docutils>=0.23.1",
                "filelock>=4.2.1",
                "pillow>13.0.0",
                "transformers>=5.25.0",
                "setuptools>=84.1.0",
                "virtualenv>=21.14.9",
            ),
        ),
        (
            "src/yakbox/runtimes/whisper",
            ("filelock>=4.2.1", "setuptools>=84.1.0"),
        ),
        ("src/yakbox/runtimes/parakeet", ("filelock>=4.2.1",)),
        ("src/yakbox/runtimes/qwen", ("filelock>=4.2.1", "transformers>=5.25.0")),
    ],
)
def test_lockfiles_include_dependabot_security_fixes(
    project_path: str, requirements: tuple[str, ...]
) -> None:
    root = Path(__file__).parents[2]
    locked = tomllib.loads(
        (root / project_path / "uv.lock").read_text(encoding="utf-8")
    )
    versions = {package["name"]: package["version"] for package in locked["package"]}

    for value in requirements:
        requirement = Requirement(value)
        assert versions[requirement.name] in requirement.specifier


def test_live_workflow_and_canaries_are_explicitly_bounded() -> None:
    root = Path(__file__).parents[2]
    workflow = (root / ".github" / "workflows" / "live-canary.yml").read_text(
        encoding="utf-8"
    )
    local = (root / "tests" / "live" / "test_local_chatterbox_live.py").read_text(
        encoding="utf-8"
    )
    local_e2e = (root / "tests" / "live" / "test_local_chatterbox_e2e.py").read_text(
        encoding="utf-8"
    )

    assert "workflow_dispatch:" in workflow
    assert "schedule:" not in workflow
    assert 'text="Hi."' in local
    assert "threads_per_process=1" in local
    assert 'YAKBOX_RUN_LOCAL_E2E") != "1"' in local_e2e
    assert "YAKBOX_NARRATION_REVIEW" in local_e2e
    assert (root / "tests" / "live" / "test_narration_review.py").is_file()
    assert "local_e2e:" in workflow
    assert "Upload narration QA package" in workflow
    assert "self-hosted" in workflow
