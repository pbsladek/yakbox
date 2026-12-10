from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import pytest_asyncio
from tests.support.offline import isolate_offline_config

from yakbox.audiobook import build_audiobook, load_manifest
from yakbox.audiobook.journal import OUTPUT_LOCK_NAME

__all__ = ["isolate_offline_config"]


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def _built_outputs(
    book_template: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    workspace = tmp_path_factory.mktemp("built-book")
    shutil.copytree(book_template, workspace, dirs_exist_ok=True)
    manifest = load_manifest(workspace / "yakbox.toml")
    result = await build_audiobook(manifest)
    assert result.status == "complete"
    return manifest.target("default").output_root


@pytest.fixture
def built_book_workspace(book_workspace: Path, _built_outputs: Path) -> Path:
    """Independent, real media and sidecars, with a fresh run history and cache."""
    manifest = load_manifest(book_workspace / "yakbox.toml")
    shutil.copytree(
        _built_outputs,
        manifest.target("default").output_root,
        ignore=shutil.ignore_patterns(OUTPUT_LOCK_NAME),
    )
    return book_workspace
