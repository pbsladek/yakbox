from __future__ import annotations

import shutil
from pathlib import Path

import pytest

_SUITES = Path(__file__).parent
_OPT_IN_DIRS = {_SUITES / "live", _SUITES / "performance"}


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    # Explicit marker selections still discover every suite, including `-m live`.
    if (
        collection_path in _OPT_IN_DIRS
        and config.getoption("markexpr") == "not live and not performance"
    ):
        return True
    return None


@pytest.fixture(scope="session")
def book_template() -> Path:
    return _SUITES / "fixtures" / "tiny-book"


@pytest.fixture
def book_workspace(tmp_path: Path, book_template: Path) -> Path:
    return shutil.copytree(book_template, tmp_path, dirs_exist_ok=True)
