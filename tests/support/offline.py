import pytest


@pytest.fixture(autouse=True)
def isolate_offline_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    config = tmp_path_factory.getbasetemp() / "unused-config.toml"
    monkeypatch.setenv("YAKBOX_CONFIG", str(config))
    monkeypatch.delenv("YAKBOX_BACKEND", raising=False)
