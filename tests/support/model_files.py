"""Model snapshots and registry records for offline tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

from yakbox import __version__
from yakbox.speech.model_registry import (
    ModelFileRecord,
    ModelRecord,
    ModelRegistry,
    ModelRegistryData,
    PackageRecord,
)

REVISION_A = "a" * 40
REVISION_B = "b" * 40
SHA_A = "a" * 64


def snapshot_files(root: Path, variant: str = "original") -> Path:
    root.mkdir(parents=True)
    names = {
        "original": (
            "ve.safetensors",
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "tokenizer.json",
            "conds.pt",
        ),
        "turbo": (
            "ve.safetensors",
            "t3_turbo_v1.safetensors",
            "s3gen_meanflow.safetensors",
            "tokenizer_config.json",
        ),
        "mlx-turbo": (
            "config.json",
            "weights.safetensors",
            "conds.safetensors",
            "tokenizer_config.json",
            "s3tokenizer/model.safetensors",
        ),
    }[variant]
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(
            b'{"model_type":"chatterbox_turbo"}'
            if name == "config.json"
            else b"{}"
            if name.endswith(".json")
            else b"model fixture"
        )
    return root


def make_package() -> PackageRecord:
    return PackageRecord(
        name="yakbox",
        version=__version__,
        license="MIT",
        source_url="https://example.invalid/yakbox",
        source_revision=REVISION_A,
        wheel_sha256=SHA_A,
        sdist_sha256="",
        source_verified=True,
        has_ci=True,
        has_tests=True,
        has_security_policy=True,
        signed_releases=True,
        trusted_publishing=True,
    )


def make_model_record(path: str, data: bytes) -> ModelRecord:
    return ModelRecord(
        engine="whisper",
        backend_package="yakbox",
        converted_repository="example/converted",
        converted_revision=REVISION_A,
        upstream_repository="example/upstream",
        upstream_revision=REVISION_B,
        license="MIT",
        source_url="https://example.invalid/upstream",
        converted_url="https://example.invalid/converted",
        conversion_source="https://example.invalid/converter",
        conversion_tool="test-converter",
        conversion_tool_version="1",
        conversion_recipe_fingerprint=SHA_A,
        precision="bf16",
        conversion_verified=True,
        total_size_bytes=len(data),
        files=(
            ModelFileRecord(
                path=path,
                size_bytes=len(data),
                digest_kind="sha256",
                digest=hashlib.sha256(data).hexdigest(),
            ),
        ),
    )


def make_model_registry(root: Path, path: str, data: bytes) -> ModelRegistry:
    return ModelRegistry(
        root,
        data=ModelRegistryData(
            1, "en", "2026-08-13", (make_package(),), (make_model_record(path, data),)
        ),
    )


def model_path(root: Path) -> Path:
    return root / "whisper" / REVISION_A
