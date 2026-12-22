from __future__ import annotations

from collections.abc import Callable

import pytest
from jsonschema import Draft202012Validator, ValidationError
from tests.schema_helpers import validate_contract

from yakbox.audiobook.build_queue import BuildQueue
from yakbox.contracts import runtime_metadata
from yakbox.schemas import load_schema, schema_names


def test_all_packaged_schemas_are_valid_draft_2020_12() -> None:
    names = schema_names()
    assert names
    for name in names:
        schema = load_schema(name)
        Draft202012Validator.check_schema(schema)
        assert schema["$id"] == (f"https://yakbox.dev/schemas/{name}-v1.schema.json")


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.pop("exit_code"),
        lambda value: value.pop("data"),
        lambda value: value.update(error={"code": "failure", "message": "bad"}),
        lambda value: value.update(unexpected=True),
        lambda value: value.update(**{"$schema": "https://example.invalid/schema"}),
        lambda value: value.update(exit_code=1),
    ],
)
def test_cli_output_schema_rejects_contract_violations(
    mutation: Callable[[dict[str, object]], object],
) -> None:
    value: dict[str, object] = {
        "$schema": "https://yakbox.dev/schemas/cli-output-v1.schema.json",
        "schema_version": 1,
        "yakbox_version": "0.1.0",
        "timestamp": "2026-07-31T00:00:00+00:00",
        "command": "plan",
        "status": "ok",
        "exit_code": 0,
        "data": {},
    }
    mutation(value)

    with pytest.raises(ValidationError):
        validate_contract("cli-output", value)


def test_cli_error_shape_requires_stable_code_and_message() -> None:
    value = {
        "$schema": "https://yakbox.dev/schemas/cli-output-v1.schema.json",
        "schema_version": 1,
        "yakbox_version": "0.1.0",
        "timestamp": "2026-07-31T00:00:00+00:00",
        "command": "build",
        "status": "error",
        "exit_code": 1,
        "error": {"anything": 42},
    }

    with pytest.raises(ValidationError):
        validate_contract("cli-output", value)


@pytest.mark.parametrize(
    "data",
    [{}, {"shell": "unknown", "script": "script"}, {"shell": "zsh", "script": ""}],
)
def test_completion_schema_rejects_invalid_payloads(data: dict[str, object]) -> None:
    value = {
        "$schema": "https://yakbox.dev/schemas/cli-output-v1.schema.json",
        "schema_version": 1,
        "yakbox_version": "0.2.2",
        "timestamp": "2026-10-14T00:00:00+00:00",
        "command": "setup completion",
        "status": "ok",
        "exit_code": 0,
        "data": data,
    }
    with pytest.raises(ValidationError):
        validate_contract("cli-output", value)


def test_declared_payload_schema_checks_timestamps_inside_cli_output() -> None:
    data = {**BuildQueue().to_dict(), "timestamp": "2026-12-06T12:34:56Z"}
    envelope = {
        **runtime_metadata("cli-output"),
        "command": "queue list",
        "status": "ok",
        "exit_code": 0,
        "data": data,
    }
    validate_contract("cli-output", envelope)
    data["timestamp"] = "yesterday"
    with pytest.raises(ValidationError, match="date-time"):
        validate_contract("cli-output", envelope)


def test_model_source_url_must_be_a_well_formed_uri() -> None:
    model = {
        **runtime_metadata("chatterbox-model"),
        "variant": "original",
        "repository": "org/model",
        "revision": "a" * 40,
        "license": "MIT",
        "source_url": "https://huggingface.co/org/model",
        "fingerprint": "b" * 64,
        "files": [{"path": "model.safetensors", "size": 1, "sha256": "c" * 64}],
    }
    validate_contract("chatterbox-model", model)
    model["source_url"] = "https://huggingface.co/org/bad path"
    with pytest.raises(ValidationError, match="uri"):
        validate_contract("chatterbox-model", model)


def test_narration_review_schema_rejects_transcripts_and_invalid_counts() -> None:
    item: dict[str, object] = {
        "id": "a" * 24,
        "start_seconds": 1.5,
        "protected": True,
        "gap_ms": None,
        "words_per_minute": None,
        "flags": ["possible_omission"],
        "differences": {"missing": 1, "extra": 0, "changed": 0},
    }
    review = {
        "reviewed": 1,
        "cached": 0,
        "selected": 0,
        "differences": 1,
        "passages": [item],
    }
    value = {
        **runtime_metadata("cli-output"),
        "command": "project direct",
        "exit_code": 0,
        "status": "ok",
        "data": {"review": review, "reference_review": review},
    }
    validate_contract("cli-output", value)
    item["transcript"] = "private"
    with pytest.raises(ValidationError):
        validate_contract("cli-output", value)
    del item["transcript"]
    review["selected"] = -1
    with pytest.raises(ValidationError):
        validate_contract("cli-output", value)
