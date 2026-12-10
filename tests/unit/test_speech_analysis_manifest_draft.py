from __future__ import annotations

import json
import tomllib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from jsonschema import Draft202012Validator
from jsonschema import ValidationError as SchemaError
from tests.support.documents import change_json_field

from yakbox.errors import ValidationError
from yakbox.speech.analysis_manifest import (
    default_draft_speech_analysis_config,
    parse_draft_manifest_speech_analysis,
)

ROOT = Path(__file__).parents[2]
SCHEMA_PATH = ROOT / "src" / "yakbox" / "schemas" / "audiobook-manifest-v2.schema.json"


def _manifest() -> dict[str, object]:
    defaults = default_draft_speech_analysis_config()
    return {
        "schema_version": 2,
        "book": {"language": "en"},
        "speech_analysis": defaults.to_manifest_value(),
    }


def test_default_draft_round_trips_and_validates_its_schema() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    manifest = _manifest()

    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(manifest)
    parsed = parse_draft_manifest_speech_analysis(manifest)

    assert parsed == default_draft_speech_analysis_config()
    assert parsed.policy.language == "en"
    assert parsed.policy.baseline_recognizers == ("whisper", "parakeet")
    assert parsed.policy.escalation_recognizer == "qwen"
    assert parsed.policy.forced_aligner == "qwen-forced"


def test_draft_defaults_can_change_policy_without_changing_code() -> None:
    manifest = _manifest()
    speech = cast(dict[str, object], manifest["speech_analysis"])
    assert isinstance(speech, dict)
    engines = cast(dict[str, object], speech["engines"])
    assert isinstance(engines, dict)
    whisper = cast(dict[str, object], engines["whisper"])
    assert isinstance(whisper, dict)
    original = parse_draft_manifest_speech_analysis(manifest)
    whisper["timeout_seconds"] = 90
    cache = cast(dict[str, object], speech["cache"])
    cache["directory"] = "build/analysis-cache"

    changed = parse_draft_manifest_speech_analysis(manifest)

    assert changed.policy.engines[0].timeout_seconds == 90
    assert changed.cache_directory == "build/analysis-cache"
    assert changed.cache.version == 2
    assert changed.short_utterances.require_independent_crop_verification is True
    assert changed.fingerprint != original.fingerprint


def test_draft_rejects_model_substitution_and_unknown_fields() -> None:
    manifest = _manifest()
    replaced = deepcopy(manifest)
    speech = cast(dict[str, object], replaced["speech_analysis"])
    assert isinstance(speech, dict)
    engines = cast(dict[str, object], speech["engines"])
    assert isinstance(engines, dict)
    qwen = cast(dict[str, object], engines["qwen"])
    assert isinstance(qwen, dict)
    qwen["model"] = "unreviewed/remote-code-model"

    with pytest.raises(ValidationError, match="reviewed registry"):
        parse_draft_manifest_speech_analysis(replaced)

    unknown = deepcopy(manifest)
    unknown_speech = cast(dict[str, object], unknown["speech_analysis"])
    assert isinstance(unknown_speech, dict)
    unknown_speech["worker_command"] = "arbitrary-command"
    with pytest.raises(ValidationError, match="Unknown draft"):
        parse_draft_manifest_speech_analysis(unknown)


def test_draft_schema_rejects_non_strict_truth_table() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    manifest = _manifest()
    speech = cast(dict[str, object], manifest["speech_analysis"])
    assert isinstance(speech, dict)
    consensus = cast(dict[str, object], speech["consensus"])
    assert isinstance(consensus, dict)
    consensus["reject_unexpected_speech"] = False

    with pytest.raises(SchemaError):
        Draft202012Validator(schema).validate(manifest)
    with pytest.raises(ValidationError, match="Strict policy"):
        parse_draft_manifest_speech_analysis(manifest)


def test_internal_cutover_manifest_fixture_stays_parseable_and_schema_valid() -> None:
    manifest = tomllib.loads(
        (ROOT / "tests/fixtures/speech-analysis-manifest-v2.toml").read_text(
            encoding="utf-8"
        )
    )
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    Draft202012Validator(schema).validate(manifest)
    parsed = parse_draft_manifest_speech_analysis(manifest)

    assert parsed.cache.version == 2
    assert parsed.chapters.verification
    assert parsed.policy.always_escalate_repairs


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("model", "", "incomplete"),
        ("timeout_seconds", float("nan"), "timeout"),
        ("chunk_seconds", 0, "chunk"),
        ("overlap_seconds", -1, "overlap"),
        ("maximum_window_seconds", 0, "window"),
    ],
)
def test_engine_policy_rejects_unusable_decode_settings(
    field: str, value: object, message: str
) -> None:
    record = default_draft_speech_analysis_config().policy.engines[0]
    with pytest.raises(ValidationError, match=message):
        replace(record, **{field: value})


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("language", "fr", "English"),
        ("baseline_recognizers", ("whisper",), "two"),
        ("baseline_recognizers", ("whisper", "whisper"), "distinct"),
        ("escalation_recognizer", "unknown", "unknown"),
        ("one_word_required_recognizers", ("whisper",), "distinct"),
        ("missing_required_engine", "ignore", "missing"),
        ("valid_dissent", "ignore", "dissent"),
    ],
)
def test_strict_policy_rejects_incomplete_recognizer_authority(
    field: str, value: object, message: str
) -> None:
    record = default_draft_speech_analysis_config().policy
    with pytest.raises(ValidationError, match=message):
        replace(record, **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 1),
        ("book.language", "fr"),
        ("book", None),
        ("speech_analysis.preset", False),
        ("speech_analysis.preset", "permissive"),
        ("speech_analysis.baseline_recognizers", "whisper"),
        ("speech_analysis.baseline_recognizers", [None]),
        ("speech_analysis.baseline_recognizers", ["qwen"]),
        ("speech_analysis.escalation_recognizer", "whisper"),
        ("speech_analysis.always_escalate_clip_classes", ["unknown"]),
        ("speech_analysis.engines", {}),
        ("speech_analysis.engines.whisper.timeout_seconds", True),
        ("speech_analysis.engines.parakeet.overlap_seconds", 120),
        ("speech_analysis.consensus.missing_required_engine", "skip"),
        ("speech_analysis.consensus.one_word_required_recognizers", ["whisper"]),
        ("speech_analysis.cache.directory", "../other"),
        ("speech_analysis.cache.version", True),
        ("speech_analysis.cache.enabled", "yes"),
        ("speech_analysis.cache.legacy_evidence", "approved"),
        ("speech_analysis.short_utterances.maximum_words", 0),
        (
            "speech_analysis.short_utterances.require_independent_crop_verification",
            False,
        ),
        ("speech_analysis.joins.window_seconds", -1),
        ("speech_analysis.phonemes.revision", 42),
        ("speech_analysis.phonemes.backend", ""),
        ("speech_analysis.phonemes.minimum_confidence", 2),
        ("speech_analysis.repairs.candidates_per_round", 0),
        ("speech_analysis.releases.verify_decoded_delivery", False),
    ],
)
def test_draft_parser_enforces_typed_and_bounded_settings(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_manifest()))
    change_json_field(path, field, value)
    with pytest.raises(ValidationError):
        parse_draft_manifest_speech_analysis(json.loads(path.read_bytes()))
