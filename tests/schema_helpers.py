from __future__ import annotations

import re
from functools import cache

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.protocols import Validator

from yakbox.contracts import SCHEMA_BASE
from yakbox.schemas import load_schema


@cache
def _validator(name: str, version: int = 1) -> Validator:
    return Draft202012Validator(
        load_schema(name, version=version),
        format_checker=FormatChecker(),
    )


def validate_contract(name: str, value: object) -> None:
    _validator(name).validate(value)
    if name == "cli-output" and isinstance(value, dict):
        data = value.get("data")
        if isinstance(data, dict) and "$schema" in data:
            match = re.fullmatch(
                rf"{re.escape(SCHEMA_BASE)}/([a-z0-9-]+)-v([1-9][0-9]*)\.schema\.json",
                data["$schema"],
            )
            assert match, f"Unrecognized CLI payload schema: {data['$schema']}"
            _validator(match[1], int(match[2])).validate(data)
