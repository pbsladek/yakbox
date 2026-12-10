import json
from typing import Any, cast

from click.testing import CliRunner

from tests.schema_helpers import validate_contract
from yakbox.cli import main


def invoke_json(*args: str, expect: int = 0) -> dict[str, Any]:
    result = CliRunner().invoke(main, ["--json", *args])
    assert result.exit_code == expect, (args, result.output, result.exception)
    assert not result.stderr, result.stderr
    payload = json.loads(result.stdout)
    validate_contract("cli-output", payload)
    assert payload["exit_code"] == result.exit_code
    return cast(dict[str, Any], payload.get("error", payload.get("data")))
