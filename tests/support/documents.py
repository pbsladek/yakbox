"""Edit a single field in a saved test artifact, including nested array items."""

import json
from pathlib import Path


def change_json_field(path: Path, field: str, value: object) -> None:
    document = json.loads(path.read_bytes())
    parent = document
    *parents, key = field.split(".")
    for part in parents:
        parent = parent[int(part) if isinstance(parent, list) else part]
    parent[int(key) if isinstance(parent, list) else key] = value
    path.write_text(json.dumps(document), encoding="utf-8")
