from pathlib import Path

import pytest

from yakbox.errors import ValidationError
from yakbox.textutils import BatchRow, read_batch_rows, validate_batch_rows


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_txt_uses_nonempty_trimmed_lines(tmp_path: Path) -> None:
    path = _write(tmp_path, "script.txt", "\ufeff First line \n\nSecond line\n")

    assert read_batch_rows(path) == (
        BatchRow(index=1, text="First line"),
        BatchRow(index=3, text="Second line"),
    )


def test_csv_reads_supported_per_row_fields(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "script.csv",
        "text,id,voice_uuid,title,output\n"
        "Hello,opening,voice-1,Opening,opening.wav\n"
        "World,,,,\n",
    )

    assert read_batch_rows(path) == (
        BatchRow(
            index=2,
            text="Hello",
            row_id="opening",
            voice_uuid="voice-1",
            title="Opening",
            output="opening.wav",
        ),
        BatchRow(index=3, text="World"),
    )


def test_csv_rejects_unknown_headers(tmp_path: Path) -> None:
    path = _write(tmp_path, "script.csv", "text,speaker\nHello,Narrator\n")

    with pytest.raises(ValidationError, match="Unknown CSV columns: speaker"):
        read_batch_rows(path)


def test_csv_marks_extra_columns_as_a_row_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "script.csv", "text\nHello,unexpected\n")

    assert read_batch_rows(path) == (
        BatchRow(index=2, text="", validation_error="extra columns"),
    )


def test_yaml_reads_fields_and_preserves_row_local_errors(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "script.yaml",
        "- text: ' Hello '\n"
        "  id: opening\n"
        "  voice_uuid: voice-1\n"
        "  title: Opening\n"
        "  output: opening.mp3\n"
        "- [not, a, mapping]\n"
        "- text: World\n"
        "  speaker: Narrator\n",
    )

    rows = read_batch_rows(path)

    assert rows[0] == BatchRow(
        index=1,
        text="Hello",
        row_id="opening",
        voice_uuid="voice-1",
        title="Opening",
        output="opening.mp3",
    )
    assert rows[1].validation_error == "record must be a mapping"
    assert rows[2].validation_error == "unknown keys: speaker"


def test_yaml_stream_accepts_one_mapping_per_document(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "script.yml",
        "---\ntext: First\nid: one\n---\ntext: Second\nid: two\n",
    )

    assert read_batch_rows(path) == (
        BatchRow(index=1, text="First", row_id="one"),
        BatchRow(index=2, text="Second", row_id="two"),
    )


def test_malformed_yaml_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path, "script.yaml", "text: hello\n - Private manuscript line\n  :"
    )

    with pytest.raises(
        ValidationError, match=r"Invalid YAML batch input at line \d+"
    ) as exc:
        read_batch_rows(path)
    assert "Private manuscript line" not in str(exc.value)


@pytest.mark.parametrize("name", ["script.jsonl", "script"])
def test_unsupported_batch_extension_is_rejected(tmp_path: Path, name: str) -> None:
    path = _write(tmp_path, name, "Hello")

    with pytest.raises(
        ValidationError,
        match=r"Batch input must use \.txt, \.csv, \.yaml, or \.yml",
    ):
        read_batch_rows(path)


def test_csv_rejects_duplicate_headers(tmp_path: Path) -> None:
    path = _write(tmp_path, "batch.csv", "text,text\nfirst,second\n")
    with pytest.raises(ValidationError, match="duplicate headers"):
        read_batch_rows(path)


def test_csv_rejects_unterminated_quoted_records(tmp_path: Path) -> None:
    path = _write(tmp_path, "batch.csv", 'text\n"unfinished\n')
    with pytest.raises(ValidationError, match="Cannot read batch input"):
        read_batch_rows(path)


@pytest.mark.parametrize(
    "content, field",
    [
        ("text: null\n", "text"),
        ("text: [hello]\n", "text"),
        ("text: hello\nvoice_uuid: true\n", "voice_uuid"),
    ],
)
def test_yaml_marks_nonstring_fields_invalid(
    tmp_path: Path, content: str, field: str
) -> None:
    path = _write(tmp_path, "batch.yaml", content)
    assert read_batch_rows(path) == (
        BatchRow(index=1, text="", validation_error=f"{field} must be a string"),
    )


@pytest.mark.parametrize(
    "rows,message",
    [((), "no speech records"), ((BatchRow(3, ""),), "record 3")],
)
def test_empty_batch_records_fail_validation(
    rows: tuple[BatchRow, ...], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_batch_rows(rows)
