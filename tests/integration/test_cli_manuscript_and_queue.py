from __future__ import annotations

import json
import tomllib
import wave
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from zipfile import ZipFile

import pytest
from tests.schema_helpers import validate_contract
from tests.support.cli import invoke_json

from yakbox.audiobook import backend, build, build_queue
from yakbox.audiobook.backend import BuildSpeechSession
from yakbox.audiobook.build import (
    BuildProgressCallback,
    BuildResult,
    PreparedBuild,
    execute_prepared,
)
from yakbox.errors import BuildError
from yakbox.speech import SpeechArtifact, TextToSpeechService
from yakbox.speech.services import FakeSpeechService


def _archive(path: Path, entries: dict[str, str]) -> None:
    with ZipFile(path, "w") as archive:
        for name, entry in entries.items():
            archive.writestr(name, entry)


def _epub(path: Path) -> None:
    _archive(
        path,
        {
            "mimetype": "application/epub+zip",
            "META-INF/container.xml": (
                '<container><rootfiles><rootfile full-path="book/index.opf"/>'
                "</rootfiles></container>"
            ),
            "book/index.opf": """
            <package xmlns="http://www.idpf.org/2007/opf"
                xmlns:dc="http://purl.org/dc/elements/1.1/">
              <metadata>
                <dc:title>The Train</dc:title>
                <dc:creator>Ada Vale</dc:creator>
                <dc:language>en-GB</dc:language>
              </metadata>
              <manifest>
                <item id="toc" href="toc.xhtml"
                  media-type="application/xhtml+xml" properties="nav"/>
                <item id="first" href="one.xhtml" media-type="application/xhtml+xml"/>
                <item id="second" href="two.xhtml" media-type="application/xhtml+xml"/>
              </manifest>
              <spine>
                <itemref idref="toc"/><itemref idref="second"/><itemref idref="first"/>
              </spine>
            </package>
        """,
            "book/two.xhtml": (
                '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
                '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
                "<html><head><title>Opening</title></head><body>"
                '<h1 id="start">Opening</h1>'
                "<p>One&nbsp;<em>fine</em> morning.</p></body></html>"
            ),
            "book/one.xhtml": (
                '<html><body><h1 id="finish">Arrival</h1>'
                "<p>The train arrived.</p></body></html>"
            ),
        },
    )


def _docx(path: Path) -> None:
    _archive(
        path,
        {
            "docProps/core.xml": """
            <cp:coreProperties xmlns:cp="urn:core" xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:title>The Train</dc:title>
              <dc:creator>Ada Vale</dc:creator>
              <dc:language>en-GB</dc:language>
            </cp:coreProperties>
        """,
            "word/styles.xml": (
                '<w:styles xmlns:w="urn:word"><w:style w:styleId="BookHeading">'
                '<w:name w:val="heading 1"/></w:style></w:styles>'
            ),
            "word/document.xml": """
            <w:document xmlns:w="urn:word" xmlns:w14="urn:word2010"><w:body>
              <w:p w14:paraId="AF01">
                <w:pPr><w:pStyle w:val="BookHeading"/></w:pPr>
                <w:r><w:t>Opening</w:t></w:r>
              </w:p>
              <w:p>
                <w:r><w:t xml:space="preserve">One </w:t></w:r>
                <w:r><w:t>fine morning.</w:t></w:r>
              </w:p>
              <w:p w14:paraId="AF02">
                <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
                <w:r><w:t>Arrival</w:t></w:r>
              </w:p>
              <w:p><w:r><w:t>The train arrived.</w:t></w:r></w:p>
            </w:body></w:document>
        """,
        },
    )


@pytest.mark.parametrize("kind", ["epub", "docx"])
def test_init_imports_editable_chapters_and_book_metadata(
    tmp_path: Path, kind: str
) -> None:
    manuscript = tmp_path / f"train.{kind}"
    (_epub if kind == "epub" else _docx)(manuscript)
    created = invoke_json(
        "init", "--demo", str(tmp_path / "book"), "--source", str(manuscript)
    )
    manifest = Path(created["manifest"])
    book = tomllib.loads(manifest.read_text())["book"]
    assert (book["title"], book["author"], book["language"]) == (
        "The Train",
        "Ada Vale",
        "en-GB",
    )
    editable = Path(created["source"])
    assert editable.suffix == ".md"
    assert "One fine morning" in editable.read_text().replace("\\.", ".")
    initial = invoke_json("project", "chapters", "--manifest", str(manifest))[
        "chapters"
    ]
    assert [chapter["title"] for chapter in initial] == ["Opening", "Arrival"]
    editable.write_text(editable.read_text().replace("# Opening ", "# New Opening "))
    renamed = invoke_json("project", "chapters", "--manifest", str(manifest))[
        "chapters"
    ]
    assert renamed[0]["title"] == "New Opening"
    assert [chapter["id"] for chapter in initial] == [
        chapter["id"] for chapter in renamed
    ]
    invoke_json("build", "--manifest", str(manifest), "--through", "synthesize")


def test_init_rejects_external_epub_entities_before_writing(tmp_path: Path) -> None:
    manuscript = tmp_path / "unsafe.epub"
    _archive(
        manuscript,
        {
            "META-INF/container.xml": (
                '<!DOCTYPE root [<!ENTITY example SYSTEM "file:///private-secret">]>'
                "<root>&example;</root>"
            ),
        },
    )
    destination = tmp_path / "book"
    failure = invoke_json(
        "init", "--demo", str(destination), "--source", str(manuscript), expect=1
    )
    assert "unsupported document type" in failure["message"]
    assert not destination.exists()


def test_persistent_queue_pauses_after_chapter_and_continues_from_disk(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = book_workspace / "source/book.md"
    source.write_text(
        "# One {#one}\n\nOpening words.\n\n# Two {#two}\n\nMiddle words.\n\n"
        "# Three {#three}\n\nClosing words.\n"
    )
    queue = book_workspace / "queue.json"
    manifest = book_workspace / "yakbox.toml"
    args = ("queue", "--file", str(queue))
    invoke_json(*args, "add", "--manifest", str(manifest))
    other = invoke_json("init", "--demo", str(book_workspace / "next"))
    invoke_json(*args, "add", "--manifest", other["manifest"], "--chapter", "1")
    execute = PreparedBuild.execute_locked
    observed: list[str] = []
    opens = 0

    @asynccontextmanager
    async def open_backend(
        *_args: object, **_kwargs: object
    ) -> AsyncGenerator[TextToSpeechService]:
        nonlocal opens
        opens += 1
        yield FakeSpeechService()

    monkeypatch.setattr(backend, "open_speech_backend", open_backend)

    async def pause_after_one(
        prepared: PreparedBuild,
        *,
        dry_run: bool,
        resume: bool,
        progress: BuildProgressCallback | None,
        shared_speech: BuildSpeechSession | None = None,
        retain_speech: bool = False,
    ) -> BuildResult:
        result = await execute(
            prepared,
            dry_run=dry_run,
            resume=resume,
            progress=progress,
            shared_speech=shared_speech,
            retain_speech=retain_speech,
        )
        observed.append(prepared.nodes[0].chapter_id)
        if len(observed) == 1:
            with pytest.raises(BuildError, match="lock"):
                await execute_prepared(
                    prepared, dry_run=False, resume=False, progress=None
                )
            build_queue.pause_queue(queue)
        return result

    monkeypatch.setattr(PreparedBuild, "execute_locked", pause_after_one)
    first = invoke_json(*args, "run")
    validate_contract("audiobook-build-queue", json.loads(queue.read_bytes()))
    assert first["paused"] and first["jobs"][0]["completed_chapters"] == ["one"]
    assert first["jobs"][1]["status"] == "queued"
    assert observed == ["one"]
    assert opens == 1
    invoke_json(*args, "resume")
    final = invoke_json(*args, "run")
    assert not final["paused"]
    assert [job["status"] for job in final["jobs"]] == ["complete", "complete"]
    assert final["jobs"][0]["completed_chapters"] == ["one", "two", "three"]
    assert observed == ["one", "two", "three", "0001-chapter-one"]
    assert opens == 3
    assert (book_workspace / "build/yakbox/release/mp3/two.mp3").is_file()


def test_epub_import_keeps_container_text_and_line_breaks(tmp_path: Path) -> None:
    manuscript = tmp_path / "book.epub"
    _epub(manuscript)
    with ZipFile(manuscript) as source:
        entries = {name: source.read(name).decode() for name in source.namelist()}
    entries["book/two.xhtml"] = (
        "<html><body><h1>Opening</h1><div>Prose in a <em>container</em>.</div>"
        "<p>First line.<br/>Second line.</p>Text after the paragraph.</body></html>"
    )
    _archive(manuscript, entries)
    result = invoke_json(
        "init", "--demo", str(tmp_path / "book"), "--source", str(manuscript)
    )
    text = Path(result["source"]).read_text().replace(r"\.", ".")
    assert "Prose in a container." in text
    assert "First line. Second line." in text
    assert "Text after the paragraph." in text


def test_docx_import_preserves_inherited_heading_styles(tmp_path: Path) -> None:
    manuscript = tmp_path / "book.docx"
    _docx(manuscript)
    with ZipFile(manuscript) as source:
        entries = {name: source.read(name).decode() for name in source.namelist()}
    entries["word/styles.xml"] = """
<w:styles xmlns:w="urn:word">
  <w:style w:styleId="BookHeading">
    <w:name w:val="Chapter Opening"/><w:basedOn w:val="FirstLevel"/>
  </w:style>
  <w:style w:styleId="FirstLevel"><w:basedOn w:val="Heading1"/></w:style>
</w:styles>
"""
    entries["word/document.xml"] = entries["word/document.xml"].replace(
        'w:val="Heading1"', 'w:val="BookHeading"'
    )
    _archive(manuscript, entries)
    result = invoke_json(
        "init", "--demo", str(tmp_path / "book"), "--source", str(manuscript)
    )
    titles = invoke_json("project", "chapters", "--manifest", result["manifest"])[
        "chapters"
    ]
    assert [chapter["title"] for chapter in titles] == ["Opening", "Arrival"]


def test_queue_checks_the_storage_budget_for_all_pending_chapters(
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    (book_workspace / "source/book.md").write_text(
        "\n\n".join(
            f"# Chapter {index}\n\n<!-- yakbox:audio:cue name=intro -->\n\nSome words."
            for index in range(3)
        )
    )
    manifest.write_text(
        manifest.read_text().replace(
            "mastering = true", "mastering = true\nstorage_budget_bytes = 1600000"
        )
        + '\n[audio_cues.intro]\npath = "intro.wav"\n'
    )
    with wave.open(str(book_workspace / "intro.wav"), "wb") as intro:
        intro.setparams((1, 2, 16_000, 80_000, "NONE", ""))
        intro.writeframes(bytes(160_000))
    args = ("queue", "--file", str(book_workspace / "queue.json"))
    invoke_json(*args, "add", "--manifest", str(manifest))

    assert "target storage budget" in invoke_json(*args, "run", expect=1)["message"]
    [job] = invoke_json(*args, "list")["jobs"]
    assert job["status"] == "failed"
    assert not job["completed_chapters"]
    assert not (book_workspace / "build/yakbox/raw").exists()


def test_queue_indexes_history_once_per_job(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    manifest.write_text(
        manifest.read_text().replace(
            "m4b = true", 'm4b = true\nthrough_stage = "synthesize"'
        )
    )
    chapters = 12
    (book_workspace / "source/book.md").write_text(
        "\n\n".join(
            f"# Chapter {index} {{#chapter-{index}}}\n\nChapter {index} opens."
            for index in range(chapters)
        )
    )
    reads = 0
    read_json = build._load_json_object

    def count_reads(path: Path, description: str) -> dict[str, object]:
        nonlocal reads
        reads += 1
        return read_json(path, description)

    monkeypatch.setattr(build, "_load_json_object", count_reads)
    args = ("queue", "--file", str(book_workspace / "queue.json"))
    invoke_json(*args, "add", "--manifest", str(manifest))
    [first] = invoke_json(*args, "run")["jobs"]
    assert len(first["completed_chapters"]) == chapters
    assert reads == 0

    invoke_json(*args, "add", "--manifest", str(manifest))
    _, second = invoke_json(*args, "run")["jobs"]
    assert len(second["completed_chapters"]) == chapters
    assert 0 < reads <= chapters * 3


def test_queue_history_index_finds_a_failed_chapters_run(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = book_workspace / "yakbox.toml"
    args = ("queue", "--file", str(book_workspace / "queue.json"))

    async def fail_synthesis(*_args: object, **_kwargs: object) -> SpeechArtifact:
        raise BuildError("injected failure")

    invoke_json(*args, "add", "--manifest", str(manifest))
    with monkeypatch.context() as patched:
        patched.setattr(FakeSpeechService, "synthesize_to_file", fail_synthesis)
        invoke_json(*args, "run", expect=1)
    [attempt] = (book_workspace / ".yakbox/runs").iterdir()

    invoke_json(*args, "resume")
    [job] = invoke_json(*args, "run")["jobs"]
    assert job["status"] == "complete"
    assert list(attempt.parent.iterdir()) == [attempt]
    assert json.loads((attempt / "run.json").read_bytes())["resumed"] is True


def test_pause_refuses_to_overwrite_an_invalid_checkpoint(book_workspace: Path) -> None:
    path = book_workspace / "queue.json"
    args = ("queue", "--file", str(path))
    invoke_json(*args, "add", "--manifest", str(book_workspace / "yakbox.toml"))
    checkpoint = json.loads(path.read_bytes())
    checkpoint["jobs"][0]["completed_chapters"] = ["first", "first"]
    damaged = json.dumps(checkpoint).encode()
    path.write_bytes(damaged)
    error = invoke_json(*args, "pause", expect=1)
    assert error["code"] == "validation_error"
    assert path.read_bytes() == damaged
