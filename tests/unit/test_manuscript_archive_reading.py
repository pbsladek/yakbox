from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest

import yakbox.audiobook.manuscript_import as manuscripts
from yakbox.errors import ValidationError


def _epub(
    path: Path,
    *,
    package: str | None = None,
    chapter: str = "<p>One.</p>",
    container: str = '<rootfile full-path="book.opf"/>',
) -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr("META-INF/container.xml", container)
        archive.writestr(
            "book.opf",
            package
            if package is not None
            else (
                '<package><manifest><item id="s" href="first-chapter.xhtml" '
                'media-type="text/html"/></manifest><spine><itemref idref="s"/>'
                "</spine></package>"
            ),
        )
        archive.writestr("first-chapter.xhtml", chapter)


def test_headingless_epub_recovers_title_and_inline_line_breaks(tmp_path: Path) -> None:
    path = tmp_path / "book.epub"
    _epub(path, chapter="<html><body>Jack &amp; Jill<br/>ran uphill.</body></html>")
    rendered = manuscripts.import_manuscript(path)
    assert rendered.markdown.startswith(b"# first chapter {#import-")
    assert rendered.markdown.endswith(b"Jack & Jill ran uphill\\.\n")


@pytest.mark.parametrize(
    ("container", "package", "chapter", "error"),
    [
        ("<container/>", None, "", "no package document"),
        ('<rootfile full-path="missing.opf"/>', None, "", "is missing"),
        ('<rootfile full-path="/book.opf"/>', None, "", "outside its archive"),
        (
            '<rootfile full-path="book.opf"/>',
            "<package/>",
            "",
            "no readable chapter documents",
        ),
        ('<rootfile full-path="book.opf"/>', None, "<body/>", "no readable prose"),
        (
            '<rootfile full-path="book.opf"/>',
            None,
            "<body><p>&unknown;</p></body>",
            "Cannot read manuscript archive",
        ),
        (
            '<rootfile full-path="book.opf"/>',
            None,
            '<body><h1 id="a">One</h1><h2 id="a">Two</h2></body>',
            "duplicate chapter anchors",
        ),
    ],
)
def test_import_rejects_incomplete_books(
    tmp_path: Path, container: str, package: str | None, chapter: str, error: str
) -> None:
    path = tmp_path / "book.epub"
    _epub(path, container=container, package=package, chapter=chapter)
    with pytest.raises(ValidationError, match=error):
        manuscripts.import_manuscript(path)


def test_import_checks_xml_budget_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "book.epub"
    _epub(path)
    monkeypatch.setattr(manuscripts, "_MAX_XML_BYTES", 4)
    with pytest.raises(ValidationError, match="exceeds the supported size"):
        manuscripts.import_manuscript(path)


def test_import_rejects_ambiguous_zip_members(tmp_path: Path) -> None:
    path = tmp_path / "book.epub"
    _epub(path)
    with (
        ZipFile(path, "a") as archive,
        pytest.warns(UserWarning, match="Duplicate name"),
    ):
        archive.writestr("book.opf", "<package/>")
    with pytest.raises(ValidationError, match="duplicate entries"):
        manuscripts.import_manuscript(path)


def test_docx_without_metadata_has_an_opening_and_ignores_empty_paragraphs(
    tmp_path: Path,
) -> None:
    path = tmp_path / "Draft.docx"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<document><p/><p><pStyle val="Heading1"/><t>Opening.</t></p></document>',
        )
        archive.writestr(
            "word/styles.xml",
            '<styles><style styleId="Heading1"><outlineLvl val="3"/></style></styles>',
        )
    book = manuscripts.import_manuscript(path)
    assert book.title is None and book.author is None
    assert book.markdown.startswith(b"# Draft {#import-")
    assert book.markdown.endswith(b"\n\nOpening\\.\n")
