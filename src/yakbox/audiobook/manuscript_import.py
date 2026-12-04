"""Convert EPUB and Word manuscripts to editable Markdown."""

from __future__ import annotations

import hashlib
import posixpath
import re
from collections.abc import Iterator
from dataclasses import dataclass
from html.entities import html5
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from yakbox.errors import ValidationError

IMPORT_FORMATS = frozenset({".epub", ".docx"})
_MAX_XML_BYTES = 16 * 1024 * 1024
_MAX_BOOK_XML_BYTES = 128 * 1024 * 1024
_DTD_LITERAL = """(?:"[^"<>]*"|'[^'<>]*')"""
_HTML_DOCTYPE = re.compile(
    rf"<!doctype\s+html(?:\s+(?:system\s+{_DTD_LITERAL}|"
    rf"public\s+{_DTD_LITERAL}\s+{_DTD_LITERAL}))?\s*>",
    re.IGNORECASE,
)
_HTML_ENTITY = re.compile(r"&([a-zA-Z][a-zA-Z0-9]+);")
_XML_ENTITIES = frozenset({"amp", "apos", "gt", "lt", "quot"})
_WHITESPACE = re.compile(r"\s+")
_MARKDOWN_PUNCTUATION = re.compile(r"([\\`*_{}\[\]<>#+.!|~])")
_EPUB_TEXT_BLOCKS = frozenset(
    {"p", "li", "dt", "dd", "blockquote", "figcaption", "h3", "h4", "h5", "h6"}
)
_EPUB_CONTAINERS = frozenset(
    {
        "article",
        "aside",
        "body",
        "div",
        "figure",
        "footer",
        "header",
        "main",
        "section",
        "ol",
        "ul",
        "dl",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "td",
        "th",
    }
)
_EPUB_HEADINGS = frozenset({"h1", "h2"})
_NON_SPEECH_ELEMENTS = frozenset({"nav", "script", "style", "svg", "math"})


@dataclass(frozen=True, slots=True)
class ImportedManuscript:
    """Editable prose and optional book credits recovered from a document."""

    markdown: bytes
    title: str | None
    author: str | None
    language: str | None


@dataclass(frozen=True, slots=True)
class _Block:
    text: str
    anchor: str | None = None


@dataclass(slots=True)
class _BookArchive:
    zip_file: ZipFile
    remaining: int = _MAX_BOOK_XML_BYTES

    def xml(self, name: str, *, required: bool = True) -> ET.Element:
        try:
            entry = self.zip_file.getinfo(name)
        except KeyError as error:
            if not required:
                return ET.Element("empty")
            raise ValidationError(f"Manuscript is missing {name}") from error
        if entry.file_size > min(_MAX_XML_BYTES, self.remaining):
            raise ValidationError("Manuscript XML exceeds the supported size")
        self.remaining -= entry.file_size
        data = self.zip_file.read(entry)
        text = data.decode(
            "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        )
        if Path(name).suffix.casefold() in {".xhtml", ".html", ".htm"}:
            text = _HTML_DOCTYPE.sub("", text)
            text = _HTML_ENTITY.sub(_replace_html_entity, text)
        if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
            raise ValidationError(
                "Manuscript XML contains an unsupported document type"
            )
        return ET.fromstring(text)  # noqa: S314 - DTDs and entity declarations are rejected above.


def _replace_html_entity(match: re.Match[str]) -> str:
    if match[1] in _XML_ENTITIES:
        return match[0]
    characters = html5.get(f"{match[1]};")
    if characters is None:
        return match[0]
    return "".join(f"&#{ord(character)};" for character in characters)


def import_manuscript(path: Path) -> ImportedManuscript:
    """Read recognized book parts without extracting or fetching archive members."""
    try:
        with ZipFile(path) as zip_file:
            names = zip_file.namelist()
            if len(names) != len(set(names)):
                raise ValidationError("Manuscript archive contains duplicate entries")
            archive = _BookArchive(zip_file)
            if path.suffix.casefold() == ".epub":
                return _from_epub(archive, path)
            return _from_docx(archive, path)
    except (
        BadZipFile,
        ET.ParseError,
        UnicodeError,
        RuntimeError,
        OSError,
        ValueError,
    ) as error:
        raise ValidationError(f"Cannot read manuscript archive: {path.name}") from error


def _from_epub(archive: _BookArchive, path: Path) -> ImportedManuscript:
    container = archive.xml("META-INF/container.xml")
    rootfile = next(_elements(container, "rootfile"), None)
    if rootfile is None or not (package_name := rootfile.get("full-path")):
        raise ValidationError("EPUB has no package document")
    package = archive.xml(_archive_member("", package_name))
    metadata = next(_elements(package, "metadata"), package)
    title = _field(metadata, "title")
    documents = _epub_documents(package, package_name)
    blocks = [
        block
        for member in documents
        for block in _epub_blocks(archive.xml(member), member)
    ]
    return ImportedManuscript(
        _markdown(path, blocks),
        title,
        _field(metadata, "creator"),
        _field(metadata, "language"),
    )


def _epub_documents(package: ET.Element, package_name: str) -> tuple[str, ...]:
    manifest = next(_elements(package, "manifest"), ET.Element("empty"))
    items = {
        item.get("id"): item.get("href")
        for item in _elements(manifest, "item")
        if item.get("media-type") in {"application/xhtml+xml", "text/html"}
        and "nav" not in item.get("properties", "").split()
    }
    spine = next(_elements(package, "spine"), ET.Element("empty"))
    result = tuple(
        _archive_member(posixpath.dirname(package_name), href)
        for item in _elements(spine, "itemref")
        if item.get("linear") != "no" and (href := items.get(item.get("idref")))
    )
    if not result:
        raise ValidationError("EPUB has no readable chapter documents")
    return result


def _archive_member(base: str, value: str) -> str:
    reference = urlsplit(value)
    path = unquote(reference.path)
    member = posixpath.normpath(posixpath.join(base, path))
    if (
        reference.scheme
        or reference.netloc
        or not path
        or member in {".", ".."}
        or member.startswith(("/", "../"))
        or "\\" in member
    ):
        raise ValidationError("EPUB contains a path outside its archive")
    return member


def _epub_blocks(document: ET.Element, member: str) -> list[_Block]:
    body = next(_elements(document, "body"), document)
    blocks = list(_read_html_blocks(body, member))
    if blocks and blocks[0].anchor is None:
        title = _field(document, "title") or Path(member).stem.replace("-", " ")
        blocks.insert(0, _Block(title, f"{member}:start"))
    return blocks


def _read_html_blocks(node: ET.Element, member: str) -> list[_Block]:
    result: list[_Block] = []
    headings = 0
    for content, heading in _html_content(node):
        text = _clean_text(content)
        if not text:
            continue
        if heading is not None:
            headings += 1
            result.append(_Block(text, f"{member}:{heading.get('id') or headings}"))
        else:
            result.append(_Block(text))
    return result


def _html_text(node: ET.Element) -> str:
    parts = [node.text or ""]
    for child in node:
        tag = _local(child.tag)
        if tag == "br":
            parts.append(" ")
        elif tag not in _NON_SPEECH_ELEMENTS:
            text = _html_text(child)
            parts.append(
                f" {text} " if tag in _EPUB_TEXT_BLOCKS | _EPUB_CONTAINERS else text
            )
        parts.append(child.tail or "")
    return "".join(parts)


def _html_content(node: ET.Element) -> Iterator[tuple[str, ET.Element | None]]:
    inline = [node.text or ""]
    for child in node:
        tag = _local(child.tag)
        if tag in _EPUB_TEXT_BLOCKS | _EPUB_HEADINGS | _EPUB_CONTAINERS:
            yield "".join(inline), None
            inline.clear()
            if tag in _EPUB_CONTAINERS:
                yield from _html_content(child)
            else:
                yield _html_text(child), child if tag in _EPUB_HEADINGS else None
        elif tag == "br":
            inline.append(" ")
        elif tag not in _NON_SPEECH_ELEMENTS:
            inline.append(_html_text(child))
        inline.append(child.tail or "")
    yield "".join(inline), None


def _from_docx(archive: _BookArchive, path: Path) -> ImportedManuscript:
    document = archive.xml("word/document.xml")
    metadata = archive.xml("docProps/core.xml", required=False)
    styles = archive.xml("word/styles.xml", required=False)
    heading_styles = _heading_styles(styles)
    title = _field(metadata, "title")
    blocks = _docx_blocks(document, heading_styles)
    if blocks and blocks[0].anchor is None:
        blocks.insert(0, _Block(title or path.stem, "opening"))
    return ImportedManuscript(
        _markdown(path, blocks),
        title,
        _field(metadata, "creator"),
        _field(metadata, "language"),
    )


def _heading_styles(styles: ET.Element) -> set[str]:
    result = {"heading1", "heading2", "chaptertitle"}
    bases: dict[str, str] = {}
    for style in _elements(styles, "style"):
        identity = _attr(style, "styleId").casefold()
        name = next(_elements(style, "name"), None)
        base = next(_elements(style, "basedOn"), None)
        outline = _chapter_outline(style)
        if outline is True or (
            outline is None
            and name is not None
            and _is_heading_style(_attr(name, "val"))
        ):
            result.add(identity)
        elif outline is False:
            result.discard(identity)
        elif base is not None:
            bases[identity] = _attr(base, "val").casefold()
    resolved = result.copy()
    for identity in bases:
        current = identity
        seen = set()
        while current in bases and current not in resolved and current not in seen:
            seen.add(current)
            current = bases[current]
        if current in result:
            result.update(seen)
        resolved.update(seen)
    return result


def _is_heading_style(value: str) -> bool:
    return value.casefold().replace(" ", "") in {"heading1", "heading2", "chaptertitle"}


def _chapter_outline(paragraph: ET.Element) -> bool | None:
    value = next(_elements(paragraph, "outlineLvl"), None)
    return None if value is None else _attr(value, "val") in {"0", "1"}


def _docx_blocks(document: ET.Element, heading_styles: set[str]) -> list[_Block]:
    result: list[_Block] = []
    headings = 0
    for paragraph in _elements(document, "p"):
        text = _clean_text("".join(_docx_text(paragraph)))
        if not text:
            continue
        style = next(_elements(paragraph, "pStyle"), None)
        style_id = _attr(style, "val").casefold() if style is not None else ""
        outline = _chapter_outline(paragraph)
        if outline is True or (outline is None and style_id in heading_styles):
            headings += 1
            result.append(_Block(text, _attr(paragraph, "paraId") or str(headings)))
        else:
            result.append(_Block(text))
    return result


def _docx_text(paragraph: ET.Element) -> list[str]:
    return [
        item.text or "" if _local(item.tag) == "t" else " "
        for item in paragraph.iter()
        if _local(item.tag) in {"t", "br", "tab", "cr"}
    ]


def _markdown(path: Path, blocks: list[_Block]) -> bytes:
    if not blocks:
        raise ValidationError("Manuscript contains no readable prose")
    chunks = []
    used: set[str] = set()
    for block in blocks:
        text = _MARKDOWN_PUNCTUATION.sub(r"\\\1", block.text)
        if block.anchor is not None:
            anchor = f"{path.stem.casefold()}:{block.anchor}"
            identity = hashlib.sha256(anchor.encode()).hexdigest()[:20]
            if identity in used:
                raise ValidationError("Manuscript contains duplicate chapter anchors")
            used.add(identity)
            text = f"# {text} {{#import-{identity}}}"
        chunks.append(text)
    return ("\n\n".join(chunks) + "\n").encode()


def _local(value: str) -> str:
    return value.rsplit("}", 1)[-1]


def _elements(node: ET.Element, name: str) -> Iterator[ET.Element]:
    return (element for element in node.iter() if _local(element.tag) == name)


def _attr(node: ET.Element, name: str) -> str:
    return next(
        (value for key, value in node.attrib.items() if _local(key) == name), ""
    )


def _field(node: ET.Element, name: str) -> str | None:
    value = next(_elements(node, name), None)
    return _clean_text("".join(value.itertext())) or None if value is not None else None


def _clean_text(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()
