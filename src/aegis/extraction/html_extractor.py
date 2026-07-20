"""HTML legal-structure extractor (R2.2).

Parses an HTML legal document into the ``Act > Part > Section > Subsection >
Clause`` hierarchy, emitting :class:`StructuredNode`s with exact character
offsets into a single canonical normalized buffer. This path **never** applies
PDF extraction methods (R2.2): it consumes HTML markup directly and reduces it
to ordered :class:`Segment`s, which :mod:`aegis.extraction.structure` then turns
into the legal hierarchy.

The parser is the Python standard library :class:`html.parser.HTMLParser`, so
the extractor has **no** third-party dependency and is importable/testable
without BeautifulSoup or lxml installed. Block-level elements (headings,
paragraphs, list items, table rows) become segment boundaries; ``<script>`` and
``<style>`` content is dropped; the document ``<title>`` (or the first heading)
becomes the document title.
"""

from __future__ import annotations

from html import unescape
from html.parser import HTMLParser

from aegis.models.document import StructuredDocument
from aegis.models.enums import DocFormat
from aegis.models.provenance import TemporalMetadata
from aegis.extraction.structure import (
    ExtractionResult,
    Segment,
    build_extraction_result,
    build_structured_document,
    normalize_whitespace,
)

__all__ = ["extract_html", "extract_html_document", "HtmlExtractor"]


# Block-level tags whose boundaries break the text stream into separate segments.
_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "li",
        "tr",
        "br",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "footer",
        "blockquote",
        "pre",
        "table",
        "ul",
        "ol",
    }
)

# Heading tags carry a structural hint so a heading with no legal pattern still
# resolves to a section header (see structure.HEADER_LABELS).
_HEADING_TAGS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

# Tags whose text content must be discarded entirely.
_SKIP_TAGS: frozenset[str] = frozenset({"script", "style", "head", "noscript"})

# Cells are separated by a space rather than a hard block break so a table row
# stays on one line.
_CELL_TAGS: frozenset[str] = frozenset({"td", "th"})


class _LegalHtmlParser(HTMLParser):
    """Collects ordered text segments and the document title from HTML markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.segments: list[Segment] = []
        self.title: str | None = None
        self._buf: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        # Structural label for the current open block (e.g. a heading).
        self._label: str | None = None

    # -- segment buffering ------------------------------------------------- #

    def _flush(self) -> None:
        text = normalize_whitespace("".join(self._buf))
        if text:
            self.segments.append(Segment(text=text, label=self._label))
        self._buf.clear()
        self._label = None

    # -- HTMLParser hooks -------------------------------------------------- #

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in _CELL_TAGS:
            self._buf.append(" ")
            return
        if tag in _BLOCK_TAGS:
            self._flush()
            if tag in _HEADING_TAGS:
                self._label = "section_header"

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        # Self-closing <br/> still breaks the text stream.
        if tag.lower() == "br":
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
            title = normalize_whitespace("".join(self._title_parts))
            if title:
                self.title = title
            self._title_parts.clear()
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        self._buf.append(data)

    def close(self) -> None:  # type: ignore[override]
        super().close()
        self._flush()


def _decode(html: str | bytes) -> str:
    """Decode HTML bytes to text, tolerating unknown/mixed encodings."""
    if isinstance(html, bytes):
        # Strip a UTF-8/UTF-16 BOM if present, then decode leniently.
        stripped = html.lstrip(b"\xef\xbb\xbf")
        return stripped.decode("utf-8", errors="replace")
    return html


def extract_html(
    html: str | bytes,
    *,
    language: str = "en",
    title: str | None = None,
) -> ExtractionResult:
    """Extract an :class:`ExtractionResult` from HTML markup (R2.2, R2.5, R2.6).

    The HTML is reduced to ordered text segments by a standard-library parser
    (no PDF methods, R2.2), then assembled into the legal hierarchy with exact
    offsets into a single canonical buffer. ``title`` overrides the detected
    document title when supplied.
    """
    parser = _LegalHtmlParser()
    parser.feed(_decode(html))
    parser.close()

    resolved_title = title or parser.title
    if not resolved_title and parser.segments:
        # Fall back to the first heading-labeled segment, else the first segment.
        heading = next(
            (s for s in parser.segments if s.label == "section_header"),
            parser.segments[0],
        )
        resolved_title = unescape(heading.text)

    return build_extraction_result(
        title=resolved_title,
        segments=parser.segments,
        language=language,
        doc_format=DocFormat.HTML,
    )


def extract_html_document(
    html: str | bytes,
    *,
    document_id: str,
    jurisdiction: str,
    source_url: str,
    sha256: str,
    temporal: TemporalMetadata,
    language: str = "en",
    title: str | None = None,
) -> StructuredDocument:
    """Extract HTML directly into a persisted :class:`StructuredDocument` (R2.2)."""
    result = extract_html(html, language=language, title=title)
    return build_structured_document(
        result,
        document_id=document_id,
        jurisdiction=jurisdiction,
        source_url=source_url,
        sha256=sha256,
        temporal=temporal,
        title=title,
    )


class HtmlExtractor:
    """Object adapter implementing the design's ``HtmlExtractor`` protocol (R2.2)."""

    def __init__(self, *, language: str = "en") -> None:
        self._language = language

    def parse(self, html: str | bytes):
        """Return the legal-hierarchy :class:`StructuredNode`s for ``html``."""
        return extract_html(html, language=self._language).structure
