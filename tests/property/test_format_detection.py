"""Property test for exclusive format detection and routing.

Feature: rdtii-aegis, Property 6

Property 6: Format detection and routing are exclusive.
*For any* supported document, format detection returns exactly one of
{HTML, NATIVE_PDF, SCANNED_PDF}, and an HTML document is routed only to the HTML
legal-structure parser with no PDF extraction method invoked.

**Validates: Requirements 2.1, 2.2**

The already-implemented ``detect_format`` / ``route_document`` / ``classify_pdf``
code path is exercised against arbitrary *supported* documents constructed to be
HTML, native PDF, or scanned PDF via each of the three detection signals (content
signature, declared MIME type, file-extension hint). Exclusivity is proven by
checking that (a) detection resolves to exactly one supported ``DocFormat``,
(b) routing invokes exactly one handler -- the one matching the detected format,
(c) an HTML document never reaches either PDF handler, and (d) a PDF is split
into exactly one of native xor scanned.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.extraction.format_detection import (
    HTML_MIME_TYPES,
    MIN_PAGE_TEXT_CHARS,
    NATIVE_TEXT_LAYER_RATIO,
    PDF_MIME_TYPES,
    DocumentInput,
    classify_pdf,
    detect_format,
    route_document,
)
from aegis.models.enums import DocFormat

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

_SUPPORTED = frozenset(
    {DocFormat.HTML, DocFormat.NATIVE_PDF, DocFormat.SCANNED_PDF}
)
_PDF_FORMATS = frozenset({DocFormat.NATIVE_PDF, DocFormat.SCANNED_PDF})

# Document identifiers: short, URL/path-safe tokens.
_DOC_ID = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=20
)

# Body/junk text deliberately excludes ``<`` and ``%`` so it can never
# accidentally introduce an HTML marker or the ``%PDF-`` magic signature; this
# keeps the *intended* detection signal the only one present in a given case.
_SAFE_TEXT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz .,;:", max_size=60)


def _make_extractor(pages: Sequence[str]) -> Callable[[bytes], list[str]]:
    """A page-text extractor that returns fixed ``pages`` regardless of content.

    This lets the text-layer ratio (native vs scanned) be controlled directly by
    the generated pages without any real PDF library.
    """
    fixed = tuple(pages)

    def _extract(_content: bytes) -> list[str]:
        return list(fixed)

    return _extract


@st.composite
def _pdf_pages(draw: st.DrawFn) -> list[str]:
    """Generate a non-empty page list mixing text-rich and image-only pages.

    A text-rich page carries at least ``MIN_PAGE_TEXT_CHARS`` non-whitespace
    characters; an image-only page carries fewer (empty, whitespace-only, or a
    short fragment), so the native/scanned split is fully determined.
    """
    n = draw(st.integers(min_value=1, max_value=6))
    pages: list[str] = []
    for _ in range(n):
        if draw(st.booleans()):  # text-rich page
            length = draw(
                st.integers(
                    min_value=MIN_PAGE_TEXT_CHARS,
                    max_value=MIN_PAGE_TEXT_CHARS + 40,
                )
            )
            pages.append("A" * length)
        else:  # image-only page (below the text-layer threshold)
            kind = draw(st.sampled_from(["empty", "whitespace", "short"]))
            if kind == "empty":
                pages.append("")
            elif kind == "whitespace":
                pages.append(" " * draw(st.integers(min_value=0, max_value=80)))
            else:
                pages.append(
                    "A" * draw(st.integers(min_value=0, max_value=MIN_PAGE_TEXT_CHARS - 1))
                )
    return pages


def _expected_pdf_format(pages: Sequence[str]) -> DocFormat:
    """Independently derive native vs scanned from the documented threshold."""
    with_text = sum(
        1 for page in pages if len("".join(page.split())) >= MIN_PAGE_TEXT_CHARS
    )
    ratio = with_text / len(pages)
    return (
        DocFormat.NATIVE_PDF
        if ratio >= NATIVE_TEXT_LAYER_RATIO
        else DocFormat.SCANNED_PDF
    )


@st.composite
def _html_documents(
    draw: st.DrawFn,
) -> tuple[DocumentInput, DocFormat, Callable[[bytes], list[str]]]:
    """Generate an HTML document carried by exactly one HTML signal."""
    doc_id = draw(_DOC_ID)
    body = draw(_SAFE_TEXT)
    signal = draw(st.sampled_from(["content", "mime", "extension"]))

    if signal == "content":
        marker = draw(
            st.sampled_from(["<!doctype html>", "<html>", "<head>", "<body>"])
        )
        content = f"{marker}{body}".encode()
        # MIME/extension may co-vary but must not contradict HTML.
        declared_mime = draw(st.sampled_from([None, "text/html"]))
        source = draw(st.sampled_from([None, "page.html", "page"]))
    elif signal == "mime":
        content = body.encode()  # no HTML marker, no PDF magic
        declared_mime = draw(st.sampled_from(sorted(HTML_MIME_TYPES)))
        source = draw(st.sampled_from([None, "page"]))
    else:  # extension
        content = body.encode()
        declared_mime = None
        source = draw(st.sampled_from(["page.html", "page.htm", "page.xhtml"]))

    doc = DocumentInput(
        document_id=doc_id,
        content=content,
        declared_mime=declared_mime,
        source=source,
    )
    return doc, DocFormat.HTML, _make_extractor([])


@st.composite
def _pdf_documents(
    draw: st.DrawFn,
) -> tuple[DocumentInput, DocFormat, Callable[[bytes], list[str]]]:
    """Generate a PDF document carried by exactly one PDF signal."""
    doc_id = draw(_DOC_ID)
    pages = draw(_pdf_pages())
    junk = draw(_SAFE_TEXT).encode()  # no HTML marker, no PDF magic
    signal = draw(st.sampled_from(["magic", "mime", "extension"]))

    if signal == "magic":
        content = b"%PDF-1.7\n" + junk
        declared_mime = draw(st.sampled_from([None, "application/pdf"]))
        source = draw(st.sampled_from([None, "doc.pdf", "doc"]))
    elif signal == "mime":
        content = junk
        declared_mime = draw(st.sampled_from(sorted(PDF_MIME_TYPES)))
        source = draw(st.sampled_from([None, "doc"]))
    else:  # extension
        content = junk
        declared_mime = None
        source = "doc.pdf"

    doc = DocumentInput(
        document_id=doc_id,
        content=content,
        declared_mime=declared_mime,
        source=source,
    )
    return doc, _expected_pdf_format(pages), _make_extractor(pages)


def _supported_documents() -> st.SearchStrategy[
    tuple[DocumentInput, DocFormat, Callable[[bytes], list[str]]]
]:
    """A supported document plus its expected format and page extractor."""
    return st.one_of(_html_documents(), _pdf_documents())


def _recording_handlers() -> tuple[dict[DocFormat, Callable[[DocumentInput], DocFormat]], list[DocFormat]]:
    """Handlers (one per format) that record which extractor was invoked."""
    invoked: list[DocFormat] = []

    def make(fmt: DocFormat) -> Callable[[DocumentInput], DocFormat]:
        def handler(_doc: DocumentInput, _fmt: DocFormat = fmt) -> DocFormat:
            invoked.append(_fmt)
            return _fmt

        return handler

    handlers = {fmt: make(fmt) for fmt in DocFormat}
    return handlers, invoked


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(case=_supported_documents())
def test_format_detection_and_routing_are_exclusive(
    case: tuple[DocumentInput, DocFormat, Callable[[bytes], list[str]]],
) -> None:
    """Detection yields one format and routing invokes exactly one extractor.

    Feature: rdtii-aegis, Property 6
    **Validates: Requirements 2.1, 2.2**
    """
    doc, expected, extractor = case

    # (a) Detection resolves to exactly one supported format (R2.1).
    detected = detect_format(doc, page_text_extractor=extractor)
    assert detected in _SUPPORTED
    assert detected == expected

    # (b) Routing dispatches to exactly one handler -- the matching one.
    handlers, invoked = _recording_handlers()
    result = route_document(doc, handlers, page_text_extractor=extractor)
    assert invoked == [detected]
    assert result == detected

    # (c) An HTML document reaches only the HTML parser; no PDF path runs (R2.2).
    if detected == DocFormat.HTML:
        assert DocFormat.NATIVE_PDF not in invoked
        assert DocFormat.SCANNED_PDF not in invoked

    # (d) A PDF is classified as exactly one of native xor scanned (R2.1).
    if detected in _PDF_FORMATS:
        pdf_format = classify_pdf(doc.content, page_text_extractor=extractor)
        assert pdf_format in _PDF_FORMATS
        assert pdf_format == detected
