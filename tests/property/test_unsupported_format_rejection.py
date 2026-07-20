"""Property test for unsupported-format rejection.

Feature: rdtii-aegis, Property 9

Property 9: Unsupported formats are rejected with identification.
*For any* input whose format cannot be determined as supported, extraction emits
an unsupported-format error carrying the document identifier and produces no
structured output.

**Validates: Requirements 2.7**

The already-implemented format detector
(:func:`aegis.extraction.format_detection.detect_format`) is exercised against
arbitrary documents constructed so that *none* of its detection signals can
resolve to a supported format: the content carries neither the PDF ``%PDF-``
magic nor any HTML document marker, the declared MIME type is not a PDF/HTML
type, and the source extension is not a recognised one. For every such input the
detector must

1. raise :class:`UnsupportedFormatError` carrying the originating
   ``document_id`` (the document is *identified*),
2. record the failure through the supplied :class:`FailureRecorder` against that
   same ``document_id``, and
3. produce no structured output -- proven by routing the same document through
   :func:`route_document` and asserting that no extractor handler is ever
   invoked.
"""

from __future__ import annotations

import string

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from aegis.extraction.format_detection import (
    DocumentInput,
    HTML_MIME_TYPES,
    InMemoryFailureRecorder,
    PDF_MIME_TYPES,
    UnsupportedFormatError,
    _extension,
    _normalize_mime,
    detect_format,
    has_pdf_magic,
    looks_like_html,
    route_document,
)
from aegis.models.enums import DocFormat

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Extensions the detector recognises as a supported format; the generator must
# avoid all of these so the file-extension signal cannot resolve a format.
_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".html", ".htm", ".xhtml"}
)

# A curated set of clearly-unsupported MIME types an admin might encounter.
_UNSUPPORTED_MIMES: tuple[str, ...] = (
    "application/json",
    "application/octet-stream",
    "application/zip",
    "application/msword",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "text/plain",
    "text/csv",
    "audio/mpeg",
    "video/mp4",
)

# Extensions that are definitely not a supported document format ("" = none).
_UNSUPPORTED_EXTENSIONS: tuple[str, ...] = (
    "",
    ".json",
    ".png",
    ".jpg",
    ".tiff",
    ".txt",
    ".csv",
    ".zip",
    ".docx",
    ".bin",
    ".mp4",
)

# Alphabet for content bytes that can never trip a detection signal: it excludes
# ``%`` (needed for the ``%PDF-`` magic) and ``<`` (needed for HTML markers).
_SAFE_TEXT = string.ascii_letters + string.digits + " \t\n.,;:-_/()[]{}!?@#$&*+="

# Alphabet for plausible identifiers/filenames.
_NAME_CHARS = string.ascii_letters + string.digits + "._-"


@st.composite
def document_ids(draw: st.DrawFn) -> str:
    """Generate non-empty, realistic document identifiers."""
    return draw(st.text(alphabet=_NAME_CHARS, min_size=1, max_size=40))


@st.composite
def undetectable_content(draw: st.DrawFn) -> bytes:
    """Generate document content that resolves to no supported format.

    Mixes empty content, safe-alphabet text (which provably cannot contain the
    PDF magic or any HTML marker), and arbitrary binary that is *filtered* to be
    free of those signals -- so the content signal alone never resolves a format.
    """
    content = draw(
        st.one_of(
            st.just(b""),
            st.text(alphabet=_SAFE_TEXT, max_size=512).map(lambda s: s.encode("utf-8")),
            st.binary(max_size=2048),
        )
    )
    # Guard the rare case where random binary happens to contain a signal.
    assume(not has_pdf_magic(content))
    assume(not looks_like_html(content))
    return content


@st.composite
def unsupported_mimes(draw: st.DrawFn) -> str | None:
    """Generate a declared MIME (or None) that is neither a PDF nor HTML type."""
    mime = draw(
        st.one_of(
            st.none(),
            st.sampled_from(_UNSUPPORTED_MIMES),
            # A generated ``type/subtype`` for diversity, filtered below.
            st.builds(
                lambda t, s: f"{t}/{s}",
                st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=10),
                st.text(alphabet=string.ascii_lowercase + "-+.", min_size=1, max_size=16),
            ),
        )
    )
    normalized = _normalize_mime(mime)
    assume(normalized not in PDF_MIME_TYPES)
    assume(normalized not in HTML_MIME_TYPES)
    return mime


@st.composite
def undetectable_documents(draw: st.DrawFn) -> DocumentInput:
    """Build a :class:`DocumentInput` that cannot resolve to a supported format.

    Every detection signal -- content magic/markers, declared MIME, and source
    extension -- is constructed (and asserted) to be inconclusive, so the only
    correct outcome is rejection (R2.7).
    """
    document_id = draw(document_ids())
    content = draw(undetectable_content())
    mime = draw(unsupported_mimes())

    ext = draw(st.sampled_from(_UNSUPPORTED_EXTENSIONS))
    name = draw(st.text(alphabet=_NAME_CHARS, min_size=1, max_size=16))
    source = draw(
        st.one_of(
            st.none(),
            st.sampled_from(
                [f"https://legal.portal.example/docs/{name}{ext}", f"/data/{name}{ext}"]
            ),
        )
    )
    if source is not None:
        assume(_extension(source) not in _SUPPORTED_EXTENSIONS)

    return DocumentInput(
        document_id=document_id,
        content=content,
        declared_mime=mime,
        source=source,
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(doc=undetectable_documents())
def test_unsupported_formats_are_rejected_with_identification(
    doc: DocumentInput,
) -> None:
    """Undetectable documents are rejected, identified, recorded, and unparsed.

    Feature: rdtii-aegis, Property 9
    **Validates: Requirements 2.7**
    """
    recorder = InMemoryFailureRecorder()

    # (1) Rejection with identification: the error carries the document id.
    with pytest.raises(UnsupportedFormatError) as exc_info:
        detect_format(doc, recorder=recorder)
    assert exc_info.value.document_id == doc.document_id

    # (2) The failure is recorded against exactly this document id (R2.7).
    assert len(recorder.failures) == 1
    assert recorder.failures[0].document_id == doc.document_id

    # Rejection does not depend on a recorder being supplied: it still raises,
    # and still identifies the document, when no recorder is passed.
    with pytest.raises(UnsupportedFormatError) as exc_no_recorder:
        detect_format(doc)
    assert exc_no_recorder.value.document_id == doc.document_id

    # (3) No structured output: routing the same document invokes no extractor
    #     handler for any supported format -- nothing is parsed/produced.
    invoked: list[DocFormat] = []
    handlers = {
        fmt: (lambda _doc, _fmt=fmt: (invoked.append(_fmt), "structured-output")[1])
        for fmt in DocFormat
    }
    with pytest.raises(UnsupportedFormatError):
        route_document(doc, handlers, recorder=InMemoryFailureRecorder())
    assert invoked == []
