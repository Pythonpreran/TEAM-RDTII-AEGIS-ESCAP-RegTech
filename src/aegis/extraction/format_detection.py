"""Document format detection and routing for the Extraction Engine (R2.1, R2.7).

Before a document can be parsed it must be classified as exactly one of the three
supported formats and routed to the matching extractor:

- ``HTML``        -> HTML legal-structure parser (never PDF methods, R2.2)
- ``NATIVE_PDF``  -> Docling native-PDF parser (R2.3)
- ``SCANNED_PDF`` -> Surya OCR + LLM correction (R2.4)

Detection combines three signals, in order of authority:

1. **Magic bytes** -- a genuine PDF always begins with the ``%PDF-`` signature;
   HTML content carries an ``<!doctype html>`` / ``<html ...>`` token.
2. **Declared MIME type** -- the ``Content-Type`` recorded at retrieval time
   (``application/pdf``, ``text/html`` ...), used when content signatures are
   inconclusive.
3. **Per-page text-layer ratio** (PDFs only) -- the fraction of pages that carry
   an embedded text layer. A PDF whose pages are mostly image-only (ratio below
   the threshold) is a ``SCANNED_PDF``; otherwise it is a ``NATIVE_PDF`` (R2.1).

If none of the signals resolve to a supported format, detection raises
:class:`UnsupportedFormatError` carrying the document identifier and records the
failure through the supplied :class:`FailureRecorder` (R2.7).

Heavy PDF libraries are **not** imported at module load. The text-layer ratio is
computed through an injectable ``page_text_extractor`` callable, so this module
is importable and unit-testable without Docling/pypdf/PyMuPDF installed. When no
extractor is injected, a lightweight one is imported lazily at call time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

from aegis.models.enums import DocFormat

__all__ = [
    "UnsupportedFormatError",
    "FailureRecorder",
    "InMemoryFailureRecorder",
    "UnsupportedFormatRecord",
    "DocumentInput",
    "PageTextExtractor",
    "MIN_PAGE_TEXT_CHARS",
    "NATIVE_TEXT_LAYER_RATIO",
    "PDF_MIME_TYPES",
    "HTML_MIME_TYPES",
    "has_pdf_magic",
    "looks_like_html",
    "page_text_layer_ratio",
    "classify_pdf",
    "detect_format",
    "route_document",
]


# --------------------------------------------------------------------------- #
# Tunable detection thresholds (design.md "Format detection (R2.1, R2.7)")
# --------------------------------------------------------------------------- #

#: Minimum count of non-whitespace characters for a PDF page to be considered to
#: carry an embedded text layer (rather than being an image-only scan).
MIN_PAGE_TEXT_CHARS: int = 50

#: A PDF is treated as native when at least this fraction of its pages carry a
#: text layer; below the threshold it is routed to the scanned/OCR path.
NATIVE_TEXT_LAYER_RATIO: float = 0.5

#: MIME types that denote a PDF document.
PDF_MIME_TYPES: frozenset[str] = frozenset({"application/pdf", "application/x-pdf"})

#: MIME types that denote an HTML/XHTML document.
HTML_MIME_TYPES: frozenset[str] = frozenset(
    {"text/html", "application/xhtml+xml", "application/xhtml"}
)

# The PDF signature must appear within the first 1024 bytes per the PDF spec.
_PDF_MAGIC: bytes = b"%PDF-"
_PDF_MAGIC_WINDOW: int = 1024

# How many leading bytes to sniff when looking for HTML markers.
_HTML_SNIFF_WINDOW: int = 4096

# Tokens that reliably mark a full HTML/XHTML document (not an arbitrary XML).
_HTML_MARKERS: tuple[str, ...] = (
    "<!doctype html",
    "<html",
    "<head",
    "<body",
)


# --------------------------------------------------------------------------- #
# Errors and failure recording (R2.7)
# --------------------------------------------------------------------------- #


class UnsupportedFormatError(Exception):
    """Raised when a document's format cannot be resolved to a supported one.

    Carries the originating ``document_id`` so the failure is identifiable in
    logs, the audit trail, and any persisted failure record (R2.7).
    """

    def __init__(self, document_id: str, detail: str | None = None) -> None:
        self.document_id = document_id
        self.detail = detail
        message = f"unsupported document format for document_id={document_id!r}"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


@dataclass(frozen=True)
class UnsupportedFormatRecord:
    """A recorded unsupported-format failure (R2.7)."""

    document_id: str
    detail: str


@runtime_checkable
class FailureRecorder(Protocol):
    """Sink for unsupported-format failures.

    The Extraction Engine supplies a recorder that persists the failure (e.g. to
    the ``portal_failures``/document error trail). A failure is always tagged
    with the document identifier so it can be traced back to its source (R2.7).
    """

    def record_unsupported_format(self, document_id: str, detail: str) -> None:
        """Record that ``document_id`` could not be classified to a format."""
        ...


class InMemoryFailureRecorder:
    """A simple in-memory :class:`FailureRecorder` for tests and local runs."""

    def __init__(self) -> None:
        self.failures: list[UnsupportedFormatRecord] = []

    def record_unsupported_format(self, document_id: str, detail: str) -> None:
        self.failures.append(UnsupportedFormatRecord(document_id, detail))


# --------------------------------------------------------------------------- #
# Detector input
# --------------------------------------------------------------------------- #

#: A callable that returns the extractable text of each PDF page, in page order.
#: Injected so the text-layer heuristic needs no heavy PDF library at import time.
PageTextExtractor = Callable[[bytes], Sequence[str]]


@dataclass(frozen=True)
class DocumentInput:
    """The minimal view of a stored document needed to detect its format.

    Decoupled from the (not-yet-defined) full ``StoredDocument`` model so this
    module stands alone: it needs only the raw ``content`` plus whatever
    ``declared_mime`` / ``source`` hints were captured at retrieval time.
    """

    document_id: str
    content: bytes
    declared_mime: str | None = None
    source: str | None = None  # source URL or filename, used only for extension hints


# --------------------------------------------------------------------------- #
# Pure detection primitives (independently testable)
# --------------------------------------------------------------------------- #


def _normalize_mime(declared_mime: str | None) -> str | None:
    """Lower-case a MIME type and drop any ``; charset=...`` parameters."""
    if not declared_mime:
        return None
    return declared_mime.split(";", 1)[0].strip().lower() or None


def _extension(source: str | None) -> str:
    """Return the lower-cased file extension (including dot) of ``source``."""
    if not source:
        return ""
    # Strip query/fragment from URLs before looking at the extension.
    path = source.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    dot = path.rfind(".")
    slash = max(path.rfind("/"), path.rfind("\\"))
    if dot == -1 or dot < slash:
        return ""
    return path[dot:].lower()


def has_pdf_magic(content: bytes) -> bool:
    """Return True if the PDF ``%PDF-`` signature appears near the start (R2.1)."""
    if not content:
        return False
    return _PDF_MAGIC in content[:_PDF_MAGIC_WINDOW]


def looks_like_html(content: bytes) -> bool:
    """Return True if the content's leading bytes contain an HTML document marker."""
    if not content:
        return False
    prefix = content[:_HTML_SNIFF_WINDOW]
    # Strip a leading UTF-8/UTF-16 BOM, then decode leniently for token search.
    prefix = prefix.lstrip(b"\xef\xbb\xbf\xff\xfe\x00")
    text = prefix.decode("utf-8", errors="ignore").lstrip().lower()
    return any(marker in text for marker in _HTML_MARKERS)


def page_text_layer_ratio(
    pages: Sequence[str], *, min_page_text_chars: int = MIN_PAGE_TEXT_CHARS
) -> float:
    """Fraction of ``pages`` carrying an embedded text layer (R2.1).

    A page counts as having a text layer when it holds at least
    ``min_page_text_chars`` non-whitespace characters. A document with no pages
    has a ratio of ``0.0`` (treated as image-only / scanned).
    """
    if not pages:
        return 0.0
    with_text = sum(
        1
        for page in pages
        if len("".join((page or "").split())) >= min_page_text_chars
    )
    return with_text / len(pages)


def _default_page_text_extractor(content: bytes) -> Sequence[str]:
    """Lazily build a per-page text extractor from an available PDF library.

    Imports are performed inside this function so the module is importable
    without any PDF dependency. Tries ``pypdf`` then ``PyMuPDF`` (``fitz``);
    if neither is installed the caller must inject ``page_text_extractor``.
    """
    try:  # pypdf is pure-python and cheap to import.
        from pypdf import PdfReader  # type: ignore import-not-found
        from io import BytesIO

        reader = PdfReader(BytesIO(content))
        return [(page.extract_text() or "") for page in reader.pages]
    except ImportError:
        pass

    try:  # PyMuPDF fallback.
        import fitz  # type: ignore import-not-found

        with fitz.open(stream=content, filetype="pdf") as doc:
            return [page.get_text() or "" for page in doc]
    except ImportError as exc:  # pragma: no cover - exercised only without PDF libs
        raise RuntimeError(
            "No PDF text-layer extractor is available. Install 'pypdf' or "
            "'PyMuPDF', or pass an explicit page_text_extractor to detect_format()."
        ) from exc


def classify_pdf(
    content: bytes,
    *,
    page_text_extractor: PageTextExtractor | None = None,
    min_page_text_chars: int = MIN_PAGE_TEXT_CHARS,
    native_ratio_threshold: float = NATIVE_TEXT_LAYER_RATIO,
) -> DocFormat:
    """Classify a known PDF as ``NATIVE_PDF`` or ``SCANNED_PDF`` (R2.1).

    Uses the per-page text-layer ratio: a PDF whose pages mostly lack an
    embedded text layer is scanned, otherwise it is native.
    """
    extractor = page_text_extractor or _default_page_text_extractor
    pages = list(extractor(content))
    ratio = page_text_layer_ratio(pages, min_page_text_chars=min_page_text_chars)
    return DocFormat.NATIVE_PDF if ratio >= native_ratio_threshold else DocFormat.SCANNED_PDF


# --------------------------------------------------------------------------- #
# Top-level detection (R2.1, R2.7)
# --------------------------------------------------------------------------- #


def detect_format(
    doc: DocumentInput,
    *,
    page_text_extractor: PageTextExtractor | None = None,
    recorder: FailureRecorder | None = None,
    min_page_text_chars: int = MIN_PAGE_TEXT_CHARS,
    native_ratio_threshold: float = NATIVE_TEXT_LAYER_RATIO,
) -> DocFormat:
    """Detect the format of ``doc`` as exactly one supported :class:`DocFormat`.

    Signals are applied in order of authority -- content signatures (magic bytes,
    HTML markers) first, then the declared MIME type, then a file-extension hint.
    PDFs are further split into native vs scanned by the per-page text-layer
    ratio. If no signal resolves to a supported format, the failure is recorded
    (when a ``recorder`` is supplied) and :class:`UnsupportedFormatError` is
    raised with the document identifier (R2.7).
    """
    content = doc.content or b""
    mime = _normalize_mime(doc.declared_mime)
    ext = _extension(doc.source)

    # 1. Authoritative content signatures.
    if has_pdf_magic(content):
        return classify_pdf(
            content,
            page_text_extractor=page_text_extractor,
            min_page_text_chars=min_page_text_chars,
            native_ratio_threshold=native_ratio_threshold,
        )
    if looks_like_html(content):
        return DocFormat.HTML

    # 2. Declared MIME type.
    if mime in PDF_MIME_TYPES:
        return classify_pdf(
            content,
            page_text_extractor=page_text_extractor,
            min_page_text_chars=min_page_text_chars,
            native_ratio_threshold=native_ratio_threshold,
        )
    if mime in HTML_MIME_TYPES:
        return DocFormat.HTML

    # 3. File-extension hint (weakest signal).
    if ext == ".pdf":
        return classify_pdf(
            content,
            page_text_extractor=page_text_extractor,
            min_page_text_chars=min_page_text_chars,
            native_ratio_threshold=native_ratio_threshold,
        )
    if ext in {".html", ".htm", ".xhtml"}:
        return DocFormat.HTML

    # 4. Undetectable -> record and reject (R2.7).
    detail = (
        f"declared_mime={mime!r}, extension={ext or None!r}, "
        f"content_prefix={content[:16]!r}"
    )
    if recorder is not None:
        recorder.record_unsupported_format(doc.document_id, detail)
    raise UnsupportedFormatError(doc.document_id, detail)


# --------------------------------------------------------------------------- #
# Routing (R2.1, R2.2 -- exclusive dispatch to a single extractor)
# --------------------------------------------------------------------------- #

_T = TypeVar("_T")


def route_document(
    doc: DocumentInput,
    handlers: Mapping[DocFormat, Callable[[DocumentInput], _T]],
    *,
    page_text_extractor: PageTextExtractor | None = None,
    recorder: FailureRecorder | None = None,
    min_page_text_chars: int = MIN_PAGE_TEXT_CHARS,
    native_ratio_threshold: float = NATIVE_TEXT_LAYER_RATIO,
) -> _T:
    """Detect ``doc``'s format and dispatch to exactly one handler (R2.1, R2.2).

    ``handlers`` maps each :class:`DocFormat` to its extractor. Exactly one
    handler is invoked for any supported document -- an HTML document reaches
    only the HTML handler, never a PDF path (R2.2). Unsupported documents raise
    :class:`UnsupportedFormatError` and invoke no handler (R2.7).
    """
    doc_format = detect_format(
        doc,
        page_text_extractor=page_text_extractor,
        recorder=recorder,
        min_page_text_chars=min_page_text_chars,
        native_ratio_threshold=native_ratio_threshold,
    )
    try:
        handler = handlers[doc_format]
    except KeyError as exc:
        raise ValueError(
            f"no handler registered for detected format {doc_format.value!r} "
            f"(document_id={doc.document_id!r})"
        ) from exc
    return handler(doc)
