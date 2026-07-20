"""Native-PDF legal-structure extractor via Docling (R2.3).

Parses a native (text-layer) PDF into the ``Act > Part > Section > Subsection >
Clause`` hierarchy while preserving tables and headers, emitting
:class:`StructuredNode`s with exact character offsets into a single canonical
normalized buffer.

Docling is a heavy optional dependency, so — exactly as
:mod:`aegis.extraction.format_detection` does for PDF text extraction — the
Docling document is reduced to ordered :class:`Segment`s through an **injectable**
``block_extractor`` callable. The default extractor imports Docling lazily at
call time, so this module is importable and unit-testable without Docling
installed. Tests inject a ``block_extractor`` that returns pre-built segments;
production injects nothing and the Docling-backed default is used.

Each Docling structural item maps to a :class:`Segment` carrying its label
(``section_header``, ``table``, ``title`` ...). Tables are emitted as a single
clause-level segment whose text preserves the cell content in reading order so
the table is not lost (R2.3). The legal-pattern classifier in
:mod:`aegis.extraction.structure` then assigns each segment its hierarchy kind,
treating identical legal text identically to the HTML path.
"""

from __future__ import annotations

from collections.abc import Callable

from aegis.models.document import StructuredDocument
from aegis.models.enums import DocFormat
from aegis.models.provenance import TemporalMetadata
from aegis.extraction.structure import (
    ExtractionResult,
    Segment,
    TITLE_LABELS,
    build_extraction_result,
    build_structured_document,
)

__all__ = [
    "extract_native_pdf",
    "extract_native_pdf_document",
    "NativePdfExtractor",
    "PdfBlockExtractor",
    "PdfBlocks",
]


#: Result of reducing a PDF to ordered blocks: an optional title plus segments.
class PdfBlocks:
    """A title hint plus the ordered structural segments of a PDF (R2.3)."""

    __slots__ = ("title", "segments")

    def __init__(self, *, title: str | None, segments: list[Segment]) -> None:
        self.title = title
        self.segments = segments


#: A callable that reduces raw PDF bytes to ordered :class:`Segment`s.
PdfBlockExtractor = Callable[[bytes], PdfBlocks]


def _docling_block_extractor(pdf_bytes: bytes) -> PdfBlocks:  # pragma: no cover
    """Reduce a native PDF to ordered segments using Docling (R2.3).

    Imported lazily so the module loads without Docling. Each Docling item
    becomes a :class:`Segment` tagged with the item's label; tables are
    serialized cell-by-cell in reading order to preserve their content. The
    exercised paths here depend on a Docling install, so this default is covered
    by integration tests rather than unit tests.
    """
    from io import BytesIO

    try:
        from docling.datamodel.base_models import DocumentStream
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            "Docling is not installed. Install 'docling' or pass an explicit "
            "block_extractor to extract_native_pdf()."
        ) from exc

    converter = DocumentConverter()
    stream = DocumentStream(name="document.pdf", stream=BytesIO(pdf_bytes))
    document = converter.convert(stream).document

    title: str | None = None
    segments: list[Segment] = []

    for item, _level in document.iterate_items():
        label = getattr(getattr(item, "label", None), "value", None) or getattr(
            item, "label", None
        )
        label = str(label).lower() if label is not None else None

        # Tables: serialize rows/cells in reading order so content is preserved.
        if label in {"table"} and hasattr(item, "export_to_dataframe"):
            try:
                frame = item.export_to_dataframe()
                text = " ".join(
                    str(value)
                    for row in frame.itertuples(index=False)
                    for value in row
                )
            except Exception:  # noqa: BLE001 - fall back to plain text
                text = getattr(item, "text", "") or ""
            if text.strip():
                segments.append(Segment(text=text, label="table"))
            continue

        text = getattr(item, "text", "") or ""
        if not text.strip():
            continue
        if label in TITLE_LABELS and title is None:
            title = text.strip()
        segments.append(Segment(text=text, label=label))

    return PdfBlocks(title=title, segments=segments)


def extract_native_pdf(
    pdf_bytes: bytes,
    *,
    language: str = "en",
    title: str | None = None,
    block_extractor: PdfBlockExtractor | None = None,
) -> ExtractionResult:
    """Extract an :class:`ExtractionResult` from a native PDF (R2.3, R2.5, R2.6).

    The PDF is reduced to ordered segments by ``block_extractor`` (Docling by
    default, preserving tables and headers), then assembled into the legal
    hierarchy with exact offsets into a single canonical buffer — the same
    assembly used by the HTML path, so the two formats produce structurally
    identical output for identical legal text.
    """
    extractor = block_extractor or _docling_block_extractor
    blocks = extractor(pdf_bytes)
    resolved_title = title or blocks.title
    return build_extraction_result(
        title=resolved_title,
        segments=list(blocks.segments),
        language=language,
        doc_format=DocFormat.NATIVE_PDF,
    )


def extract_native_pdf_document(
    pdf_bytes: bytes,
    *,
    document_id: str,
    jurisdiction: str,
    source_url: str,
    sha256: str,
    temporal: TemporalMetadata,
    language: str = "en",
    title: str | None = None,
    block_extractor: PdfBlockExtractor | None = None,
) -> StructuredDocument:
    """Extract a native PDF directly into a persisted :class:`StructuredDocument`."""
    result = extract_native_pdf(
        pdf_bytes,
        language=language,
        title=title,
        block_extractor=block_extractor,
    )
    return build_structured_document(
        result,
        document_id=document_id,
        jurisdiction=jurisdiction,
        source_url=source_url,
        sha256=sha256,
        temporal=temporal,
        title=title,
    )


class NativePdfExtractor:
    """Adapter implementing the design's ``NativePdfExtractor`` protocol (R2.3)."""

    def __init__(
        self,
        *,
        language: str = "en",
        block_extractor: PdfBlockExtractor | None = None,
    ) -> None:
        self._language = language
        self._block_extractor = block_extractor

    def parse(self, pdf_bytes: bytes):
        """Return the legal-hierarchy :class:`StructuredNode`s for ``pdf_bytes``."""
        return extract_native_pdf(
            pdf_bytes,
            language=self._language,
            block_extractor=self._block_extractor,
        ).structure
