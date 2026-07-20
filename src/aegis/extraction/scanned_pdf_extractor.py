"""Scanned-PDF extractor and mixed-mode page merge (R2.4, R2.8, R14.1).

A scanned (image-only) PDF carries no text layer, so its text is recovered with
**Surya OCR** and then cleaned by a **legal-vocabulary LLM correction pass**
(Llama 3.1 8B, the fast ``classifier`` role of the swappable backbone). The
corrected, page-ordered text is reduced to ordered :class:`Segment`s and handed
to the *same* :func:`build_extraction_result` assembly used by the HTML and
native-PDF paths, so offsets, hierarchy, and reproducibility behave identically
across all three formats.

Both heavy dependencies are **injectable and lazy**, exactly as the native-PDF
extractor injects its Docling ``block_extractor``:

- ``ocr_engine`` -- a callable ``(pdf_bytes, language) -> Sequence[OcrPage]``.
  The default lazily imports Surya at call time, so this module imports and
  unit-tests without Surya installed. Tests inject a fake engine.
- ``corrector`` -- a callable ``(text) -> text`` applying the legal-vocabulary
  LLM pass. The default lazily builds an :class:`~aegis.llm.LLMBackbone` and uses
  the configured ``classifier`` model; tests inject a deterministic fake.

Multilingual support (R14.1): the ``language`` hint (``en`` / ``th`` / ``pt`` /
``hi``) flows into the OCR engine and tags every emitted node, so English, Thai,
Portuguese, and Hindi scans are all processed.

Mixed-mode PDFs (R2.8): :func:`extract_mixed_pdf` routes each page to the native
or scanned path according to a per-page format decision and merges the results
in **page order** through :func:`merge_pdf_pages`, producing one
:class:`ExtractionResult`. The merge core is format-agnostic and fully testable.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from aegis.extraction.ocr_quality import (
    aggregate_cer,
    estimate_ocr_cer,
    levenshtein_distance,
)
from aegis.extraction.structure import (
    ExtractionResult,
    Segment,
    build_extraction_result,
    build_structured_document,
)
from aegis.llm import LLMBackbone, ModelRole
from aegis.models.document import StructuredDocument
from aegis.models.enums import DocFormat
from aegis.models.provenance import TemporalMetadata

__all__ = [
    "OcrPage",
    "PageSegments",
    "OcrEngine",
    "TextCorrector",
    "NativePageExtractor",
    "SUPPORTED_OCR_LANGUAGES",
    "LEGAL_CORRECTION_PROMPT",
    "make_llm_corrector",
    "correct_ocr_pages",
    "correct_ocr_pages_with_cer",
    "estimate_ocr_cer",
    "extract_scanned_pdf",
    "extract_scanned_pdf_document",
    "merge_pdf_pages",
    "extract_mixed_pdf",
    "ScannedPdfExtractor",
]


# --------------------------------------------------------------------------- #
# Languages and the legal-vocabulary correction prompt
# --------------------------------------------------------------------------- #

#: Languages the Extraction Engine must process end-to-end (R14.1).
SUPPORTED_OCR_LANGUAGES: frozenset[str] = frozenset({"en", "th", "pt", "hi"})

#: Fixed, version-controlled instruction for the legal-vocabulary LLM pass (R2.4).
#: The pass only *corrects* OCR noise; it must never add, remove, translate, or
#: summarize content, which keeps the corrected text faithful to the scan so the
#: downstream verbatim-locking and offset guarantees still hold.
LEGAL_CORRECTION_PROMPT: str = (
    "You are a legal-document OCR correction tool. The text below was produced by "
    "optical character recognition of a scanned statute and may contain "
    "recognition errors. Correct misrecognized characters, broken words, and "
    "spacing using standard legal vocabulary and the document's own language. "
    "Preserve the original language, wording, line breaks, and meaning exactly. "
    "Do NOT translate, summarize, add, or remove any content. "
    "Return only the corrected text."
)


# --------------------------------------------------------------------------- #
# Intermediate representations
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class OcrPage:
    """The OCR result for a single page of a scanned PDF (R2.4).

    ``page_number`` is the 0-based source page index and fixes the merge order
    (R2.8). ``lines`` holds the OCR text lines in reading order when the engine
    provides them; ``text`` is the whole-page text. Segment boundaries prefer
    ``lines`` and fall back to splitting ``text`` on newlines.
    """

    page_number: int
    text: str = ""
    lines: tuple[str, ...] = ()

    def page_text(self) -> str:
        """Return the page's text, joining ``lines`` when present."""
        if self.lines:
            return "\n".join(self.lines)
        return self.text


@dataclass(frozen=True)
class PageSegments:
    """One page's extraction result: its format and ordered segments (R2.8)."""

    page_number: int
    doc_format: DocFormat
    segments: tuple[Segment, ...] = field(default_factory=tuple)


#: A callable that OCRs raw PDF bytes into ordered :class:`OcrPage`s for a language.
OcrEngine = Callable[[bytes, str], Sequence[OcrPage]]

#: A callable applying the legal-vocabulary LLM correction pass to page text.
TextCorrector = Callable[[str], str]

#: A callable that extracts a single native page's ordered :class:`Segment`s.
NativePageExtractor = Callable[[bytes, int], Sequence[Segment]]


# --------------------------------------------------------------------------- #
# Default Surya OCR engine (lazy, heavy dependency)
# --------------------------------------------------------------------------- #


def _surya_ocr_engine(pdf_bytes: bytes, language: str) -> list[OcrPage]:  # pragma: no cover
    """Default OCR engine backed by Surya (R2.4, R14.1).

    Surya is a heavy GPL dependency, so it is imported lazily here and this
    module stays importable/unit-testable without it. The default is exercised
    by the OCR integration test (task 4.8) rather than unit tests; production
    uses it, tests inject a fake ``ocr_engine``.
    """
    from io import BytesIO

    try:
        from pdf2image import convert_from_bytes
        from surya.model.detection.model import (
            load_model as load_det_model,
        )
        from surya.model.detection.model import (
            load_processor as load_det_processor,
        )
        from surya.model.recognition.model import load_model as load_rec_model
        from surya.model.recognition.processor import (
            load_processor as load_rec_processor,
        )
        from surya.ocr import run_ocr
    except ImportError as exc:
        raise RuntimeError(
            "Surya OCR (and pdf2image) are not installed. Install them or pass an "
            "explicit ocr_engine to extract_scanned_pdf()."
        ) from exc

    images = convert_from_bytes(pdf_bytes)
    det_model, det_processor = load_det_model(), load_det_processor()
    rec_model, rec_processor = load_rec_model(), load_rec_processor()
    langs = [language]
    predictions = run_ocr(
        images,
        [langs] * len(images),
        det_model,
        det_processor,
        rec_model,
        rec_processor,
    )

    pages: list[OcrPage] = []
    for index, prediction in enumerate(predictions):
        lines = tuple(
            line.text for line in getattr(prediction, "text_lines", []) if line.text
        )
        pages.append(OcrPage(page_number=index, text="\n".join(lines), lines=lines))
    # ``BytesIO`` keeps a reference to the bytes; touch it so linters keep the import.
    _ = BytesIO
    return pages


# --------------------------------------------------------------------------- #
# Legal-vocabulary LLM correction pass
# --------------------------------------------------------------------------- #


def _response_text(response: Any) -> str:
    """Extract generated text from an Ollama-style response (dict or object)."""
    if isinstance(response, dict):
        return str(response.get("response") or response.get("text") or "")
    return str(getattr(response, "response", None) or getattr(response, "text", None) or "")


def make_llm_corrector(
    backbone: LLMBackbone | None = None,
    *,
    role: ModelRole | str = ModelRole.CLASSIFIER,
    prompt: str = LEGAL_CORRECTION_PROMPT,
) -> TextCorrector:
    """Build the legal-vocabulary correction pass over the LLM backbone (R2.4).

    The returned callable sends each page's text to the configured ``classifier``
    model (Llama 3.1 8B by default) with the fixed :data:`LEGAL_CORRECTION_PROMPT`
    and returns the corrected text. The backbone is built lazily on first use so
    importing this module needs no Ollama server; deterministic decoding
    (temperature 0, fixed seed) is inherited from the backbone so corrections are
    reproducible across runs (R15.4). Whitespace-only input is returned
    unchanged without contacting the model.
    """
    holder: dict[str, LLMBackbone] = {}
    if backbone is not None:
        holder["backbone"] = backbone

    def _correct(text: str) -> str:
        if not text.strip():
            return text
        if "backbone" not in holder:
            holder["backbone"] = LLMBackbone()
        response = holder["backbone"].generate(role, f"{prompt}\n\n{text}")
        corrected = _response_text(response)
        return corrected if corrected.strip() else text

    return _correct


# --------------------------------------------------------------------------- #
# OCR pages -> ordered segments
# --------------------------------------------------------------------------- #


def _page_lines_to_segments(page_text: str) -> list[Segment]:
    """Split a (corrected) page's text into one segment per non-empty line."""
    segments: list[Segment] = []
    for line in page_text.splitlines():
        if line.strip():
            segments.append(Segment(text=line))
    return segments


def correct_ocr_pages(
    pages: Sequence[OcrPage], *, corrector: TextCorrector
) -> list[Segment]:
    """Correct OCR pages and flatten them into page-ordered segments (R2.4, R2.8).

    Pages are processed in ascending ``page_number`` so the resulting segments
    follow source page order; each page's text is run through the legal-vocab
    correction pass, then split into line-level :class:`Segment`s that the legal
    classifier later resolves into the hierarchy.
    """
    segments, _cer = correct_ocr_pages_with_cer(pages, corrector=corrector)
    return segments


def correct_ocr_pages_with_cer(
    pages: Sequence[OcrPage], *, corrector: TextCorrector
) -> tuple[list[Segment], float | None]:
    """Correct OCR pages, returning page-ordered segments *and* the OCR CER.

    Identical to :func:`correct_ocr_pages` for the segment output (page order,
    line-level splitting, no change to what the classifier sees), but it also
    measures the raw-vs-corrected character-error rate **during the same single
    correction pass** — for each page it compares the raw OCR text (reference)
    against the corrected text (hypothesis) and accumulates the Levenshtein
    distance and raw length, then divides once so the CER is weighted by how
    much text each page held (see :mod:`aegis.extraction.ocr_quality`).

    The returned CER is a fraction in ``[0, 1]``: ``0.0`` when the corrector
    changed nothing (a clean scan) and higher the more the correction pass had
    to rewrite. It is ``None`` only when ``pages`` is empty (no OCR text to
    score), so callers can distinguish "no OCR ran" from "OCR ran cleanly".
    """
    segments: list[Segment] = []
    total_distance = 0
    total_reference_length = 0
    saw_page = False
    for page in sorted(pages, key=lambda p: p.page_number):
        saw_page = True
        raw = page.page_text()
        corrected = corrector(raw)
        total_distance += levenshtein_distance(raw, corrected)
        total_reference_length += len(raw)
        segments.extend(_page_lines_to_segments(corrected))
    cer = aggregate_cer(total_distance, total_reference_length) if saw_page else None
    return segments, cer


# --------------------------------------------------------------------------- #
# Scanned-PDF extraction (R2.4)
# --------------------------------------------------------------------------- #


def extract_scanned_pdf(
    pdf_bytes: bytes,
    *,
    language: str = "en",
    title: str | None = None,
    ocr_engine: OcrEngine | None = None,
    corrector: TextCorrector | None = None,
) -> ExtractionResult:
    """Extract an :class:`ExtractionResult` from a scanned PDF (R2.4, R2.5, R2.6).

    The PDF is OCR'd (Surya by default), each page's text is cleaned by the
    legal-vocabulary correction pass, and the page-ordered segments are assembled
    into the legal hierarchy with exact offsets into a single canonical buffer --
    the same assembly the HTML and native-PDF paths use, so identical legal text
    yields identical structure regardless of source format.

    The result's ``ocr_quality_cer`` is set to the raw-vs-corrected OCR
    character-error rate measured during the (single) correction pass — a
    fraction in ``[0, 1]`` capturing how much the legal-vocabulary pass had to
    rewrite the raw OCR (see :mod:`aegis.extraction.ocr_quality`). It is the
    value surfaced as the export JSON's ``ocr_quality_cer``.
    """
    ocr = ocr_engine or _surya_ocr_engine
    correct = corrector or make_llm_corrector()
    pages = list(ocr(pdf_bytes, language))
    segments, ocr_quality_cer = correct_ocr_pages_with_cer(pages, corrector=correct)
    return build_extraction_result(
        title=title,
        segments=segments,
        language=language,
        doc_format=DocFormat.SCANNED_PDF,
        ocr_quality_cer=ocr_quality_cer,
    )


def extract_scanned_pdf_document(
    pdf_bytes: bytes,
    *,
    document_id: str,
    jurisdiction: str,
    source_url: str,
    sha256: str,
    temporal: TemporalMetadata,
    language: str = "en",
    title: str | None = None,
    ocr_engine: OcrEngine | None = None,
    corrector: TextCorrector | None = None,
) -> StructuredDocument:
    """Extract a scanned PDF directly into a persisted :class:`StructuredDocument`."""
    result = extract_scanned_pdf(
        pdf_bytes,
        language=language,
        title=title,
        ocr_engine=ocr_engine,
        corrector=corrector,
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


# --------------------------------------------------------------------------- #
# Mixed-mode merge (R2.8)
# --------------------------------------------------------------------------- #


def merge_pdf_pages(
    pages: Sequence[PageSegments],
    *,
    title: str | None = None,
    language: str = "en",
) -> ExtractionResult:
    """Merge per-page segments into one hierarchy in page order (R2.8, Property 8).

    Pages are concatenated in ascending ``page_number`` and assembled through the
    shared :func:`build_extraction_result`, so every input page appears in the
    output in its original order. The merged document is reported as
    ``SCANNED_PDF`` when any page required OCR and ``NATIVE_PDF`` otherwise.
    """
    ordered = sorted(pages, key=lambda p: p.page_number)
    merged_segments: list[Segment] = []
    any_scanned = False
    for page in ordered:
        if page.doc_format is DocFormat.SCANNED_PDF:
            any_scanned = True
        merged_segments.extend(page.segments)
    doc_format = DocFormat.SCANNED_PDF if any_scanned else DocFormat.NATIVE_PDF
    return build_extraction_result(
        title=title,
        segments=merged_segments,
        language=language,
        doc_format=doc_format,
    )


def extract_mixed_pdf(
    pdf_bytes: bytes,
    *,
    page_formats: Sequence[DocFormat],
    native_page_extractor: NativePageExtractor,
    ocr_engine: OcrEngine | None = None,
    corrector: TextCorrector | None = None,
    language: str = "en",
    title: str | None = None,
) -> ExtractionResult:
    """Route mixed native/scanned pages and merge them in page order (R2.8).

    ``page_formats`` gives the per-page routing decision (index == 0-based page
    number); each ``NATIVE_PDF`` page is parsed by ``native_page_extractor`` and
    each ``SCANNED_PDF`` page is OCR'd and corrected. The per-page results are
    merged in page order into a single :class:`ExtractionResult`, so a document
    mixing native and scanned pages produces one coherent structured output.
    """
    ocr = ocr_engine or _surya_ocr_engine
    correct = corrector or make_llm_corrector()

    # OCR is needed only when at least one page is scanned; index pages by number.
    ocr_by_page: dict[int, OcrPage] = {}
    if any(fmt is DocFormat.SCANNED_PDF for fmt in page_formats):
        ocr_by_page = {p.page_number: p for p in ocr(pdf_bytes, language)}

    page_segments: list[PageSegments] = []
    for page_number, fmt in enumerate(page_formats):
        if fmt is DocFormat.NATIVE_PDF:
            segments = tuple(native_page_extractor(pdf_bytes, page_number))
        elif fmt is DocFormat.SCANNED_PDF:
            page = ocr_by_page.get(page_number)
            segments = tuple(
                correct_ocr_pages([page], corrector=correct) if page else ()
            )
        else:
            raise ValueError(
                f"page {page_number} has unsupported route {fmt!r}; "
                "expected NATIVE_PDF or SCANNED_PDF"
            )
        page_segments.append(
            PageSegments(page_number=page_number, doc_format=fmt, segments=segments)
        )

    return merge_pdf_pages(page_segments, title=title, language=language)


# --------------------------------------------------------------------------- #
# Protocol adapter (design's ScannedPdfExtractor)
# --------------------------------------------------------------------------- #


class ScannedPdfExtractor:
    """Adapter implementing the design's ``ScannedPdfExtractor`` protocol (R2.4)."""

    def __init__(
        self,
        *,
        language: str = "en",
        ocr_engine: OcrEngine | None = None,
        corrector: TextCorrector | None = None,
    ) -> None:
        self._language = language
        self._ocr_engine = ocr_engine
        self._corrector = corrector

    def parse(self, pdf_bytes: bytes, lang: str | None = None):
        """Return the legal-hierarchy :class:`StructuredNode`s for a scanned PDF."""
        return extract_scanned_pdf(
            pdf_bytes,
            language=lang or self._language,
            ocr_engine=self._ocr_engine,
            corrector=self._corrector,
        ).structure

    def _ocr(self, pdf_bytes: bytes, lang: str) -> list[OcrPage]:
        """Run OCR over ``pdf_bytes`` for ``lang`` (R2.4)."""
        ocr = self._ocr_engine or _surya_ocr_engine
        return list(ocr(pdf_bytes, lang))

    def _llm_correct(self, text: str) -> str:
        """Apply the legal-vocabulary LLM correction pass to ``text`` (R2.4)."""
        correct = self._corrector or make_llm_corrector()
        return correct(text)
