"""Extraction Engine.

Detects document format, routes to the correct parser (HTML legal-structure
parser, Docling native PDF, Surya OCR + LLM correction for scanned PDF),
produces hierarchy-preserving structured output with exact character offsets,
handles mixed-mode PDFs, and rejects unsupported formats. (Requirements 2, 14.1)
"""

from aegis.extraction.format_detection import (
    DocumentInput,
    FailureRecorder,
    InMemoryFailureRecorder,
    PageTextExtractor,
    UnsupportedFormatError,
    UnsupportedFormatRecord,
    classify_pdf,
    detect_format,
    route_document,
)
from aegis.extraction.html_extractor import (
    HtmlExtractor,
    extract_html,
    extract_html_document,
)
from aegis.extraction.native_pdf_extractor import (
    NativePdfExtractor,
    PdfBlockExtractor,
    PdfBlocks,
    extract_native_pdf,
    extract_native_pdf_document,
)
from aegis.extraction.ocr_quality import (
    aggregate_cer,
    character_error_rate,
    estimate_ocr_cer,
    levenshtein_distance,
)
from aegis.extraction.scanned_pdf_extractor import (
    LEGAL_CORRECTION_PROMPT,
    SUPPORTED_OCR_LANGUAGES,
    NativePageExtractor,
    OcrEngine,
    OcrPage,
    PageSegments,
    ScannedPdfExtractor,
    TextCorrector,
    correct_ocr_pages,
    correct_ocr_pages_with_cer,
    extract_mixed_pdf,
    extract_scanned_pdf,
    extract_scanned_pdf_document,
    make_llm_corrector,
    merge_pdf_pages,
)
from aegis.extraction.structure import (
    ExtractionResult,
    OffsetBuffer,
    Segment,
    build_extraction_result,
    build_structured_document,
    classify_segment,
    normalize_whitespace,
)
from aegis.extraction.volume_split import (
    LAW_INSTRUMENT_WORDS,
    LawPart,
    extract_law_volume,
    is_law_title,
    split_into_laws,
)

__all__ = [
    # format detection & routing
    "DocumentInput",
    "FailureRecorder",
    "InMemoryFailureRecorder",
    "PageTextExtractor",
    "UnsupportedFormatError",
    "UnsupportedFormatRecord",
    "classify_pdf",
    "detect_format",
    "route_document",
    # structure assembly
    "Segment",
    "ExtractionResult",
    "OffsetBuffer",
    "normalize_whitespace",
    "classify_segment",
    "build_extraction_result",
    "build_structured_document",
    # multi-law volume splitting (R2.5)
    "LawPart",
    "LAW_INSTRUMENT_WORDS",
    "is_law_title",
    "split_into_laws",
    "extract_law_volume",
    # HTML extractor (R2.2)
    "HtmlExtractor",
    "extract_html",
    "extract_html_document",
    # native-PDF extractor (R2.3)
    "NativePdfExtractor",
    "PdfBlockExtractor",
    "PdfBlocks",
    "extract_native_pdf",
    "extract_native_pdf_document",
    # scanned-PDF extractor + mixed-mode merge (R2.4, R2.8, R14.1)
    "ScannedPdfExtractor",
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
    "extract_scanned_pdf",
    "extract_scanned_pdf_document",
    "merge_pdf_pages",
    "extract_mixed_pdf",
    # OCR quality / character-error-rate metric (brief §0.5, R12)
    "character_error_rate",
    "levenshtein_distance",
    "aggregate_cer",
    "estimate_ocr_cer",
]
