"""Unit tests for the scanned-PDF extractor and mixed-mode merge (task 4.7).

Covers the extraction behaviour required by R2.4, R2.8, and R14.1:

- Surya OCR + Llama 3.1 8B legal-vocabulary correction (exercised through an
  injected fake OCR engine and a deterministic fake corrector so neither Surya
  nor a running Ollama server is needed).
- Per-page routing for mixed native/scanned PDFs merged in page order (R2.8).
- Multilingual support: English, Thai, Portuguese, and Hindi scans (R14.1).

The character-offset fidelity invariant (Property 7 / R2.6) and hierarchy
conformance (Property 8 / R2.5, R2.8) are asserted on concrete examples here;
the exhaustive property-based versions live in tasks 4.5/4.6 and the Surya OCR
*integration* test is task 4.8 (out of scope for this task).
"""

from __future__ import annotations

from datetime import date

import pytest

from aegis.extraction import (
    LEGAL_CORRECTION_PROMPT,
    SUPPORTED_OCR_LANGUAGES,
    OcrPage,
    PageSegments,
    ScannedPdfExtractor,
    Segment,
    correct_ocr_pages,
    extract_mixed_pdf,
    extract_scanned_pdf,
    extract_scanned_pdf_document,
    make_llm_corrector,
    merge_pdf_pages,
)
from aegis.models.document import StructuredDocument, StructuredNode
from aegis.models.enums import DocFormat, DocStatus, NodeKind
from aegis.models.provenance import TemporalMetadata

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _iter_nodes(nodes: list[StructuredNode]):
    """Yield every node in a structure tree (pre-order)."""
    for node in nodes:
        yield node
        yield from _iter_nodes(node.children)


def _assert_offsets_faithful(buffer: str, nodes: list[StructuredNode]) -> None:
    """Every node's text is the exact buffer slice between its offsets (R2.6)."""
    for node in _iter_nodes(nodes):
        assert 0 <= node.char_offset_start <= node.char_offset_end <= len(buffer)
        assert buffer[node.char_offset_start : node.char_offset_end] == node.text


def _find(nodes: list[StructuredNode], kind: NodeKind) -> list[StructuredNode]:
    return [n for n in _iter_nodes(nodes) if n.kind == kind]


def _temporal() -> TemporalMetadata:
    return TemporalMetadata(
        enactment_date=date(2019, 5, 27),
        last_amended_date=None,
        status=DocStatus.IN_FORCE,
    )


def _identity_corrector(text: str) -> str:
    """A corrector that returns OCR text unchanged (no LLM contacted)."""
    return text


# A fake Surya OCR engine: returns fixed pages so no Surya install is needed.
def _fake_ocr_engine(_pdf_bytes: bytes, _language: str) -> list[OcrPage]:
    return [
        OcrPage(
            page_number=0,
            lines=(
                "PART II LEGAL RECOGNITION",
                "5. Legal recognition of electronic records",
            ),
        ),
        OcrPage(
            page_number=1,
            lines=(
                "(1) Information shall not be denied legal effect solely because "
                "it is in electronic form.",
                "(a) the prescribed requirements are satisfied.",
            ),
        ),
    ]


# --------------------------------------------------------------------------- #
# Supported languages and correction prompt (R2.4, R14.1)
# --------------------------------------------------------------------------- #


def test_supported_languages_cover_required_set() -> None:
    # R14.1: English, Thai, Portuguese, and Hindi must all be processable.
    required = {"en", "th", "pt", "hi"}
    assert set(SUPPORTED_OCR_LANGUAGES) == required


def test_correction_prompt_forbids_translation_and_summary() -> None:
    # The legal-vocab pass must only correct OCR noise, never alter content.
    lowered = LEGAL_CORRECTION_PROMPT.lower()
    assert "do not translate" in lowered
    assert "correct" in lowered


# --------------------------------------------------------------------------- #
# Legal-vocabulary LLM correction pass (R2.4)
# --------------------------------------------------------------------------- #


class _FakeBackbone:
    """A fake LLMBackbone capturing prompts and returning canned corrections."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.calls: list[tuple[str, str]] = []

    def generate(self, role, prompt: str):  # noqa: ANN001 - test double
        self.calls.append((str(role), prompt))
        # Echo the configured correction for whichever payload was sent.
        for needle, corrected in self.mapping.items():
            if needle in prompt:
                return {"response": corrected}
        return {"response": ""}


def test_make_llm_corrector_applies_backbone_correction() -> None:
    backbone = _FakeBackbone({"informaton": "information"})
    correct = make_llm_corrector(backbone)
    out = correct("legal informaton in electronic form")
    assert out == "information"
    # The fixed legal-correction prompt is sent to the classifier model.
    assert backbone.calls
    role, prompt = backbone.calls[0]
    assert LEGAL_CORRECTION_PROMPT in prompt


def test_make_llm_corrector_skips_blank_text_without_calling_model() -> None:
    backbone = _FakeBackbone({})
    correct = make_llm_corrector(backbone)
    assert correct("   \n\t ") == "   \n\t "
    assert backbone.calls == []


def test_make_llm_corrector_falls_back_to_input_on_empty_response() -> None:
    backbone = _FakeBackbone({})  # always returns empty text
    correct = make_llm_corrector(backbone)
    original = "(1) The original OCR text is preserved."
    assert correct(original) == original


# --------------------------------------------------------------------------- #
# OCR pages -> page-ordered segments (R2.4, R2.8)
# --------------------------------------------------------------------------- #


def test_correct_ocr_pages_orders_by_page_number() -> None:
    pages = [
        OcrPage(page_number=2, lines=("third",)),
        OcrPage(page_number=0, lines=("first",)),
        OcrPage(page_number=1, lines=("second",)),
    ]
    segments = correct_ocr_pages(pages, corrector=_identity_corrector)
    assert [s.text for s in segments] == ["first", "second", "third"]


def test_correct_ocr_pages_runs_corrector_per_page() -> None:
    seen: list[str] = []

    def recording(text: str) -> str:
        seen.append(text)
        return text.replace("infinal", "in final")

    pages = [OcrPage(page_number=0, lines=("recognized infinal form",))]
    segments = correct_ocr_pages(pages, corrector=recording)
    assert seen == ["recognized infinal form"]
    assert segments[0].text == "recognized in final form"


def test_ocr_page_text_prefers_lines_then_falls_back_to_text() -> None:
    assert OcrPage(page_number=0, lines=("a", "b")).page_text() == "a\nb"
    assert OcrPage(page_number=0, text="whole page").page_text() == "whole page"


# --------------------------------------------------------------------------- #
# Scanned-PDF extraction end-to-end (R2.4, R2.5, R2.6)
# --------------------------------------------------------------------------- #


def test_extract_scanned_pdf_builds_legal_hierarchy() -> None:
    result = extract_scanned_pdf(
        b"%PDF-scan",
        title="Electronic Transactions Act",
        ocr_engine=_fake_ocr_engine,
        corrector=_identity_corrector,
    )
    assert result.doc_format is DocFormat.SCANNED_PDF
    assert result.title == "Electronic Transactions Act"
    assert [n.identifier for n in _find(result.structure, NodeKind.PART)] == ["II"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["5"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SUBSECTION)] == ["1"]
    assert [n.identifier for n in _find(result.structure, NodeKind.CLAUSE)] == ["a"]


def test_extract_scanned_pdf_offsets_are_faithful() -> None:
    result = extract_scanned_pdf(
        b"%PDF-scan",
        title="Act",
        ocr_engine=_fake_ocr_engine,
        corrector=_identity_corrector,
    )
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_extract_scanned_pdf_applies_correction_pass() -> None:
    def ocr_with_noise(_b: bytes, _lang: str) -> list[OcrPage]:
        return [OcrPage(page_number=0, lines=("(1) electronic recoros are valid",))]

    def fix_recoros(text: str) -> str:
        return text.replace("recoros", "records")

    result = extract_scanned_pdf(
        b"%PDF-scan", ocr_engine=ocr_with_noise, corrector=fix_recoros
    )
    assert "records" in result.normalized_text
    assert "recoros" not in result.normalized_text


# --------------------------------------------------------------------------- #
# OCR quality CER surfaced on the scanned ExtractionResult (brief §0.5, R12)
# --------------------------------------------------------------------------- #


def test_extract_scanned_pdf_reports_zero_cer_for_noop_corrector() -> None:
    """A corrector that changes nothing yields a raw-vs-corrected CER of 0.0."""
    result = extract_scanned_pdf(
        b"%PDF-scan",
        title="Act",
        ocr_engine=_fake_ocr_engine,
        corrector=_identity_corrector,
    )
    assert result.ocr_quality_cer == 0.0
    assert 0.0 <= result.ocr_quality_cer <= 1.0


def test_extract_scanned_pdf_reports_positive_cer_when_correction_rewrites() -> None:
    """A noisy OCR + a corrector that fixes it yields a CER strictly above 0."""

    def ocr_with_noise(_b: bytes, _lang: str) -> list[OcrPage]:
        return [
            OcrPage(
                page_number=0,
                lines=(
                    "5. Legal recognition of electronic recoros",
                    "(1) An 0rganisation shall not deny legal effect to a recoro.",
                ),
            )
        ]

    def fix_noise(text: str) -> str:
        return text.replace("recoros", "records").replace("recoro", "record").replace(
            "0rganisation", "organisation"
        )

    result = extract_scanned_pdf(
        b"%PDF-scan", ocr_engine=ocr_with_noise, corrector=fix_noise
    )
    # The correction had to rewrite characters, so the CER is positive and bounded.
    assert result.ocr_quality_cer is not None
    assert 0.0 < result.ocr_quality_cer <= 1.0
    # And the noise did not survive into the canonical buffer.
    assert "records" in result.normalized_text
    assert "0rganisation" not in result.normalized_text


def test_correct_ocr_pages_with_cer_matches_segment_only_path() -> None:
    """correct_ocr_pages_with_cer returns the same segments plus a CER in [0,1]."""
    from aegis.extraction.scanned_pdf_extractor import correct_ocr_pages_with_cer

    pages = [
        OcrPage(page_number=0, lines=("(1) electronic recoros are valid",)),
    ]

    def fix(text: str) -> str:
        return text.replace("recoros", "records")

    segments_only = correct_ocr_pages(pages, corrector=fix)
    segments, cer = correct_ocr_pages_with_cer(pages, corrector=fix)
    assert [s.text for s in segments] == [s.text for s in segments_only]
    assert cer is not None and 0.0 < cer <= 1.0


def test_correct_ocr_pages_with_cer_no_pages_returns_none() -> None:
    """No OCR pages => CER is None (distinguishes 'no OCR' from 'clean OCR')."""
    from aegis.extraction.scanned_pdf_extractor import correct_ocr_pages_with_cer

    segments, cer = correct_ocr_pages_with_cer([], corrector=_identity_corrector)
    assert segments == []
    assert cer is None


def test_extract_scanned_pdf_document_wraps_structured_document() -> None:
    doc = extract_scanned_pdf_document(
        b"%PDF-scan",
        document_id="doc-scan-1",
        jurisdiction="Thailand",
        source_url="https://www.ratchakitcha.soc.go.th/DATA/PDF/2562/A/069/T_0010.PDF",
        sha256="b" * 64,
        temporal=_temporal(),
        ocr_engine=_fake_ocr_engine,
        corrector=_identity_corrector,
    )
    assert isinstance(doc, StructuredDocument)
    assert doc.doc_format is DocFormat.SCANNED_PDF
    assert doc.document_id == "doc-scan-1"
    _assert_offsets_faithful(doc.normalized_text, doc.structure)


# --------------------------------------------------------------------------- #
# Multilingual support (R14.1)
# --------------------------------------------------------------------------- #


def test_extract_scanned_pdf_processes_each_supported_language() -> None:
    # Per-language samples: a section line plus a subsection body line.
    samples: dict[str, tuple[str, str]] = {
        "en": ("5. Electronic records", "(1) Records have legal effect."),
        "th": ("5. บันทึกอิเล็กทรอนิกส์", "(1) บันทึกมีผลทางกฎหมาย"),
        "pt": ("5. Registos eletronicos", "(1) Os registos tem efeito legal."),
        "hi": ("5. इलेक्ट्रॉनिक अभिलेख", "(1) अभिलेखों का कानूनी प्रभाव है।"),
    }
    captured_langs: list[str] = []

    for lang, (header, body) in samples.items():
        def ocr(_b: bytes, language: str, _h=header, _y=body) -> list[OcrPage]:
            captured_langs.append(language)
            return [OcrPage(page_number=0, lines=(_h, _y))]

        result = extract_scanned_pdf(
            b"%PDF-scan", language=lang, ocr_engine=ocr, corrector=_identity_corrector
        )
        assert result.language == lang
        # The original-language text is preserved verbatim in the buffer.
        assert header.split(maxsplit=1)[1] in result.normalized_text or header in result.normalized_text
        # Every node is tagged with the document language (R14.1).
        assert all(n.language == lang for n in _iter_nodes(result.structure))

    # The language hint flows through to the OCR engine for each language.
    assert captured_langs == ["en", "th", "pt", "hi"]


# --------------------------------------------------------------------------- #
# Mixed-mode merge in page order (R2.8, Property 8)
# --------------------------------------------------------------------------- #


def test_merge_pdf_pages_preserves_page_order() -> None:
    pages = [
        PageSegments(
            page_number=2,
            doc_format=DocFormat.NATIVE_PDF,
            segments=(Segment(text="3. Gamma provision text here."),),
        ),
        PageSegments(
            page_number=0,
            doc_format=DocFormat.NATIVE_PDF,
            segments=(Segment(text="1. Alpha provision text here."),),
        ),
        PageSegments(
            page_number=1,
            doc_format=DocFormat.SCANNED_PDF,
            segments=(Segment(text="2. Beta provision text here."),),
        ),
    ]
    result = merge_pdf_pages(pages, title="Mixed Act")
    text = result.normalized_text
    assert text.index("Alpha") < text.index("Beta") < text.index("Gamma")
    # Any scanned page makes the merged document a SCANNED_PDF.
    assert result.doc_format is DocFormat.SCANNED_PDF


def test_merge_pdf_pages_all_native_reports_native() -> None:
    pages = [
        PageSegments(
            page_number=0,
            doc_format=DocFormat.NATIVE_PDF,
            segments=(Segment(text="1. Only native page content."),),
        ),
    ]
    result = merge_pdf_pages(pages)
    assert result.doc_format is DocFormat.NATIVE_PDF


def test_extract_mixed_pdf_routes_pages_and_merges_in_order() -> None:
    # Page 0 is native, page 1 is scanned.
    page_formats = [DocFormat.NATIVE_PDF, DocFormat.SCANNED_PDF]

    def native_page_extractor(_pdf: bytes, page_number: int):
        assert page_number == 0  # only the native page reaches here
        return [Segment(text="PART I PRELIMINARY", label="section_header"),
                Segment(text="1. Short title and commencement.")]

    def ocr(_b: bytes, _lang: str) -> list[OcrPage]:
        return [
            # OCR returns all pages; only the scanned page (1) is consumed.
            OcrPage(page_number=0, lines=("native page ignored",)),
            OcrPage(page_number=1, lines=("(1) Scanned subsection body text.",)),
        ]

    result = extract_mixed_pdf(
        b"%PDF-mixed",
        page_formats=page_formats,
        native_page_extractor=native_page_extractor,
        ocr_engine=ocr,
        corrector=_identity_corrector,
        title="Mixed Mode Act",
    )

    text = result.normalized_text
    # Native page-0 content precedes scanned page-1 content (page order, R2.8).
    assert text.index("Short title") < text.index("Scanned subsection")
    # The native OCR page must NOT leak in (it was routed to the native path).
    assert "native page ignored" not in text
    # Mixed document with a scanned page is reported as SCANNED_PDF.
    assert result.doc_format is DocFormat.SCANNED_PDF
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_extract_mixed_pdf_skips_ocr_when_no_scanned_pages() -> None:
    def native_page_extractor(_pdf: bytes, page_number: int):
        return [Segment(text=f"{page_number + 1}. Native section {page_number}.")]

    def failing_ocr(_b: bytes, _lang: str):
        raise AssertionError("OCR must not run when there are no scanned pages")

    result = extract_mixed_pdf(
        b"%PDF-native-only",
        page_formats=[DocFormat.NATIVE_PDF, DocFormat.NATIVE_PDF],
        native_page_extractor=native_page_extractor,
        ocr_engine=failing_ocr,
        corrector=_identity_corrector,
    )
    assert result.doc_format is DocFormat.NATIVE_PDF
    assert "Native section 0" in result.normalized_text
    assert "Native section 1" in result.normalized_text


def test_extract_mixed_pdf_rejects_unsupported_page_route() -> None:
    def native_page_extractor(_pdf: bytes, _page_number: int):
        return []

    with pytest.raises(ValueError, match="unsupported route"):
        extract_mixed_pdf(
            b"%PDF",
            page_formats=[DocFormat.HTML],
            native_page_extractor=native_page_extractor,
            ocr_engine=_fake_ocr_engine,
            corrector=_identity_corrector,
        )


# --------------------------------------------------------------------------- #
# ScannedPdfExtractor protocol adapter (R2.4)
# --------------------------------------------------------------------------- #


def test_scanned_pdf_extractor_adapter_returns_structure() -> None:
    extractor = ScannedPdfExtractor(
        ocr_engine=_fake_ocr_engine, corrector=_identity_corrector
    )
    nodes = extractor.parse(b"%PDF-scan")
    assert len(nodes) == 1
    assert nodes[0].kind is NodeKind.ACT
    # The per-call language override is honoured.
    nodes_th = extractor.parse(b"%PDF-scan", lang="th")
    assert all(n.language == "th" for n in _iter_nodes(nodes_th))
