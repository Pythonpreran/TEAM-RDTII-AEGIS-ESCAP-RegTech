"""Unit tests for the scanned-PDF extractor and mixed-mode merge (task 4.7).

Covers R2.4, R2.8, R14.1 with both injected (fake) heavy dependencies so no
Surya / Ollama install is required:

- Surya OCR + Llama legal-vocabulary correction reduced to a single canonical
  buffer with exact substring offsets (reusing ``build_extraction_result``).
- Per-page routing of mixed native/scanned PDFs merged in page order (R2.8).
- Multilingual (en/th/pt/hi) language tagging end-to-end (R14.1).

The character-offset fidelity invariant (Property 7 / R2.6) and hierarchy /
order preservation (Property 8 / R2.5, R2.8) are checked on concrete examples;
the exhaustive property-based versions live in tasks 4.5/4.6.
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


def _fake_ocr(pages: list[OcrPage]):
    """Build a fake OCR engine returning ``pages`` regardless of input bytes."""

    def _engine(_pdf_bytes: bytes, _language: str) -> list[OcrPage]:
        return list(pages)

    return _engine


def _identity_corrector(text: str) -> str:
    return text


# Two-page scanned act: section/subsection on page 0, a clause on page 1.
_SCANNED_PAGES = [
    OcrPage(
        page_number=0,
        lines=(
            "Personal Data Protection Act",
            "PART III COLLECTION OF DATA",
            "13. Consent required",
            "(1) An organisation shall obtain consent before collecting data.",
        ),
    ),
    OcrPage(
        page_number=1,
        lines=("(a) consent may be withdrawn at any time on notice.",),
    ),
]


# --------------------------------------------------------------------------- #
# correct_ocr_pages: page order + correction applied
# --------------------------------------------------------------------------- #


def test_correct_ocr_pages_preserves_page_order_and_applies_correction() -> None:
    pages = [
        OcrPage(page_number=1, lines=("second page line",)),
        OcrPage(page_number=0, lines=("first page line",)),
    ]
    segments = correct_ocr_pages(pages, corrector=str.upper)
    texts = [s.text for s in segments]
    # Sorted by page_number: page 0 before page 1.
    assert texts == ["FIRST PAGE LINE", "SECOND PAGE LINE"]


def test_correct_ocr_pages_uses_text_when_no_lines() -> None:
    pages = [OcrPage(page_number=0, text="line one\nline two")]
    segments = correct_ocr_pages(pages, corrector=_identity_corrector)
    assert [s.text for s in segments] == ["line one", "line two"]


# --------------------------------------------------------------------------- #
# extract_scanned_pdf (R2.4, R2.5, R2.6)
# --------------------------------------------------------------------------- #


def test_extract_scanned_pdf_builds_hierarchy_with_correction() -> None:
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned image",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_ocr(_SCANNED_PAGES),
        corrector=_identity_corrector,
    )

    assert result.doc_format is DocFormat.SCANNED_PDF
    assert [n.identifier for n in _find(result.structure, NodeKind.PART)] == ["III"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["13"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SUBSECTION)] == ["1"]
    assert [n.identifier for n in _find(result.structure, NodeKind.CLAUSE)] == ["a"]


def test_extract_scanned_pdf_offsets_are_faithful() -> None:
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned",
        ocr_engine=_fake_ocr(_SCANNED_PAGES),
        corrector=_identity_corrector,
    )
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_extract_scanned_pdf_applies_legal_correction_pass() -> None:
    """The corrector transforms OCR noise before assembly (R2.4)."""

    def _fix(text: str) -> str:
        # Simulate a legal-vocabulary fix: "0rganisation" -> "Organisation".
        return text.replace("0rganisation", "Organisation")

    pages = [OcrPage(page_number=0, lines=("13. The 0rganisation shall comply.",))]
    result = extract_scanned_pdf(
        b"%PDF", ocr_engine=_fake_ocr(pages), corrector=_fix
    )
    assert "Organisation" in result.normalized_text
    assert "0rganisation" not in result.normalized_text


@pytest.mark.parametrize("language", sorted(SUPPORTED_OCR_LANGUAGES))
def test_extract_scanned_pdf_supports_each_language(language: str) -> None:
    """English, Thai, Portuguese, and Hindi scans are all processed (R14.1)."""
    pages = [OcrPage(page_number=0, lines=("1. Sample provision text.",))]
    result = extract_scanned_pdf(
        b"%PDF", language=language, ocr_engine=_fake_ocr(pages), corrector=_identity_corrector
    )
    # Every emitted node is tagged with the document language.
    assert all(node.language == language for node in _iter_nodes(result.structure))


def test_extract_scanned_pdf_document_wraps_structured_document() -> None:
    doc = extract_scanned_pdf_document(
        b"%PDF scanned",
        document_id="doc-scan-1",
        jurisdiction="Singapore",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012/scan",
        sha256="b" * 64,
        temporal=_temporal(),
        ocr_engine=_fake_ocr(_SCANNED_PAGES),
        corrector=_identity_corrector,
    )
    assert isinstance(doc, StructuredDocument)
    assert doc.doc_format is DocFormat.SCANNED_PDF
    assert doc.document_id == "doc-scan-1"
    _assert_offsets_faithful(doc.normalized_text, doc.structure)


def test_language_hint_reaches_ocr_engine() -> None:
    """The language hint flows into the OCR engine call (R14.1)."""
    seen: list[str] = []

    def _engine(_pdf_bytes: bytes, language: str) -> list[OcrPage]:
        seen.append(language)
        return [OcrPage(page_number=0, lines=("1. text",))]

    extract_scanned_pdf(b"%PDF", language="th", ocr_engine=_engine, corrector=_identity_corrector)
    assert seen == ["th"]


# --------------------------------------------------------------------------- #
# make_llm_corrector (R2.4) - exercised with a fake backbone
# --------------------------------------------------------------------------- #


class _FakeBackbone:
    """Records generate() calls and returns a canned corrected response."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, role, prompt: str):  # noqa: ANN001 - test double
        self.calls.append((str(role), prompt))
        return {"response": self.reply}


def test_make_llm_corrector_uses_backbone_and_prompt() -> None:
    backbone = _FakeBackbone(reply="13. The Organisation shall comply.")
    correct = make_llm_corrector(backbone)  # type: ignore[arg-type]
    out = correct("13. The 0rganisation shall comply.")
    assert out == "13. The Organisation shall comply."
    # The fixed legal-vocabulary prompt is prepended to the page text.
    (_, prompt), = backbone.calls
    assert prompt.startswith(LEGAL_CORRECTION_PROMPT)
    assert "0rganisation" in prompt


def test_make_llm_corrector_skips_blank_text() -> None:
    backbone = _FakeBackbone(reply="should not be used")
    correct = make_llm_corrector(backbone)  # type: ignore[arg-type]
    assert correct("   \n  ") == "   \n  "
    assert backbone.calls == []


def test_make_llm_corrector_falls_back_to_original_on_empty_reply() -> None:
    backbone = _FakeBackbone(reply="   ")
    correct = make_llm_corrector(backbone)  # type: ignore[arg-type]
    assert correct("original text") == "original text"


# --------------------------------------------------------------------------- #
# merge_pdf_pages (R2.8)
# --------------------------------------------------------------------------- #


def test_merge_pdf_pages_orders_by_page_number() -> None:
    pages = [
        PageSegments(
            page_number=1,
            doc_format=DocFormat.SCANNED_PDF,
            segments=(Segment(text="2. Second section"),),
        ),
        PageSegments(
            page_number=0,
            doc_format=DocFormat.NATIVE_PDF,
            segments=(Segment(text="1. First section"),),
        ),
    ]
    result = merge_pdf_pages(pages, title="Mixed Act", language="en")
    text = result.normalized_text
    assert text.index("First section") < text.index("Second section")
    # Any scanned page makes the merged document SCANNED_PDF.
    assert result.doc_format is DocFormat.SCANNED_PDF


def test_merge_pdf_pages_all_native_is_native_format() -> None:
    pages = [
        PageSegments(
            page_number=0,
            doc_format=DocFormat.NATIVE_PDF,
            segments=(Segment(text="1. Alpha"),),
        ),
    ]
    result = merge_pdf_pages(pages)
    assert result.doc_format is DocFormat.NATIVE_PDF


# --------------------------------------------------------------------------- #
# extract_mixed_pdf - per-page routing + page-order merge (R2.8)
# --------------------------------------------------------------------------- #


def test_extract_mixed_pdf_routes_each_page_and_merges_in_order() -> None:
    # Page 0 is native; page 1 is scanned.
    page_formats = [DocFormat.NATIVE_PDF, DocFormat.SCANNED_PDF]

    def _native_page(_pdf_bytes: bytes, page_number: int):
        assert page_number == 0  # only the native page is routed here
        return [
            Segment(text="PART I PRELIMINARY", label="section_header"),
            Segment(text="1. Short title", label="section_header"),
        ]

    scanned_pages = [
        OcrPage(page_number=1, lines=("2. Interpretation", "(1) In this Act...")),
    ]

    result = extract_mixed_pdf(
        b"%PDF mixed",
        page_formats=page_formats,
        native_page_extractor=_native_page,
        ocr_engine=_fake_ocr(scanned_pages),
        corrector=_identity_corrector,
        language="en",
        title="Mixed-Mode Act",
    )

    # Both native (PART I / s.1) and scanned (s.2 / subsection) pages present.
    assert [n.identifier for n in _find(result.structure, NodeKind.PART)] == ["I"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["1", "2"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SUBSECTION)] == ["1"]

    # Native page-0 content precedes scanned page-1 content (page order, R2.8).
    text = result.normalized_text
    assert text.index("Short title") < text.index("Interpretation")
    # A scanned page is involved, so the merged format is SCANNED_PDF.
    assert result.doc_format is DocFormat.SCANNED_PDF
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_extract_mixed_pdf_all_native_skips_ocr() -> None:
    """When no page is scanned, the OCR engine is never invoked."""
    ocr_called = False

    def _engine(_pdf_bytes: bytes, _language: str):
        nonlocal ocr_called
        ocr_called = True
        return []

    def _native_page(_pdf_bytes: bytes, page_number: int):
        return [Segment(text=f"{page_number + 1}. Section text")]

    result = extract_mixed_pdf(
        b"%PDF",
        page_formats=[DocFormat.NATIVE_PDF, DocFormat.NATIVE_PDF],
        native_page_extractor=_native_page,
        ocr_engine=_engine,
        corrector=_identity_corrector,
    )
    assert ocr_called is False
    assert result.doc_format is DocFormat.NATIVE_PDF
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["1", "2"]


def test_extract_mixed_pdf_rejects_unsupported_page_route() -> None:
    with pytest.raises(ValueError, match="unsupported route"):
        extract_mixed_pdf(
            b"%PDF",
            page_formats=[DocFormat.HTML],
            native_page_extractor=lambda _b, _n: [],
            ocr_engine=_fake_ocr([]),
            corrector=_identity_corrector,
        )


# --------------------------------------------------------------------------- #
# ScannedPdfExtractor protocol adapter (R2.4)
# --------------------------------------------------------------------------- #


def test_scanned_pdf_extractor_adapter_parse() -> None:
    extractor = ScannedPdfExtractor(
        ocr_engine=_fake_ocr(_SCANNED_PAGES), corrector=_identity_corrector
    )
    nodes = extractor.parse(b"%PDF scanned")
    assert len(nodes) == 1
    assert nodes[0].kind is NodeKind.ACT


def test_scanned_pdf_extractor_adapter_ocr_and_correct() -> None:
    extractor = ScannedPdfExtractor(
        ocr_engine=_fake_ocr(_SCANNED_PAGES), corrector=str.upper
    )
    pages = extractor._ocr(b"%PDF", "en")
    assert [p.page_number for p in pages] == [0, 1]
    assert extractor._llm_correct("lower") == "LOWER"
