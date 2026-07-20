"""Integration test for OCR + legal-vocabulary LLM correction (task 4.8).

**Validates: Requirements 2.4**

R2.4 requires that *where a document is a scanned PDF*, the Extraction Engine
extracts text using **Surya OCR followed by a legal-vocabulary LLM correction
pass** (Llama 3.1 8B). This test exercises :func:`extract_scanned_pdf`
end-to-end across the whole scanned path — OCR ``→`` correction ``→`` page-order
merge ``→`` legal-hierarchy assembly with faithful offsets — wiring the two heavy
production dependencies to injected test doubles:

- a **fake OCR engine** standing in for Surya. It returns the recognised text of
  a multi-page scanned statute *with realistic OCR noise* (misrecognised
  characters, broken legal vocabulary), keyed by page so merge order is
  observable. No Surya / ``pdf2image`` install is needed.
- a **deterministic corrector** standing in for the Llama 3.1 8B legal-vocabulary
  pass. It repairs the OCR noise using a fixed legal-vocabulary map, never
  translating, adding, or removing content — exactly the contract the real LLM
  pass must honour so the downstream verbatim/offset guarantees still hold.

Unlike the per-function unit tests (tasks 4.7), this test asserts the *combined*
behaviour of the full scanned pipeline on a realistic noisy fixture: that the
correction pass is actually applied before assembly, that the emitted output is
a well-formed ``Act > Part > Section > Subsection > Clause`` hierarchy, that
every node's text is an exact slice of the single canonical buffer (Property 7 /
R2.6), and that the same pipeline persists into a :class:`StructuredDocument`.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import pytest

from aegis.extraction import (
    OcrPage,
    extract_scanned_pdf,
    extract_scanned_pdf_document,
)
from aegis.models.document import StructuredDocument, StructuredNode
from aegis.models.enums import DocFormat, DocStatus, NodeKind
from aegis.models.provenance import TemporalMetadata

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Test doubles: fake Surya OCR engine + fake Llama legal-vocabulary corrector
# --------------------------------------------------------------------------- #

# A two-page scanned Personal Data Protection Act fixture *as Surya would emit
# it*: the recognised lines carry realistic OCR noise — "0rganisation" (zero for
# O), "consant"/"coliecting" misspellings, and a mojibake section heading — that
# the legal-vocabulary pass must repair before assembly. Page 0 holds the part,
# section and a subsection; page 1 holds a trailing clause, so the merge order
# (R2.8) is observable in the final hierarchy.
_SCANNED_OCR_PAGES: list[OcrPage] = [
    OcrPage(
        page_number=0,
        lines=(
            "Personal Data Protection Act",
            "PART VI COLLECTlON OF PERSONAL DATA",
            "13. Consant required befnre collection",
            "(1) An 0rganisation shall not coliect personal data about an "
            "individual unless the individual gives consant.",
        ),
    ),
    OcrPage(
        page_number=1,
        lines=(
            "(a) consant given under subsection (1) may be withdrawn at any time "
            "by giving reasonable notice to the 0rganisation.",
        ),
    ),
]


# The fixed legal-vocabulary correction map applied by the fake Llama 3.1 8B
# pass. Each entry repairs a specific OCR error class; nothing is translated,
# added, or removed, so the corrected text stays faithful to the scan.
_LEGAL_VOCAB_FIXES: dict[str, str] = {
    "0rganisation": "organisation",
    "COLLECTlON": "COLLECTION",
    "Consant": "Consent",
    "consant": "consent",
    "coliect": "collect",
    "befnre": "before",
}


def _fake_surya_ocr(pages: list[OcrPage]):
    """Return a fake Surya OCR engine emitting ``pages`` for any input bytes.

    Records the language hint it was invoked with so the test can assert the
    multilingual routing reaches the OCR engine (R14.1).
    """
    seen_languages: list[str] = []

    def _engine(_pdf_bytes: bytes, language: str) -> list[OcrPage]:
        seen_languages.append(language)
        return list(pages)

    _engine.seen_languages = seen_languages  # type: ignore[attr-defined]
    return _engine


def _legal_vocab_corrector(text: str) -> str:
    """Deterministic stand-in for the Llama 3.1 8B legal-vocabulary pass (R2.4).

    Applies the fixed :data:`_LEGAL_VOCAB_FIXES` map to repair OCR noise. It only
    *corrects* — it never translates, summarises, adds, or drops content — so the
    corrected text remains an OCR-faithful rendering of the scan.
    """
    corrected = text
    for wrong, right in _LEGAL_VOCAB_FIXES.items():
        corrected = corrected.replace(wrong, right)
    return corrected


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _iter_nodes(nodes: list[StructuredNode]) -> Iterator[StructuredNode]:
    """Yield every node in the structure tree in pre-order."""
    for node in nodes:
        yield node
        yield from _iter_nodes(node.children)


def _find(nodes: list[StructuredNode], kind: NodeKind) -> list[StructuredNode]:
    return [n for n in _iter_nodes(nodes) if n.kind == kind]


def _assert_offsets_faithful(buffer: str, nodes: list[StructuredNode]) -> None:
    """Every node's text is the exact buffer slice between its offsets (R2.6)."""
    for node in _iter_nodes(nodes):
        assert 0 <= node.char_offset_start <= node.char_offset_end <= len(buffer)
        assert buffer[node.char_offset_start : node.char_offset_end] == node.text


# --------------------------------------------------------------------------- #
# Surya OCR + correction end-to-end → structured legal hierarchy (R2.4)
# --------------------------------------------------------------------------- #


def test_scanned_pipeline_yields_corrected_legal_hierarchy() -> None:
    """OCR → legal-vocab correction → assembly emits a clean legal hierarchy (R2.4)."""
    ocr_engine = _fake_surya_ocr(_SCANNED_OCR_PAGES)

    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned-image-only PDPA",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=ocr_engine,
        corrector=_legal_vocab_corrector,
    )

    # The scanned path is the one that ran.
    assert result.doc_format is DocFormat.SCANNED_PDF
    assert result.language == "en"
    assert ocr_engine.seen_languages == ["en"]  # type: ignore[attr-defined]

    # The structured output conforms to the legal hierarchy across both pages
    # (Property 8 / R2.5): the part, section, subsection from page 0 and the
    # clause from page 1 all appear with their identifiers.
    assert [n.identifier for n in _find(result.structure, NodeKind.PART)] == ["VI"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["13"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SUBSECTION)] == ["1"]
    assert [n.identifier for n in _find(result.structure, NodeKind.CLAUSE)] == ["a"]

    # The hierarchy is rooted in a single ACT node carrying the document title.
    roots = result.structure
    assert len(roots) == 1
    assert roots[0].kind is NodeKind.ACT
    assert roots[0].title == "Personal Data Protection Act"


def test_legal_vocabulary_correction_pass_is_applied_before_assembly() -> None:
    """OCR noise is repaired by the correction pass, not carried into output (R2.4)."""
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_surya_ocr(_SCANNED_OCR_PAGES),
        corrector=_legal_vocab_corrector,
    )

    buffer = result.normalized_text
    # Corrected legal vocabulary is present...
    assert "organisation" in buffer
    assert "consent" in buffer
    assert "collect personal data" in buffer
    assert "COLLECTION OF PERSONAL DATA" in buffer
    # ...and none of the raw OCR noise survived into the canonical buffer.
    for noise in _LEGAL_VOCAB_FIXES:
        assert noise not in buffer


def test_scanned_pipeline_offsets_are_faithful_to_canonical_buffer() -> None:
    """Every node's text is an exact slice of the single canonical buffer (R2.6)."""
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_surya_ocr(_SCANNED_OCR_PAGES),
        corrector=_legal_vocab_corrector,
    )
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_scanned_pages_merge_in_page_order() -> None:
    """Page-0 content precedes page-1 content in the merged buffer (R2.8)."""
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_surya_ocr(_SCANNED_OCR_PAGES),
        corrector=_legal_vocab_corrector,
    )
    buffer = result.normalized_text
    # The section (page 0) appears before the trailing clause (page 1).
    assert buffer.index("Consent required") < buffer.index("withdrawn at any time")


def test_scanned_pipeline_reports_ocr_quality_cer() -> None:
    """The noisy scan + legal-vocab correction surfaces a CER in (0, 1] (brief §0.5).

    The fixture carries realistic OCR noise ("0rganisation", "consant", ...) that
    the corrector repairs, so the raw-vs-corrected CER the scanned path computes
    must be strictly positive (the correction rewrote characters) and bounded.
    """
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_surya_ocr(_SCANNED_OCR_PAGES),
        corrector=_legal_vocab_corrector,
    )
    assert result.ocr_quality_cer is not None
    assert 0.0 < result.ocr_quality_cer <= 1.0
    # OCR < 5% CER is the judges' target; this clean fixture clears it easily.
    assert result.ocr_quality_cer < 0.05


def test_scanned_pipeline_reports_zero_cer_when_correction_is_noop() -> None:
    """An identity corrector (nothing to fix) reports a CER of exactly 0.0."""
    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned",
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_surya_ocr(_SCANNED_OCR_PAGES),
        corrector=lambda text: text,
    )
    assert result.ocr_quality_cer == 0.0


def test_scanned_pipeline_persists_to_structured_document() -> None:
    """The same OCR+correction pipeline persists into a StructuredDocument (R2.4)."""
    doc = extract_scanned_pdf_document(
        b"%PDF-1.4 scanned",
        document_id="sg-pdpa-scan-13",
        jurisdiction="Singapore",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012/scanned",
        sha256="c" * 64,
        temporal=TemporalMetadata(
            enactment_date=date(2012, 10, 15),
            last_amended_date=date(2020, 11, 2),
            status=DocStatus.IN_FORCE,
        ),
        language="en",
        title="Personal Data Protection Act",
        ocr_engine=_fake_surya_ocr(_SCANNED_OCR_PAGES),
        corrector=_legal_vocab_corrector,
    )

    assert isinstance(doc, StructuredDocument)
    assert doc.doc_format is DocFormat.SCANNED_PDF
    assert doc.document_id == "sg-pdpa-scan-13"
    assert doc.jurisdiction == "Singapore"
    # The persisted document carries the corrected text and faithful offsets.
    assert "organisation" in doc.normalized_text
    assert "0rganisation" not in doc.normalized_text
    _assert_offsets_faithful(doc.normalized_text, doc.structure)


@pytest.mark.parametrize(
    ("language", "section_line", "body_line"),
    [
        ("en", "5. Electronic records", "(1) Records have legal effect."),
        ("th", "5. บันทึกอิเล็กทรอนิกส์", "(1) บันทึกมีผลทางกฎหมาย"),
        ("pt", "5. Registos eletronicos", "(1) Os registos tem efeito legal."),
        ("hi", "5. इलेक्ट्रॉनिक अभिलेख", "(1) अभिलेखों का कानूनी प्रभाव है।"),
    ],
)
def test_scanned_pipeline_processes_each_supported_language(
    language: str, section_line: str, body_line: str
) -> None:
    """The scanned path runs OCR+correction for en/th/pt/hi scans (R14.1)."""
    pages = [OcrPage(page_number=0, lines=(section_line, body_line))]
    ocr_engine = _fake_surya_ocr(pages)

    result = extract_scanned_pdf(
        b"%PDF-1.4 scanned multilingual",
        language=language,
        ocr_engine=ocr_engine,
        corrector=_legal_vocab_corrector,
    )

    assert result.doc_format is DocFormat.SCANNED_PDF
    assert result.language == language
    assert ocr_engine.seen_languages == [language]  # type: ignore[attr-defined]
    # Every emitted node is tagged with the document language.
    assert all(node.language == language for node in _iter_nodes(result.structure))
    # The original-language text is preserved verbatim and offsets stay faithful.
    assert "5" in [n.identifier for n in _find(result.structure, NodeKind.SECTION)]
    _assert_offsets_faithful(result.normalized_text, result.structure)
