"""Unit tests for the HTML and native-PDF extractors (task 4.4).

Covers the extraction core required by R2.2, R2.3, R2.5, R2.6:

- HTML legal-structure parsing (never PDF methods) into the
  ``Act > Part > Section > Subsection > Clause`` hierarchy.
- Docling native-PDF parsing (exercised through an injected block extractor so
  no Docling install is needed) preserving tables/headers.
- Emission of ``StructuredNode``s into a single canonical normalized buffer with
  exact substring character offsets.

The character-offset fidelity invariant (Property 7 / R2.6) and the hierarchy
conformance (Property 8 / R2.5) are checked here on concrete examples; the
exhaustive property-based versions are tasks 4.5/4.6.
"""

from __future__ import annotations

from datetime import date

from aegis.extraction import (
    Segment,
    build_extraction_result,
    classify_segment,
    extract_html,
    extract_html_document,
    extract_native_pdf,
    normalize_whitespace,
)
from aegis.extraction.native_pdf_extractor import PdfBlocks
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
        enactment_date=date(2012, 10, 15),
        last_amended_date=None,
        status=DocStatus.IN_FORCE,
    )


# --------------------------------------------------------------------------- #
# normalize_whitespace
# --------------------------------------------------------------------------- #


def test_normalize_whitespace_collapses_runs_and_strips() -> None:
    assert normalize_whitespace("  a\t b\n\n  c ") == "a b c"
    assert normalize_whitespace("\n\t  ") == ""


def test_normalize_whitespace_is_deterministic() -> None:
    raw = "Section   26.\tProtection \n of  data"
    assert normalize_whitespace(raw) == normalize_whitespace(raw)


# --------------------------------------------------------------------------- #
# Segment classification (deterministic legal-pattern matching)
# --------------------------------------------------------------------------- #


def test_classify_segment_recognizes_each_hierarchy_level() -> None:
    assert classify_segment("PART IX Enforcement").kind is NodeKind.PART
    assert classify_segment("Section 26 Protection").kind is NodeKind.SECTION
    assert classify_segment("26. Protection of personal data").kind is NodeKind.SECTION
    assert classify_segment("(1) An organisation shall...").kind is NodeKind.SUBSECTION
    assert classify_segment("(a) the purpose for which...").kind is NodeKind.CLAUSE
    assert classify_segment("Ordinary paragraph text").kind is NodeKind.CLAUSE


def test_classify_segment_uses_label_only_as_tiebreaker() -> None:
    # A legal pattern always wins over the structural label.
    assert classify_segment("Section 5", label="table").kind is NodeKind.SECTION
    # A header label promotes an otherwise-plain block to a section heading.
    assert classify_segment("Definitions", label="section_header").kind is NodeKind.SECTION


# --------------------------------------------------------------------------- #
# HTML extraction (R2.2, R2.5, R2.6)
# --------------------------------------------------------------------------- #


SAMPLE_HTML = """
<!doctype html>
<html>
  <head><title>Personal Data Protection Act 2012</title>
    <style>.x { color: red; }</style>
  </head>
  <body>
    <h1>Personal Data Protection Act 2012</h1>
    <h2>PART IX ENFORCEMENT</h2>
    <h3>26. Transfer of personal data outside Singapore</h3>
    <p>(1) An organisation shall not transfer any personal data to a country
       outside Singapore except in accordance with requirements.</p>
    <p>(a) the prescribed requirements ensure a comparable standard.</p>
    <script>console.log('ignore me');</script>
  </body>
</html>
"""


def test_extract_html_builds_legal_hierarchy() -> None:
    result = extract_html(SAMPLE_HTML)

    assert result.doc_format is DocFormat.HTML
    assert result.title == "Personal Data Protection Act 2012"

    # Single ACT root preserving Part > Section > Subsection > Clause.
    assert len(result.structure) == 1
    root = result.structure[0]
    assert root.kind is NodeKind.ACT

    assert [n.identifier for n in _find(result.structure, NodeKind.PART)] == ["IX"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["26"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SUBSECTION)] == ["1"]
    assert [n.identifier for n in _find(result.structure, NodeKind.CLAUSE)] == ["a"]


def test_extract_html_nests_hierarchy_correctly() -> None:
    result = extract_html(SAMPLE_HTML)
    root = result.structure[0]
    part = root.children[0]
    assert part.kind is NodeKind.PART
    section = part.children[0]
    assert section.kind is NodeKind.SECTION
    subsection = section.children[0]
    assert subsection.kind is NodeKind.SUBSECTION
    # The (a) clause nests under the (1) subsection.
    assert any(c.kind is NodeKind.CLAUSE for c in subsection.children)


def test_extract_html_offsets_are_faithful() -> None:
    result = extract_html(SAMPLE_HTML)
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_extract_html_drops_script_and_style_text() -> None:
    result = extract_html(SAMPLE_HTML)
    assert "console.log" not in result.normalized_text
    assert "color: red" not in result.normalized_text


def test_extract_html_root_span_covers_whole_buffer() -> None:
    result = extract_html(SAMPLE_HTML)
    root = result.structure[0]
    assert root.char_offset_start == 0
    assert root.char_offset_end == len(result.normalized_text)


def test_extract_html_handles_bytes_input() -> None:
    result = extract_html(SAMPLE_HTML.encode("utf-8"))
    assert result.title == "Personal Data Protection Act 2012"
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_extract_html_document_wraps_structured_document() -> None:
    doc = extract_html_document(
        SAMPLE_HTML,
        document_id="doc-html-1",
        jurisdiction="Singapore",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        sha256="a" * 64,
        temporal=_temporal(),
    )
    assert isinstance(doc, StructuredDocument)
    assert doc.doc_format is DocFormat.HTML
    assert doc.document_id == "doc-html-1"
    _assert_offsets_faithful(doc.normalized_text, doc.structure)


def test_extract_html_title_override() -> None:
    result = extract_html(SAMPLE_HTML, title="Override Title")
    assert result.title == "Override Title"


# --------------------------------------------------------------------------- #
# Native-PDF extraction via injected block extractor (R2.3, R2.5, R2.6)
# --------------------------------------------------------------------------- #


def _pdf_blocks(_pdf_bytes: bytes) -> PdfBlocks:
    """A fake Docling reduction: title + headers + a table, in reading order."""
    return PdfBlocks(
        title="Electronic Transactions Act",
        segments=[
            Segment(text="PART II LEGAL RECOGNITION", label="section_header"),
            Segment(text="6. Legal recognition of electronic records", label="section_header"),
            Segment(
                text="(1) Information shall not be denied legal effect solely "
                "because it is in electronic form.",
                label="text",
            ),
            Segment(text="Country Standard Adequate", label="table"),
        ],
    )


def test_extract_native_pdf_preserves_hierarchy_and_table() -> None:
    result = extract_native_pdf(b"%PDF-1.7 fake", block_extractor=_pdf_blocks)

    assert result.doc_format is DocFormat.NATIVE_PDF
    assert result.title == "Electronic Transactions Act"
    assert [n.identifier for n in _find(result.structure, NodeKind.PART)] == ["II"]
    assert [n.identifier for n in _find(result.structure, NodeKind.SECTION)] == ["6"]
    # The table content is preserved as clause-level text in the buffer (R2.3).
    assert "Country Standard Adequate" in result.normalized_text


def test_extract_native_pdf_offsets_are_faithful() -> None:
    result = extract_native_pdf(b"%PDF-1.7 fake", block_extractor=_pdf_blocks)
    _assert_offsets_faithful(result.normalized_text, result.structure)


def test_native_pdf_and_html_agree_on_identical_legal_text() -> None:
    """Identical legal text yields the same hierarchy from either format (R2.2/2.3)."""
    segments = [
        Segment(text="PART I PRELIMINARY", label="section_header"),
        Segment(text="3. Interpretation", label="section_header"),
        Segment(text="(1) In this Act, unless the context otherwise requires.", label="text"),
    ]
    pdf = build_extraction_result(
        title="Act", segments=segments, language="en", doc_format=DocFormat.NATIVE_PDF
    )
    html = build_extraction_result(
        title="Act", segments=segments, language="en", doc_format=DocFormat.HTML
    )
    assert pdf.normalized_text == html.normalized_text

    def kinds(nodes: list[StructuredNode]) -> list[NodeKind]:
        return [n.kind for n in _iter_nodes(nodes)]

    assert kinds(pdf.structure) == kinds(html.structure)


# --------------------------------------------------------------------------- #
# Hierarchy / order preservation (R2.5, R2.8)
# --------------------------------------------------------------------------- #


def test_segments_preserved_in_reading_order() -> None:
    segments = [
        Segment(text="PART I FIRST"),
        Segment(text="1. Alpha"),
        Segment(text="PART II SECOND"),
        Segment(text="2. Beta"),
    ]
    result = build_extraction_result(
        title="Ordering Act",
        segments=segments,
        language="en",
        doc_format=DocFormat.NATIVE_PDF,
    )
    # Buffer keeps input order: FIRST precedes SECOND, Alpha precedes Beta.
    text = result.normalized_text
    assert text.index("FIRST") < text.index("SECOND")
    assert text.index("Alpha") < text.index("Beta")
    # Two parts under the single ACT root.
    parts = _find(result.structure, NodeKind.PART)
    assert [p.identifier for p in parts] == ["I", "II"]


def test_empty_document_yields_only_act_root() -> None:
    result = build_extraction_result(
        title=None, segments=[], language="en", doc_format=DocFormat.HTML
    )
    assert len(result.structure) == 1
    root = result.structure[0]
    assert root.kind is NodeKind.ACT
    # The title itself forms the buffer; offsets stay within bounds.
    _assert_offsets_faithful(result.normalized_text, result.structure)
