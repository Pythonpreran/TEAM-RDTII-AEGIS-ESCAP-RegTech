"""Property test for legal-hierarchy conformance of extraction output.

Feature: rdtii-aegis, Property 8

Property 8: Extraction output conforms to the legal hierarchy.
*For any* extracted document — including documents mixing native and scanned
pages — the output validates against the Act -> Part -> Section -> Subsection ->
Clause hierarchy schema and contains every input page in original order.

**Validates: Requirements 2.5, 2.8**

The already-implemented mixed-mode extraction path
(:func:`aegis.extraction.scanned_pdf_extractor.extract_mixed_pdf`, which routes
each page to the native or scanned extractor and merges the results through the
shared :func:`aegis.extraction.structure.build_extraction_result` assembly) is
exercised against arbitrary documents whose pages are an arbitrary mix of native
and scanned. Conformance is proven by checking that

* (a) the output is exactly one top-level ``ACT`` node (R2.5),
* (b) every parent->child edge respects the hierarchy ranking
  ``ACT < PART < SECTION < SUBSECTION < CLAUSE`` so no node ever nests a
  looser-binding kind (the schema, R2.5), with every node's recorded offsets
  slicing back to its own text, and
* (c) every input page's segments appear in the canonical buffer in their
  original page-and-segment order (R2.8).

Heavy OCR / Docling dependencies are replaced by injected fakes, so the test
exercises the real assembly and merge logic without external services.
"""

from __future__ import annotations

import string
from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.extraction.scanned_pdf_extractor import OcrPage, extract_mixed_pdf
from aegis.extraction.structure import Segment
from aegis.models.document import StructuredNode
from aegis.models.enums import DocFormat, NodeKind

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# The legal-hierarchy schema as a ranking, defined independently of the
# implementation: a node may only contain strictly deeper-binding children.
_EXPECTED_RANK: dict[NodeKind, int] = {
    NodeKind.ACT: 0,
    NodeKind.PART: 1,
    NodeKind.SECTION: 2,
    NodeKind.SUBSECTION: 3,
    NodeKind.CLAUSE: 4,
}
_ALLOWED_KINDS = frozenset(_EXPECTED_RANK)

# The legal-hierarchy lead kinds a generated segment can carry. ``plain`` is an
# ordinary paragraph (no legal lead) which the engine classifies as a clause.
_SEG_KIND = st.sampled_from(
    ["part", "section", "section_dot", "subsection", "clause", "plain"]
)


def _marker(index: int) -> str:
    """A fixed-width, delimited, globally unique order marker.

    Fixed width plus delimiters guarantees that no marker is a substring of
    another (e.g. ``MK00001MK`` is not contained in ``MK00010MK``), so the first
    occurrence located in the canonical buffer is unambiguous.
    """
    return f"MK{index:05d}MK"


def _segment_text(kind: str, index: int) -> str:
    """Build a segment whose legal lead drives classification and that carries a
    unique order marker after the lead (so the lead pattern still matches)."""
    marker = _marker(index)
    if kind == "part":
        return f"PART {index + 1} {marker} general provisions"
    if kind == "section":
        return f"Section {index + 1} {marker} duties"
    if kind == "section_dot":
        return f"{index + 1}. {marker} interpretation"
    if kind == "subsection":
        return f"({index % 9 + 1}) {marker} subsection body text"
    if kind == "clause":
        return f"({string.ascii_lowercase[index % 26]}) {marker} clause body text"
    return f"{marker} ordinary paragraph body text"


@st.composite
def _mixed_documents(
    draw: st.DrawFn,
) -> tuple[list[DocFormat], dict[int, list[Segment]], list[OcrPage], list[str]]:
    """Generate a multi-page document mixing native and scanned pages.

    Returns the per-page routing decision, the native extractor's per-page
    segments, the scanned pages' OCR results, and the flat expected marker order
    (every page's segments concatenated in page-then-segment order).
    """
    n_pages = draw(st.integers(min_value=1, max_value=4))
    page_formats: list[DocFormat] = []
    native_segments: dict[int, list[Segment]] = {}
    ocr_pages: list[OcrPage] = []
    expected_markers: list[str] = []

    counter = 0
    for page_number in range(n_pages):
        fmt = draw(st.sampled_from([DocFormat.NATIVE_PDF, DocFormat.SCANNED_PDF]))
        kinds = draw(st.lists(_SEG_KIND, min_size=1, max_size=5))
        page_formats.append(fmt)

        texts: list[str] = []
        for kind in kinds:
            texts.append(_segment_text(kind, counter))
            expected_markers.append(_marker(counter))
            counter += 1

        if fmt is DocFormat.NATIVE_PDF:
            native_segments[page_number] = [Segment(text=t) for t in texts]
        else:
            ocr_pages.append(OcrPage(page_number=page_number, lines=tuple(texts)))

    return page_formats, native_segments, ocr_pages, expected_markers


def _validate_hierarchy(node: StructuredNode, normalized_text: str) -> None:
    """Assert one node conforms to the schema and recurse into its children."""
    assert isinstance(node, StructuredNode)
    assert node.kind in _ALLOWED_KINDS
    # The node's offsets slice back to exactly its own text (well-formed output).
    assert normalized_text[node.char_offset_start : node.char_offset_end] == node.text
    for child in node.children:
        # No node may nest a kind that binds the same or looser (R2.5).
        assert _EXPECTED_RANK[node.kind] < _EXPECTED_RANK[child.kind]
        _validate_hierarchy(child, normalized_text)


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(case=_mixed_documents())
def test_extraction_output_conforms_to_legal_hierarchy(
    case: tuple[list[DocFormat], dict[int, list[Segment]], list[OcrPage], list[str]],
) -> None:
    """Mixed-mode extraction yields a valid hierarchy with pages in order.

    Feature: rdtii-aegis, Property 8
    **Validates: Requirements 2.5, 2.8**
    """
    page_formats, native_segments, ocr_pages, expected_markers = case

    def native_page_extractor(_pdf: bytes, page_number: int) -> Sequence[Segment]:
        return native_segments.get(page_number, [])

    def ocr_engine(_pdf: bytes, _language: str) -> Sequence[OcrPage]:
        return ocr_pages

    result = extract_mixed_pdf(
        b"%PDF-1.7 fake mixed document",
        page_formats=page_formats,
        native_page_extractor=native_page_extractor,
        ocr_engine=ocr_engine,
        corrector=lambda text: text,  # identity correction keeps text faithful
    )

    # (a) Exactly one top-level node, and it is the ACT root (R2.5).
    assert len(result.structure) == 1
    root = result.structure[0]
    assert root.kind is NodeKind.ACT

    # (b) Every parent->child edge respects the legal-hierarchy schema (R2.5).
    _validate_hierarchy(root, result.normalized_text)

    # (c) Every input page's segments appear in original order (R2.8). Each
    # marker is unique and occurs exactly once, so the first-occurrence offsets
    # in the canonical buffer must be strictly increasing in the input order.
    positions = [result.normalized_text.index(m) for m in expected_markers]
    assert all(p >= 0 for p in positions)
    assert all(
        earlier < later
        for earlier, later in zip(positions, positions[1:], strict=False)
    ), "input pages/segments must appear in the output in original order"
