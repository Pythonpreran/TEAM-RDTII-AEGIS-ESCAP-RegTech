"""Unit tests for page-level Location Reference propagation (Feature #10).

Threads a source page number from PDF extraction all the way to the export's
"Location Reference" column:

    Segment.page -> StructuredNode.page -> Clause.page -> Citation.page -> "p.N"

Covers each hop plus the page-less (HTML) path that leaves the column blank, and
the parent-node rule (a node spanning several pages is attributed to its first
page). Everything is dependency-free: the assembly is driven with ``Segment``
lists directly, no Docling/Surya needed.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime

from aegis.citation import CitationEngine
from aegis.export import ExportEngine
from aegis.extraction.structure import (
    Segment,
    build_extraction_result,
    build_structured_document,
)
from aegis.models import (
    AuthorityTier,
    Clause,
    DocFormat,
    Finding,
    FindingType,
    HumanSignoff,
    Provenance,
    StoredDocument,
    VerificationPath,
)
from aegis.models.enums import DocStatus, NodeKind
from aegis.models.provenance import TemporalMetadata
from aegis.orchestration.extraction_adapter import flatten_clauses

# A long-enough clause body to clear the 20-word POSITIVE minimum downstream.
_BODY = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection."
)


def _iter_nodes(nodes):
    for node in nodes:
        yield node
        yield from _iter_nodes(node.children)


# --------------------------------------------------------------------------- #
# Segment.page -> StructuredNode.page
# --------------------------------------------------------------------------- #


def test_segment_page_flows_onto_structured_node() -> None:
    segments = [
        Segment(text="Section 26 Protection", label="section_header", page=14),
        Segment(text=f"(1) {_BODY}", page=14),
    ]
    result = build_extraction_result(
        title="PDPA 2012",
        segments=segments,
        language="en",
        doc_format=DocFormat.NATIVE_PDF,
    )

    section = next(
        n for n in _iter_nodes(result.structure) if n.kind is NodeKind.SECTION
    )
    subsection = next(
        n for n in _iter_nodes(result.structure) if n.kind is NodeKind.SUBSECTION
    )
    assert section.page == 14
    assert subsection.page == 14


def test_html_segments_have_no_page() -> None:
    """Page-less formats (no Segment.page) leave every node's page as None."""
    segments = [Segment(text="Section 1 Preliminary"), Segment(text=f"(1) {_BODY}")]
    result = build_extraction_result(
        title="Some Act",
        segments=segments,
        language="en",
        doc_format=DocFormat.HTML,
    )
    assert all(n.page is None for n in _iter_nodes(result.structure))


def test_parent_node_takes_first_smallest_descendant_page() -> None:
    """A Part spanning pages 2 and 3 is attributed to the first (smallest) page."""
    segments = [
        Segment(text="PART IX ENFORCEMENT", label="section_header", page=2),
        Segment(text="Section 26 Transfer", label="section_header", page=2),
        Segment(text=f"(1) {_BODY}", page=2),
        Segment(text="Section 27 Review", label="section_header", page=3),
        Segment(text=f"(1) {_BODY}", page=3),
    ]
    result = build_extraction_result(
        title="PDPA 2012",
        segments=segments,
        language="en",
        doc_format=DocFormat.NATIVE_PDF,
    )
    part = next(n for n in _iter_nodes(result.structure) if n.kind is NodeKind.PART)
    assert part.page == 2  # first (smallest) page touched by the subtree

    # The ACT root spans both pages -> still attributed to the first page.
    root = result.structure[0]
    assert root.kind is NodeKind.ACT
    assert root.page == 2


# --------------------------------------------------------------------------- #
# StructuredNode.page -> Clause.page (flatten_clauses)
# --------------------------------------------------------------------------- #


def test_flatten_clauses_carries_page_onto_clause() -> None:
    segments = [
        Segment(text="Section 26 Transfer", label="section_header", page=14),
        Segment(text=f"(1) {_BODY}", page=14),
    ]
    result = build_extraction_result(
        title="PDPA 2012",
        segments=segments,
        language="en",
        doc_format=DocFormat.NATIVE_PDF,
    )
    structured = build_structured_document(
        result,
        document_id="pdpa-2012",
        jurisdiction="Singapore",
        source_url="https://sample.local/pdpa.pdf",
        sha256="a" * 64,
        temporal=TemporalMetadata(status=DocStatus.IN_FORCE),
    )
    clauses = flatten_clauses(structured, document_id="pdpa-2012")
    assert clauses
    assert all(c.page == 14 for c in clauses)


def test_clause_id_is_stable_regardless_of_page() -> None:
    """page must NOT affect clause_id (R15.3): ids stay stable across pagination."""
    common = {
        "document_id": "doc-1",
        "path": ["Act", "S.26", "(1)"],
        "text": _BODY,
        "char_offset_start": 0,
        "char_offset_end": len(_BODY),
        "language": "en",
    }
    no_page = Clause.create(**common)
    with_page = Clause.create(**common, page=14)
    assert no_page.clause_id == with_page.clause_id
    assert with_page.page == 14
    assert no_page.page is None


# --------------------------------------------------------------------------- #
# Clause.page -> Citation.page (build_citation default)
# --------------------------------------------------------------------------- #


def _stored_doc() -> StoredDocument:
    provenance = Provenance(
        source_url="https://sample.local/pdpa.pdf",
        retrieval_timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        document_type=DocFormat.NATIVE_PDF,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )
    return StoredDocument.create(
        document_id="pdpa-2012", content=b"content", provenance=provenance
    )


def test_build_citation_defaults_page_from_clause() -> None:
    engine = CitationEngine()
    clause = Clause.create(
        document_id="pdpa-2012",
        path=["Act", "S.26", "(1)"],
        text=_BODY,
        char_offset_start=0,
        char_offset_end=len(_BODY),
        language="en",
        page=14,
    )
    citation = engine.build_citation(clause, _stored_doc(), document_title="PDPA 2012")
    assert citation.page == 14


def test_build_citation_page_none_when_clause_has_no_page() -> None:
    engine = CitationEngine()
    clause = Clause.create(
        document_id="pdpa-2012",
        path=["Act", "S.26", "(1)"],
        text=_BODY,
        char_offset_start=0,
        char_offset_end=len(_BODY),
        language="en",
    )
    citation = engine.build_citation(clause, _stored_doc(), document_title="PDPA 2012")
    assert citation.page is None


def test_build_citation_explicit_page_overrides_clause() -> None:
    engine = CitationEngine()
    clause = Clause.create(
        document_id="pdpa-2012",
        path=["Act", "S.26", "(1)"],
        text=_BODY,
        char_offset_start=0,
        char_offset_end=len(_BODY),
        language="en",
        page=14,
    )
    citation = engine.build_citation(
        clause, _stored_doc(), document_title="PDPA 2012", page=99
    )
    assert citation.page == 99


# --------------------------------------------------------------------------- #
# Citation.page -> export "Location Reference"
# --------------------------------------------------------------------------- #


def _finding_with_page(page: int | None) -> Finding:
    clause = Clause.create(
        document_id="pdpa-2012",
        path=["Act", "Part IX", "Section 26", "(1)"],
        text=_BODY,
        char_offset_start=0,
        char_offset_end=len(_BODY),
        language="en",
        page=page,
    )
    citation = CitationEngine().build_citation(
        clause, _stored_doc(), document_title="PDPA 2012"
    )
    return Finding(
        jurisdiction="Singapore",
        indicator="P6-I4",
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=citation,
        verbatim_text=_BODY,
        reasoning="Restricts cross-border transfer.",
        temporal_status="CURRENT",
        discovery_tag="NEW",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=HumanSignoff(
            reviewer_id="r1",
            decision="APPROVE",
            timestamp=datetime(2024, 1, 2, tzinfo=UTC),
        ),
    )


def _csv_rows(finding: Finding):
    csv_text = ExportEngine().export_csv([finding]).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(csv_text)))


def test_export_location_ref_renders_p_n_when_page_known() -> None:
    rows = _csv_rows(_finding_with_page(14))
    assert rows[0]["Location Reference"] == "p.14"


def test_export_location_ref_blank_when_no_page() -> None:
    rows = _csv_rows(_finding_with_page(None))
    assert rows[0]["Location Reference"] == ""
