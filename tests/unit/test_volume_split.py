"""Unit tests for multi-law volume splitting (Feature #15).

A consolidated volume bundling several laws is split into one record per law,
each with its own title and its own canonical buffer/offsets. Single-law (or
boundary-less) documents stay a single record (today's behaviour).

Boundary detection is deterministic — a segment whose whole text *is* a law
title (a Title-Cased name ending in Act/Ordinance/Regulations/Decree/Law,
optionally with a year and/or a CHAPTER/PART volume marker). Everything runs on
``Segment`` lists directly; no Docling/Surya needed.
"""

from __future__ import annotations

from aegis.extraction.structure import Segment
from aegis.extraction.volume_split import (
    LawPart,
    extract_law_volume,
    is_law_title,
    split_into_laws,
)
from aegis.models.enums import DocFormat, NodeKind

_BODY = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside the jurisdiction except in accordance with the "
    "requirements prescribed under this Act."
)


# --------------------------------------------------------------------------- #
# is_law_title — boundary detector
# --------------------------------------------------------------------------- #


def test_is_law_title_recognizes_instrument_titles() -> None:
    assert is_law_title(Segment(text="Electronic Transactions Act 2010"))
    assert is_law_title(Segment(text="Personal Data Protection Act"))
    assert is_law_title(Segment(text="Interpretation Ordinance"))
    assert is_law_title(Segment(text="Consumer Protection Regulations 2003"))
    assert is_law_title(Segment(text="Banking Law 1999"))
    assert is_law_title(Segment(text="Niue Amendment Decree 2007"))


def test_is_law_title_accepts_volume_markers_and_numbered_years() -> None:
    assert is_law_title(Segment(text="CHAPTER 12 Companies Act 2003"))
    assert is_law_title(Segment(text="CAP. 50 Companies Act"))
    assert is_law_title(Segment(text="Companies Act (No. 14 of 2003)"))


def test_is_law_title_rejects_ordinary_text_and_hierarchy_headings() -> None:
    # A paragraph that merely mentions an Act is not a title.
    assert not is_law_title(Segment(text=f"(1) {_BODY}"))
    assert not is_law_title(
        Segment(text="Nothing in this Act shall apply to the Government.")
    )
    # Legal hierarchy headings are not law boundaries.
    assert not is_law_title(Segment(text="PART IX Enforcement"))
    assert not is_law_title(Segment(text="Section 26 Transfer of data"))
    assert not is_law_title(Segment(text=""))


def test_is_law_title_rejects_bare_instrument_word() -> None:
    # A bare instrument word (a stray line ending a sentence) is never a title.
    assert not is_law_title(Segment(text="Act"))
    assert not is_law_title(Segment(text="Act."))
    assert not is_law_title(Segment(text="Law"))


# --------------------------------------------------------------------------- #
# split_into_laws — slicing
# --------------------------------------------------------------------------- #


def test_split_three_law_volume_into_three_parts() -> None:
    segments = [
        Segment(text="Electronic Transactions Act 2010"),
        Segment(text="Section 1 Short title"),
        Segment(text=f"(1) {_BODY}"),
        Segment(text="Consumer Protection Act 2003"),
        Segment(text="Section 1 Citation"),
        Segment(text=f"(1) {_BODY}"),
        Segment(text="Companies Ordinance"),
        Segment(text="Section 1 Application"),
        Segment(text=f"(1) {_BODY}"),
    ]
    parts = split_into_laws(segments)
    assert [p.title for p in parts] == [
        "Electronic Transactions Act 2010",
        "Consumer Protection Act 2003",
        "Companies Ordinance",
    ]
    # Each part owns exactly its own three segments.
    assert all(len(p.segments) == 3 for p in parts)


def test_front_matter_attaches_to_first_law() -> None:
    segments = [
        Segment(text="Laws of the Republic — Volume 1"),  # front matter
        Segment(text="Published by the Government Printer"),  # front matter
        Segment(text="Electronic Transactions Act 2010"),
        Segment(text=f"(1) {_BODY}"),
        Segment(text="Consumer Protection Act 2003"),
        Segment(text=f"(1) {_BODY}"),
    ]
    parts = split_into_laws(segments)
    assert len(parts) == 2
    # The two front-matter segments are prepended to the first law's slice.
    assert parts[0].title == "Electronic Transactions Act 2010"
    assert parts[0].segments[0].text == "Laws of the Republic — Volume 1"
    assert len(parts[0].segments) == 4  # 2 front matter + title + body
    assert parts[1].title == "Consumer Protection Act 2003"


def test_single_law_document_stays_one_record() -> None:
    segments = [
        Segment(text="Electronic Transactions Act 2010"),
        Segment(text="Section 1 Short title"),
        Segment(text=f"(1) {_BODY}"),
    ]
    parts = split_into_laws(segments)
    assert len(parts) == 1
    assert parts[0].title == "Electronic Transactions Act 2010"
    assert parts[0].segments == segments


def test_no_boundary_document_stays_one_record_with_no_title() -> None:
    segments = [
        Segment(text="PART IX ENFORCEMENT"),
        Segment(text="Section 26 Transfer"),
        Segment(text=f"(1) {_BODY}"),
    ]
    parts = split_into_laws(segments)
    assert len(parts) == 1
    assert parts[0].title is None
    assert parts[0].segments == segments


def test_empty_volume_returns_single_empty_part() -> None:
    parts = split_into_laws([])
    assert parts == [LawPart(title=None, segments=[])]


def test_running_header_duplicate_titles_collapse_to_one_law() -> None:
    """A law title repeated as a running page header is one law, not many."""
    segments = [
        Segment(text="Electronic Transactions Act 2010"),  # page 1 header
        Segment(text=f"(1) {_BODY}"),
        Segment(text="Electronic Transactions Act 2010"),  # page 2 running header
        Segment(text="(2) A further provision applies here."),
        Segment(text="Consumer Protection Act 2003"),  # genuinely new law
        Segment(text=f"(1) {_BODY}"),
    ]
    parts = split_into_laws(segments)
    assert [p.title for p in parts] == [
        "Electronic Transactions Act 2010",
        "Consumer Protection Act 2003",
    ]
    # The repeated header stays inside the first law's slice (no content lost).
    assert len(parts[0].segments) == 4


# --------------------------------------------------------------------------- #
# extract_law_volume — independent buffers/offsets per law
# --------------------------------------------------------------------------- #


def test_extract_law_volume_yields_one_result_per_law_with_own_offsets() -> None:
    segments = [
        Segment(text="Electronic Transactions Act 2010"),
        Segment(text="Section 1 Short title"),
        Segment(text=f"(1) {_BODY}"),
        Segment(text="Consumer Protection Act 2003"),
        Segment(text="Section 1 Citation"),
        Segment(text=f"(1) {_BODY}"),
    ]
    results = extract_law_volume(
        segments=segments, language="en", doc_format=DocFormat.NATIVE_PDF
    )
    assert len(results) == 2
    assert results[0].title == "Electronic Transactions Act 2010"
    assert results[1].title == "Consumer Protection Act 2003"

    for result in results:
        # Each law owns its own buffer; offsets are correct within that buffer.
        assert result.structure[0].kind is NodeKind.ACT
        for node in _iter_nodes(result.structure):
            assert (
                result.normalized_text[node.char_offset_start : node.char_offset_end]
                == node.text
            )
        # Each law's root starts at offset 0 of its own buffer.
        assert results and result.structure[0].char_offset_start == 0


def test_extract_law_volume_single_law_matches_unsplit_extraction() -> None:
    from aegis.extraction.structure import build_extraction_result

    segments = [
        Segment(text="Electronic Transactions Act 2010"),
        Segment(text="Section 1 Short title"),
        Segment(text=f"(1) {_BODY}"),
    ]
    split = extract_law_volume(
        segments=segments, language="en", doc_format=DocFormat.NATIVE_PDF
    )
    unsplit = build_extraction_result(
        title="Electronic Transactions Act 2010",
        segments=segments,
        language="en",
        doc_format=DocFormat.NATIVE_PDF,
    )
    assert len(split) == 1
    assert split[0].normalized_text == unsplit.normalized_text


def _iter_nodes(nodes):
    for node in nodes:
        yield node
        yield from _iter_nodes(node.children)
