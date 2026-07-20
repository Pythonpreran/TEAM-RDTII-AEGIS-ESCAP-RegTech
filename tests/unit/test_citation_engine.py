"""Unit tests for the Citation Engine (task 7.1).

Covers exact citation construction from a stored document + clause (R3.4,
R11.3, R15.1) and verbatim extraction as a character-for-character slice of the
canonical normalized buffer — never LLM-regenerated. The verbatim invariant is
that ``len(text) == char_offset_end - char_offset_start`` and that the text
equals the corresponding slice of the source buffer.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from aegis.citation import (
    CitationEngine,
    VerbatimQuote,
    derive_locators,
    parse_law_number,
    slice_normalized_buffer,
)
from aegis.models import (
    AuthorityTier,
    Clause,
    DocFormat,
    Provenance,
    StoredDocument,
    compute_sha256,
)

# A canonical normalized buffer. Offsets used throughout index into this string.
NORMALIZED = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection."
)
SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_stored_document(
    *,
    content: bytes = b"PDPA 2012 content bytes",
    tier: AuthorityTier = AuthorityTier.TIER_1,
    url: str = SOURCE_URL,
    when: datetime | None = None,
) -> StoredDocument:
    provenance = Provenance(
        source_url=url,
        retrieval_timestamp=when or datetime(2026, 6, 15, 10, 23, tzinfo=timezone.utc),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=tier,
        sha256="0" * 64,  # overwritten by create()
    )
    return StoredDocument.create(
        document_id="pdpa-2012", content=content, provenance=provenance
    )


def make_clause(
    *,
    start: int = 0,
    end: int | None = None,
    path: list[str] | None = None,
    document_id: str = "pdpa-2012",
) -> Clause:
    end = end if end is not None else len(NORMALIZED)
    return Clause.create(
        document_id=document_id,
        path=path if path is not None else ["Act", "Part IX", "S.26", "(1)"],
        text=NORMALIZED[start:end],
        char_offset_start=start,
        char_offset_end=end,
        language="en",
    )


# --------------------------------------------------------------------------- #
# build_citation (R3.4, R11.3, R15.1)
# --------------------------------------------------------------------------- #


def test_build_citation_reads_provenance_and_offsets() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause(start=10, end=120)

    citation = engine.build_citation(
        clause, doc, document_title="Personal Data Protection Act 2012"
    )

    assert citation.document_title == "Personal Data Protection Act 2012"
    assert str(citation.source_url).rstrip("/") == SOURCE_URL
    assert citation.document_sha256 == doc.sha256
    assert citation.retrieval_timestamp == doc.provenance.retrieval_timestamp
    assert citation.char_offset_start == 10
    assert citation.char_offset_end == 120
    assert citation.authority_tier == AuthorityTier.TIER_1


def test_build_citation_derives_section_and_paragraph_from_path() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause(path=["Act", "Part IX", "Section 26", "(1)"])

    citation = engine.build_citation(clause, doc, document_title="PDPA 2012")

    assert citation.section == "26"
    assert citation.paragraph == "1"
    assert citation.article is None


def test_build_citation_derives_article_from_path() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause(path=["Constitution", "Article 12", "(2)"])

    citation = engine.build_citation(clause, doc, document_title="Constitution")

    assert citation.article == "12"
    assert citation.paragraph == "2"


def test_build_citation_explicit_locators_override_derivation() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause(path=["Act", "Section 26", "(1)"])

    citation = engine.build_citation(
        clause,
        doc,
        document_title="PDPA 2012",
        section="99",
        paragraph="z",
        article="A1",
    )

    assert citation.section == "99"
    assert citation.paragraph == "z"
    assert citation.article == "A1"


def test_build_citation_authority_tier_follows_document() -> None:
    engine = CitationEngine()
    doc = make_stored_document(tier=AuthorityTier.TIER_3)
    clause = make_clause()

    citation = engine.build_citation(clause, doc, document_title="Guideline")

    assert citation.authority_tier == AuthorityTier.TIER_3


# --------------------------------------------------------------------------- #
# extract_verbatim — exact slice, never regenerated (R3.4, R15.1)
# --------------------------------------------------------------------------- #


def test_extract_verbatim_is_exact_slice_of_buffer() -> None:
    engine = CitationEngine()
    clause = make_clause()  # spans the whole buffer

    quote = engine.extract_verbatim(clause, (0, 35))

    assert quote.text == NORMALIZED[0:35]
    assert quote.char_offset_start == 0
    assert quote.char_offset_end == 35
    # The defining invariant: length equals the offset span width.
    assert len(quote.text) == quote.char_offset_end - quote.char_offset_start


def test_extract_verbatim_subspan_within_offset_clause() -> None:
    engine = CitationEngine()
    # Clause that itself starts at offset 10 in the buffer.
    clause = make_clause(start=10, end=120)

    quote = engine.extract_verbatim(clause, (20, 60))

    assert quote.text == NORMALIZED[20:60]
    assert quote.char_offset_start == 20
    assert quote.char_offset_end == 60


def test_extract_clause_verbatim_returns_full_clause_span() -> None:
    engine = CitationEngine()
    clause = make_clause(start=10, end=120)

    quote = engine.extract_clause_verbatim(clause)

    assert quote.text == NORMALIZED[10:120]
    assert quote.char_offset_start == 10
    assert quote.char_offset_end == 120


def test_extract_verbatim_meets_min_words_for_full_clause() -> None:
    engine = CitationEngine()
    clause = make_clause()

    quote = engine.extract_clause_verbatim(clause)

    assert quote.word_count >= 20
    assert quote.meets_min_words() is True


def test_extract_verbatim_from_buffer_matches_slice() -> None:
    engine = CitationEngine()

    quote = engine.extract_verbatim_from_buffer(NORMALIZED, (3, 40))

    assert quote.text == NORMALIZED[3:40]
    assert len(quote.text) == quote.char_offset_end - quote.char_offset_start


def test_extract_verbatim_rejects_span_outside_clause() -> None:
    engine = CitationEngine()
    clause = make_clause(start=10, end=50)

    with pytest.raises(ValueError, match="within the clause offsets"):
        engine.extract_verbatim(clause, (5, 40))  # starts before the clause


def test_extract_verbatim_rejects_inverted_span() -> None:
    engine = CitationEngine()
    clause = make_clause()

    with pytest.raises(ValueError, match="end must be >= start"):
        engine.extract_verbatim(clause, (40, 20))


def test_slice_normalized_buffer_rejects_out_of_range_end() -> None:
    with pytest.raises(ValueError, match="exceeds normalized buffer length"):
        slice_normalized_buffer(NORMALIZED, 0, len(NORMALIZED) + 1)


# --------------------------------------------------------------------------- #
# VerbatimQuote model invariant
# --------------------------------------------------------------------------- #


def test_verbatim_quote_rejects_length_offset_mismatch() -> None:
    # text length (5) does not match the span width (10) => construction fails,
    # guaranteeing the quote is a true slice and not regenerated text.
    with pytest.raises(ValueError, match="exact slice"):
        VerbatimQuote(text="short", char_offset_start=0, char_offset_end=10)


def test_verbatim_quote_accepts_exact_match() -> None:
    text = NORMALIZED[5:25]
    quote = VerbatimQuote(text=text, char_offset_start=5, char_offset_end=25)
    assert quote.text == text
    assert len(quote.text) == 20


# --------------------------------------------------------------------------- #
# derive_locators
# --------------------------------------------------------------------------- #


def test_derive_locators_handles_abbreviated_and_full_forms() -> None:
    assert derive_locators(["Act", "S.26", "(1)"]) == (None, "26", "1")
    assert derive_locators(["Article 5"]) == ("5", None, None)
    assert derive_locators(["Sec 12A", "(b)"]) == (None, "12A", "b")


def test_derive_locators_ignores_non_locator_segments() -> None:
    assert derive_locators(["Preamble", "Definitions"]) == (None, None, None)


def test_derive_locators_handles_flattened_kind_identifier_path() -> None:
    # The extraction adapter emits clause paths as "<KIND>:<identifier>"; the
    # citation engine must derive section/paragraph from that real format so the
    # export's Article / Section column is populated rather than blank.
    assert derive_locators(
        ["ACT:Personal Data Protection Act", "PART:IX", "SECTION:26", "SUBSECTION:2"]
    ) == (None, "26", "2")
    assert derive_locators(["ACT:Foo", "SECTION:129"]) == (None, "129", None)
    assert derive_locators(["ACT:Foo", "SECTION:5", "CLAUSE:a"]) == (None, "5", "a")


def test_derive_locators_kind_form_ignores_part_and_act() -> None:
    # PART is a grouping heading and ACT is the document root; neither is a
    # citable article/section, so a path with only those yields no locator
    # (avoids mislabelling "Part X" as "Article X").
    assert derive_locators(["ACT:Some Act 2010", "PART:X"]) == (None, None, None)


def test_derive_locators_kind_form_ignores_title_with_colon() -> None:
    # A non-hierarchy segment that merely contains a colon must not be parsed as
    # a locator.
    assert derive_locators(["ACT:Title: a subtitle with colon"]) == (None, None, None)


# --------------------------------------------------------------------------- #
# parse_law_number — conservative law-number/reference parsing (MASTER_PLAN §0.5)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        # "Act No. <N>" / "Act <N>" (non-year number) -> "Act <N>".
        ("Personal Data Protection Act No. 709", "Act 709"),
        ("Banking Act 709", "Act 709"),
        ("Companies Act No.50", "Act 50"),
        # "Act <N> of <year>" -> "Act <N> of <year>".
        ("Personal Data Protection Act 26 of 2012", "Act 26 of 2012"),
        ("Act No. 26 of 2012", "Act 26 of 2012"),
        # "(No. <N> of <year>)" -> "No. <N> of <year>".
        ("Electronic Transactions (No. 5 of 2007)", "No. 5 of 2007"),
        ("Some Law No. 5 of 2007", "No. 5 of 2007"),
        # "No. <N>" -> "No. <N>" (the Lao "No. 31").
        ("Lao PDR Law on Electronic Transaction (Amended) No. 31", "No. 31"),
        ("Decree No.12", "No. 12"),
        # "Cap. <N>" / "Chapter <N>" -> "Cap. <N>".
        ("Evidence Act (Cap. 97)", "Cap. 97"),
        ("Penal Code Chapter 224", "Cap. 224"),
        ("Companies Act Cap. 50A", "Cap. 50A"),
        # "BE <year>" / "B.E. <year>" -> "BE <year>" (Thai Buddhist era).
        ("Personal Data Protection Act B.E. 2562", "BE 2562"),
        ("Civil and Commercial Code BE 2535", "BE 2535"),
    ],
)
def test_parse_law_number_recognized_patterns(title: str, expected: str) -> None:
    assert parse_law_number(title) == expected


@pytest.mark.parametrize(
    "title",
    [
        # The year guard: a bare 4-digit year after "Act" is NOT a law number.
        "Personal Data Protection Act 2010",
        "Telecommunications Act 1999",
        "Privacy Act 1988",
        "Data Protection Act 2099",
    ],
)
def test_parse_law_number_year_guard_rejects_bare_year(title: str) -> None:
    # "Act <year>" must not be mistaken for "Act <number>" (2010 is the year).
    assert parse_law_number(title) is None


def test_parse_law_number_explicit_no_overrides_year_guard() -> None:
    # An explicit "No." means the number is a law number even if it looks like a
    # year, so the year guard does not apply when "No." is present.
    assert parse_law_number("Some Act No. 2010") == "Act 2010"


@pytest.mark.parametrize(
    "title",
    [
        "Personal Data Protection Act",  # no number at all
        "General Data Protection Regulation",
        "Constitution of the Republic",
        "",
    ],
)
def test_parse_law_number_returns_none_when_no_pattern(title: str) -> None:
    assert parse_law_number(title) is None


def test_parse_law_number_prefers_full_act_of_year_over_bare_no() -> None:
    # The more specific "Act <N> of <year>" wins over a trailing bare number.
    assert parse_law_number("Companies Act 26 of 2012") == "Act 26 of 2012"


def test_build_citation_defaults_law_number_from_title() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause()

    citation = engine.build_citation(
        clause, doc, document_title="Lao PDR Law on Electronic Transaction No. 31"
    )

    assert citation.law_number == "No. 31"


def test_build_citation_law_number_none_for_bare_year_title() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause()

    citation = engine.build_citation(
        clause, doc, document_title="Personal Data Protection Act 2010"
    )

    # The year guard keeps "Act 2010" out; nothing is fabricated.
    assert citation.law_number is None


def test_build_citation_explicit_law_number_overrides_derivation() -> None:
    engine = CitationEngine()
    doc = make_stored_document()
    clause = make_clause()

    citation = engine.build_citation(
        clause,
        doc,
        document_title="Personal Data Protection Act 2010",
        law_number="Act 709",
    )

    assert citation.law_number == "Act 709"
