"""Property test for verbatim locking (Anti-Hallucination Layer 2).

Feature: rdtii-aegis, Property 25

Property 25: Verbatim locking.
*For any* stored source text, an exact slice validates as a verbatim quote, and
any quote whose normalized Levenshtein distance to the source exceeds 5 percent
fails validation and causes the Finding to be rejected.

**Validates: Requirements 8.2, 8.3**

Layer 2 (:mod:`aegis.antihallucination.verbatim_locking`) is a pure, dependency
-free gate, so the property is proven directly against ``verbatim_ok`` /
``verbatim_gate`` with no live LLM, vector store, or graph.

Two complementary sub-properties cover the two halves of the design rule
``verbatim_ok(quote, source) := words(quote) >= 20 AND
levenshtein_ratio(normalize(quote), best_window(source, quote)) < 0.05``:

* **Exact slice passes (R8.2).** A contiguous >=20-word slice of the stored
  source aligns to its own span (ratio ``0.0``), so it must validate and the
  candidate finding must ``PASS`` the gate.
* **High-deviation quote is rejected (R8.2, R8.3).** A >=20-word quote built from
  an alphabet disjoint from the source has a normalized Levenshtein ratio of
  ``1.0`` (every character is an edit), comfortably above the 5 percent
  threshold, so it must fail validation and the finding must be ``REJECT``ed. The
  >=20-word length means the ratio condition -- not the length condition -- is the
  decisive one, isolating exactly the fuzzy-match rule under test.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.antihallucination import (
    LEVENSHTEIN_RATIO_THRESHOLD,
    MIN_VERBATIM_WORDS,
    normalized_levenshtein_ratio,
    verbatim_gate,
    verbatim_ok,
    word_count,
)
from aegis.models import (
    AuthorityTier,
    CandidateFinding,
    Citation,
    FindingType,
)

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

_SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# Source word tokens use lowercase ASCII letters; fabricated quote tokens use
# uppercase ASCII letters. The two alphabets are disjoint, so a fabricated quote
# shares no characters with any source window -- guaranteeing a normalized
# Levenshtein ratio of 1.0 (well above the 5% threshold) deterministically.
_LOWER_WORD = st.text(
    alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
    min_size=1,
    max_size=10,
)
_UPPER_WORD = st.text(
    alphabet=st.characters(min_codepoint=ord("A"), max_codepoint=ord("Z")),
    min_size=1,
    max_size=10,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_citation(source_len: int) -> Citation:
    """A minimal, valid citation; its offsets do not affect the Layer-2 verdict."""
    return Citation(
        document_title="Personal Data Protection Act 2012",
        source_url=_SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_sha256="0" * 64,
        char_offset_start=0,
        char_offset_end=source_len,
        authority_tier=AuthorityTier.TIER_1,
    )


def _positive_candidate(verbatim_text: str, source_len: int) -> CandidateFinding:
    """A positive candidate finding asserting ``verbatim_text`` as its quote."""
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="7.1",
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=_make_citation(source_len),
        verbatim_text=verbatim_text,
        reasoning="Test candidate.",
    )


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def source_and_exact_slice(draw: st.DrawFn) -> tuple[str, str]:
    """Generate a source buffer and a contiguous >=20-word slice of it.

    Whitespace-free word tokens joined by single spaces make any contiguous
    word-range slice an exact substring of the source with an unambiguous word
    count, so ``best_window`` aligns the quote to its own span at distance 0.
    The size range straddles the 20-word minimum so both minimal and longer
    slices are exercised.
    """
    n_words = draw(st.integers(min_value=MIN_VERBATIM_WORDS, max_value=60))
    words = draw(st.lists(_LOWER_WORD, min_size=n_words, max_size=n_words))
    source = " ".join(words)

    start = draw(st.integers(min_value=0, max_value=n_words - MIN_VERBATIM_WORDS))
    length = draw(
        st.integers(min_value=MIN_VERBATIM_WORDS, max_value=n_words - start)
    )
    quote = " ".join(words[start : start + length])
    return source, quote


@st.composite
def source_and_high_deviation_quote(draw: st.DrawFn) -> tuple[str, str]:
    """Generate a source and a >=20-word quote sharing no characters with it.

    The source is lowercase tokens and the quote is uppercase tokens, so no
    quote character can ever match a source character. The best-aligned window
    therefore requires an edit for every character, fixing the normalized
    Levenshtein ratio at 1.0 -- always above the 5% threshold. The quote keeps
    >=20 words so the length condition passes and the *ratio* condition is the
    sole reason for rejection.
    """
    n_src = draw(st.integers(min_value=MIN_VERBATIM_WORDS, max_value=60))
    src_words = draw(st.lists(_LOWER_WORD, min_size=n_src, max_size=n_src))
    source = " ".join(src_words)

    n_quote = draw(st.integers(min_value=MIN_VERBATIM_WORDS, max_value=40))
    quote_words = draw(st.lists(_UPPER_WORD, min_size=n_quote, max_size=n_quote))
    quote = " ".join(quote_words)
    return source, quote


# --------------------------------------------------------------------------- #
# Property 25 — exact slices validate (R8.2)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(source_quote=source_and_exact_slice())
def test_exact_slice_validates_as_verbatim_quote(
    source_quote: tuple[str, str],
) -> None:
    """An exact >=20-word slice of the source passes verbatim locking.

    Feature: rdtii-aegis, Property 25
    **Validates: Requirements 8.2**
    """
    source, quote = source_quote

    # The slice satisfies the length condition and aligns exactly (ratio 0.0).
    assert word_count(quote) >= MIN_VERBATIM_WORDS
    assert normalized_levenshtein_ratio(quote, source) == 0.0

    # It validates as a verbatim quote and the positive finding passes the gate.
    assert verbatim_ok(quote, source) is True
    result = verbatim_gate(_positive_candidate(quote, len(source)), source)
    assert result.decision == "PASS"
    assert result.passed is True


# --------------------------------------------------------------------------- #
# Property 25 — over-threshold quotes are rejected (R8.2, R8.3)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(source_quote=source_and_high_deviation_quote())
def test_over_threshold_quote_fails_and_finding_rejected(
    source_quote: tuple[str, str],
) -> None:
    """A quote deviating past 5% fails validation and the finding is rejected.

    Feature: rdtii-aegis, Property 25
    **Validates: Requirements 8.2, 8.3**
    """
    source, quote = source_quote

    # The quote is long enough that the length condition is not the blocker; its
    # deviation from any source window exceeds the 5% Levenshtein threshold.
    assert word_count(quote) >= MIN_VERBATIM_WORDS
    assert normalized_levenshtein_ratio(quote, source) >= LEVENSHTEIN_RATIO_THRESHOLD

    # Validation fails (R8.2) and the positive finding is rejected at Layer 2 (R8.3).
    assert verbatim_ok(quote, source) is False
    result = verbatim_gate(_positive_candidate(quote, len(source)), source)
    assert result.decision == "REJECT"
    assert result.rejected is True
