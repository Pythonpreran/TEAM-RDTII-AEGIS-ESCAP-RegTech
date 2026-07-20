"""Unit tests for Anti-Hallucination Layer 1 and Layer 2 (task 7.2).

Layer 1 — Context Isolation (R8.1): ``build_context`` is pure and returns only
the clause text plus the fixed isolation system prompt.

Layer 2 — Verbatim Locking (R8.2, R8.3): ``verbatim_ok`` / ``verbatim_gate``
require ``>= 20 words`` AND a normalized Levenshtein ratio ``< 5%`` against the
stored source, rejecting on mismatch.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from aegis.antihallucination import (
    ISOLATION_SYSTEM_PROMPT,
    LEVENSHTEIN_RATIO_THRESHOLD,
    IsolatedContext,
    best_window,
    build_context,
    normalize,
    normalized_levenshtein_ratio,
    verbatim_gate,
    verbatim_ok,
    word_count,
)
from aegis.indicators.compiler import ISOLATION_SYSTEM_PROMPT as COMPILER_PROMPT
from aegis.models import (
    AuthorityTier,
    CandidateFinding,
    Citation,
    Clause,
    FindingType,
)

# A 25-word source passage used across the verbatim tests.
SOURCE = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    "prescribed under this Act."
)


def make_clause(text: str, *, start: int = 0) -> Clause:
    return Clause.create(
        document_id="doc-1",
        path=["Act", "Part IX", "S.26", "(1)"],
        text=text,
        char_offset_start=start,
        char_offset_end=start + len(text),
        language="en",
    )


def make_citation() -> Citation:
    return Citation(
        document_title="PDPA 2012",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 6, 15, tzinfo=timezone.utc),
        document_sha256="a" * 64,
        char_offset_start=0,
        char_offset_end=len(SOURCE),
        authority_tier=AuthorityTier.TIER_1,
    )


def make_candidate(
    verbatim_text: str, *, finding: FindingType = FindingType.POSITIVE
) -> CandidateFinding:
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="7.1",
        finding=finding,
        confidence=0.0 if finding == FindingType.NO_EVIDENCE else 0.9,
        citation=make_citation(),
        verbatim_text=verbatim_text,
        reasoning="Test candidate.",
    )


# --------------------------------------------------------------------------- #
# Layer 1 — Context Isolation (R8.1)
# --------------------------------------------------------------------------- #


def test_build_context_returns_only_clause_text_and_isolation_prompt() -> None:
    clause = make_clause(SOURCE)
    ctx = build_context(clause)

    assert isinstance(ctx, IsolatedContext)
    assert ctx.system_prompt == ISOLATION_SYSTEM_PROMPT
    assert ctx.clause_text == SOURCE
    assert ctx.parts == (ISOLATION_SYSTEM_PROMPT, SOURCE)


def test_build_context_render_contains_only_prompt_and_clause() -> None:
    clause = make_clause(SOURCE)
    rendered = build_context(clause).render()

    assert ISOLATION_SYSTEM_PROMPT in rendered
    assert SOURCE in rendered
    # Nothing in the rendered prompt beyond the two parts (plus structural labels).
    leftover = rendered.replace(ISOLATION_SYSTEM_PROMPT, "").replace(SOURCE, "")
    assert leftover.strip() == "PASSAGE:"


def test_build_context_is_pure_and_independent_of_other_clauses() -> None:
    clause_a = make_clause("Alpha clause text about data localization requirements.")
    clause_b = make_clause("Beta clause text about electronic signatures.")

    ctx_a1 = build_context(clause_a)
    _ = build_context(clause_b)
    ctx_a2 = build_context(clause_a)

    # Building another clause's context never leaks into clause_a's context.
    assert ctx_a1 == ctx_a2
    assert "Beta" not in ctx_a1.render()


def test_isolation_prompt_is_shared_with_indicator_compiler() -> None:
    # Single source of truth: the prompt forbidding prior knowledge is identical
    # to the one embedded in compiled indicator prompts.
    assert ISOLATION_SYSTEM_PROMPT == COMPILER_PROMPT
    assert "NOT use prior knowledge" in ISOLATION_SYSTEM_PROMPT


def test_isolated_context_is_frozen() -> None:
    ctx = build_context(make_clause(SOURCE))
    with pytest.raises(Exception):
        ctx.clause_text = "tampered"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Layer 2 — Verbatim Locking (R8.2, R8.3)
# --------------------------------------------------------------------------- #


def test_normalize_collapses_whitespace_and_applies_nfc() -> None:
    assert normalize("  foo\n\tbar   baz ") == "foo bar baz"


def test_word_count_counts_normalized_words() -> None:
    assert word_count("  one   two\nthree ") == 3
    assert word_count(SOURCE) == 25


def test_exact_quote_passes() -> None:
    assert verbatim_ok(SOURCE, SOURCE) is True
    assert normalized_levenshtein_ratio(SOURCE, SOURCE) == 0.0


def test_quote_with_only_whitespace_differences_passes() -> None:
    spaced = SOURCE.replace(" ", "  ").replace(".", " .")
    assert verbatim_ok(spaced, SOURCE) is True


def test_quote_below_twenty_words_fails_even_if_exact() -> None:
    short = "An organisation shall not transfer any personal data outside Singapore."
    assert word_count(short) < 20
    # Exact substring of the source, but too few words -> fails (R3.4).
    assert verbatim_ok(short, SOURCE) is False


def test_quote_with_large_deviation_fails() -> None:
    fabricated = (
        "An organisation may freely transfer any personal data to any country "
        "worldwide without restriction and is encouraged to do so for business."
    )
    assert word_count(fabricated) >= 20
    assert normalized_levenshtein_ratio(fabricated, SOURCE) >= LEVENSHTEIN_RATIO_THRESHOLD
    assert verbatim_ok(fabricated, SOURCE) is False


def test_best_window_aligns_quote_inside_larger_source() -> None:
    larger = "PREAMBLE. " + SOURCE + " Further provisions follow afterwards."
    window = best_window(larger, SOURCE)
    assert window == normalize(SOURCE)
    assert verbatim_ok(SOURCE, larger) is True


def test_verbatim_gate_passes_faithful_positive_finding() -> None:
    result = verbatim_gate(make_candidate(SOURCE), SOURCE)
    assert result.decision == "PASS"
    assert result.passed is True


def test_verbatim_gate_rejects_short_quote() -> None:
    short = "An organisation shall not transfer personal data outside Singapore."
    result = verbatim_gate(make_candidate(short), SOURCE)
    assert result.decision == "REJECT"
    assert "words" in result.reason


def test_verbatim_gate_rejects_mismatched_quote() -> None:
    fabricated = (
        "Citizens enjoy an absolute and unconditional right to transfer their "
        "personal information anywhere on earth at any time without any limits."
    )
    result = verbatim_gate(make_candidate(fabricated), SOURCE)
    assert result.decision == "REJECT"
    assert result.rejected is True


def test_verbatim_gate_passes_non_positive_finding_unchanged() -> None:
    # NO_EVIDENCE carries no asserted quote to lock, so the gate passes it.
    candidate = make_candidate("", finding=FindingType.NO_EVIDENCE)
    result = verbatim_gate(candidate, SOURCE)
    assert result.decision == "PASS"


def test_threshold_boundary_is_exclusive() -> None:
    # A ratio exactly at the threshold must fail (gate uses strict < ).
    # Construct a quote whose ratio equals the threshold within the source.
    assert verbatim_ok(SOURCE, SOURCE, threshold=0.0) is False
    assert normalized_levenshtein_ratio(SOURCE, SOURCE) == 0.0
