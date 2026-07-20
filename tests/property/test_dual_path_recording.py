"""Property test for dual-path recording (Anti-Hallucination Layer 3).

Feature: rdtii-aegis, Property 26

Property 26: Dual-path verification is always recorded.
*For any* clause classified by the LLM, an independent keyword/regex baseline is
executed and the dual-path result (LLM outcome, keyword baseline outcome, whether
the paths agree) is recorded on the Finding.

**Validates: Requirements 8.4, 15.5**

Layer 3 (:mod:`aegis.antihallucination.dual_path`) is a pure, deterministic gate,
so the property is proven directly against ``dual_path_gate`` / ``verify_dual_path``
with no live LLM, vector store, or graph. The recorded
:class:`~aegis.models.finding.VerificationPath` must be *faithful* to the two
independent searches:

* **LLM outcome (Path A).** ``llm_found`` is recorded as ``True`` exactly when the
  candidate is a ``POSITIVE`` finding (a ``NO_EVIDENCE`` / ``NO_EVIDENCE_FOUND``
  result means the LLM found nothing).
* **Keyword baseline outcome (Path B), R8.4.** ``keyword_baseline_found`` is
  recorded as the verdict of the *independently executed* keyword/regex baseline
  over the same text. Re-running :func:`run_keyword_baseline` on that text must
  reproduce the recorded value — proving the gate actually ran and recorded the
  baseline rather than echoing the LLM.
* **Agreement, R15.5.** ``paths_agree`` is recorded as ``True`` exactly when the
  two boolean verdicts coincide.

A second sub-property covers :func:`verify_dual_path`: the recorded path is
stamped onto a *copy* of the candidate (never ``None``, input never mutated), so
every finding that flows downstream carries its dual-path record.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.antihallucination import (
    dual_path_gate,
    run_keyword_baseline,
    verify_dual_path,
)
from aegis.indicators import (
    DeonticSignals,
    FewShotExample,
    Indicator,
    compile_indicator,
)
from aegis.indicators.compiler import KeywordMatchers
from aegis.models import (
    AuthorityTier,
    CandidateFinding,
    Citation,
    FindingType,
)

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

_SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# Disjoint phrase pools. Keyword and deontic phrases are multi-token so they
# appear verbatim when tokens are space-joined; filler tokens deliberately
# contain none of them. The independent baseline recomputation makes the
# assertions robust even to incidental cross-token matches.
_KEYWORD_POOL = (
    "stored within",
    "data centre located in",
    "servers located in the territory",
    "cross-border transfer",
    "local hosting facilities",
)
_MANDATORY_POOL = ("shall", "must", "required to")
_ADVISORY_POOL = ("should consider", "recommended", "encouraged")
_FILLER_POOL = (
    "the",
    "personal data",
    "of citizens",
    "under this Act",
    "certifying authority",
    "prescribed particulars",
    "wherever practicable",
)

_PHRASE_POOL = _KEYWORD_POOL + _MANDATORY_POOL + _ADVISORY_POOL + _FILLER_POOL

_FINDING_TYPES = (
    FindingType.POSITIVE,
    FindingType.NO_EVIDENCE,
    FindingType.NO_EVIDENCE_FOUND,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_matchers(
    keywords: list[str], mandatory: list[str], advisory: list[str]
) -> KeywordMatchers:
    """Compile an indicator into the Layer-3 keyword/regex baseline matchers."""
    indicator = Indicator(
        id="6.2",
        name="Local storage requirements (data localization)",
        definition=(
            "Laws requiring that certain data be stored on servers physically "
            "located within the country's territory."
        ),
        keywords=keywords,
        deontic_signals=DeonticSignals(mandatory=mandatory, advisory=advisory),
        few_shot_examples=[
            FewShotExample(
                text="All personal data shall be stored within local servers.",
                finding="YES",
                reasoning="Mandatory localization requirement.",
            ),
        ],
    )
    return compile_indicator("RDTII 2.1", 6, indicator).matchers


def _make_candidate(
    verbatim_text: str, finding: FindingType, confidence: float
) -> CandidateFinding:
    """A candidate finding asserting ``verbatim_text``; path not yet recorded."""
    citation = Citation(
        document_title="Personal Data Protection Act 2012",
        source_url=_SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_sha256="0" * 64,
        char_offset_start=0,
        char_offset_end=len(verbatim_text),
        authority_tier=AuthorityTier.TIER_1,
    )
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="6.2",
        finding=finding,
        confidence=confidence,
        citation=citation,
        verbatim_text=verbatim_text,
        reasoning="Test candidate.",
    )


def _resolve_text(cf: CandidateFinding, baseline_text: str | None) -> str:
    """Mirror the gate's text resolution (fall back to the verbatim quote)."""
    return cf.verbatim_text if baseline_text is None else baseline_text


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def dual_path_inputs(
    draw: st.DrawFn,
) -> tuple[CandidateFinding, KeywordMatchers, str | None]:
    """Generate a candidate, its indicator matchers, and a baseline text.

    The indicator carries 1-5 keywords and arbitrary (possibly empty) mandatory
    and advisory deontic signals. Texts are built by space-joining phrases drawn
    from the keyword, deontic, and filler pools, so the generated space spans
    keyword-present / keyword-absent passages, advisory-only passages (the
    deontic-conflict case), and both LLM verdicts — exercising agreement and
    every disagreement direction. ``baseline_text`` is ``None`` on roughly half
    the draws so the gate's fall-back to the candidate's verbatim quote is
    covered too.
    """
    keywords = draw(
        st.lists(st.sampled_from(_KEYWORD_POOL), min_size=1, max_size=5, unique=True)
    )
    mandatory = draw(
        st.lists(st.sampled_from(_MANDATORY_POOL), max_size=3, unique=True)
    )
    advisory = draw(
        st.lists(st.sampled_from(_ADVISORY_POOL), max_size=3, unique=True)
    )
    matchers = _make_matchers(keywords, mandatory, advisory)

    verbatim_text = " ".join(
        draw(st.lists(st.sampled_from(_PHRASE_POOL), min_size=0, max_size=12))
    )
    finding = draw(st.sampled_from(_FINDING_TYPES))
    confidence = draw(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    candidate = _make_candidate(verbatim_text, finding, confidence)

    explicit_text = " ".join(
        draw(st.lists(st.sampled_from(_PHRASE_POOL), min_size=0, max_size=12))
    )
    baseline_text = draw(st.none() | st.just(explicit_text))
    return candidate, matchers, baseline_text


# --------------------------------------------------------------------------- #
# Property 26 — the dual-path result is always recorded and faithful (R8.4, R15.5)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(case=dual_path_inputs())
def test_dual_path_gate_always_records_faithful_path(
    case: tuple[CandidateFinding, KeywordMatchers, str | None],
) -> None:
    """Layer 3 records LLM outcome, baseline outcome, and agreement, faithfully.

    Feature: rdtii-aegis, Property 26
    **Validates: Requirements 8.4, 15.5**
    """
    candidate, matchers, baseline_text = case

    result = dual_path_gate(candidate, matchers, baseline_text=baseline_text)
    path = result.verification_path

    # The dual-path result is recorded for every finding (R15.5).
    assert path is not None

    # Path A — the recorded LLM outcome is positive iff the finding is POSITIVE.
    expected_llm_found = candidate.finding == FindingType.POSITIVE
    assert path.llm_found == expected_llm_found

    # Path B — an independent keyword/regex baseline is executed over the same
    # text (R8.4); re-running it must reproduce the recorded verdict, proving the
    # gate ran and recorded the baseline rather than echoing the LLM path.
    text = _resolve_text(candidate, baseline_text)
    independent_baseline = run_keyword_baseline(matchers, text)
    assert path.keyword_baseline_found == independent_baseline.found

    # Agreement is recorded faithfully as the coincidence of the two verdicts.
    assert path.paths_agree == (path.llm_found == path.keyword_baseline_found)


# --------------------------------------------------------------------------- #
# Property 26 — verify_dual_path stamps the recorded path onto every finding
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(case=dual_path_inputs())
def test_verify_dual_path_stamps_recorded_path_without_mutation(
    case: tuple[CandidateFinding, KeywordMatchers, str | None],
) -> None:
    """The recorded path is stamped onto a copy; the input is never mutated.

    Feature: rdtii-aegis, Property 26
    **Validates: Requirements 8.4, 15.5**
    """
    candidate, matchers, baseline_text = case
    assert candidate.verification_path is None  # not yet recorded

    recorded, result = verify_dual_path(
        candidate, matchers, baseline_text=baseline_text
    )

    # Every returned finding carries the dual-path record (R15.5) ...
    assert recorded.verification_path is not None
    assert recorded.verification_path == result.verification_path

    # ... and the original candidate is left untouched (pure, copy-on-write).
    assert candidate.verification_path is None
