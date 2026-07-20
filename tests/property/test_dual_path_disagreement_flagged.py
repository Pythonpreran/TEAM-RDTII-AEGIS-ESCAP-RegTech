"""Property test for dual-path disagreement flagging (Anti-Hallucination Layer 3).

Feature: rdtii-aegis, Property 27

Property 27: Dual-path disagreement is flagged.
*For any* candidate finding, the dual-path gate flags the finding for human
review exactly when the LLM path produces a finding and the independent
keyword/regex baseline finds no supporting terms (the LLM-yes / keyword-no
disagreement), and does not flag in any other case.

**Validates: Requirements 8.5**

Layer 3 (:mod:`aegis.antihallucination.dual_path`) is a pure, deterministic gate
that runs the indicator's compiled keyword baseline alongside the LLM verdict, so
the property is proven directly against ``dual_path_gate`` / ``verify_dual_path``
with no live LLM, vector store, or graph. The keyword matchers are built through
the real :class:`~aegis.indicators.compiler.IndicatorEngine`, so the baseline
behaves exactly as it does in the pipeline.

Two complementary sub-properties cover the rule:

* **Flagging is exactly the LLM-yes / keyword-no disagreement (R8.5).** With the
  LLM verdict (POSITIVE vs. NO_EVIDENCE) and the baseline outcome (a keyword
  present vs. absent) controlled independently via disjoint character alphabets,
  the gate flags iff ``llm_found and not keyword_baseline_found`` and passes
  otherwise -- so agreement and the keyword-yes / LLM-no case are never flagged.
* **Advisory-only passages surface as flagged disagreements (R8.5).** The design's
  named false-positive case: an indicator that distinguishes binding language
  carries mandatory signals, yet a passage holds only advisory phrasing. Deontic
  discrimination drives the baseline to ``found = False``, so a positive LLM
  verdict on advisory-only text becomes an LLM-yes / keyword-no disagreement and
  is flagged.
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
from aegis.indicators.compiler import IndicatorEngine, KeywordMatchers
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.models import (
    AuthorityTier,
    CandidateFinding,
    Citation,
    FindingType,
)

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

_SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# The keyword baseline matches case-insensitively, so disjoint *letter ranges*
# (not merely disjoint case) are what guarantee a keyword cannot appear in a
# text. Three mutually disjoint lowercase alphabets let the generators place a
# keyword, an advisory signal, and a mandatory signal independently of one
# another with no accidental cross-matches.
_KW_WORD = st.text(  # keyword tokens: letters a..h
    alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("h")),
    min_size=2,
    max_size=10,
)
_ADV_WORD = st.text(  # advisory-signal tokens: letters i..p
    alphabet=st.characters(min_codepoint=ord("i"), max_codepoint=ord("p")),
    min_size=2,
    max_size=10,
)
_MAND_WORD = st.text(  # mandatory-signal / filler tokens: letters q..z
    alphabet=st.characters(min_codepoint=ord("q"), max_codepoint=ord("z")),
    min_size=2,
    max_size=10,
)

_ENGINE = IndicatorEngine()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _matchers(
    keywords: list[str],
    *,
    mandatory: list[str] | None = None,
    advisory: list[str] | None = None,
) -> KeywordMatchers:
    """Build the indicator's keyword baseline exactly as the pipeline does.

    Compiling through the real :class:`IndicatorEngine` (rather than constructing
    :class:`KeywordMatchers` by hand) ensures the regex tolerances and deontic
    discrimination under test match production behaviour.
    """
    indicator = Indicator(
        id="7.1",
        name="Test indicator",
        definition="A test indicator definition.",
        keywords=keywords,
        deontic_signals=DeonticSignals(
            mandatory=list(mandatory or []),
            advisory=list(advisory or []),
        ),
        few_shot_examples=[
            FewShotExample(text="example", finding="YES", reasoning="because")
        ],
    )
    return _ENGINE.compile_indicator("RDTII", 7, indicator).matchers


def _candidate(finding: FindingType) -> CandidateFinding:
    """A candidate finding carrying the given LLM verdict.

    Only ``finding`` (POSITIVE => ``llm_found`` true) affects the Layer-3 verdict;
    the baseline searches the explicit ``baseline_text`` passed to the gate, so
    the verbatim text here is immaterial. Confidence is set within band for each
    verdict so the candidate is well-formed.
    """
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="7.1",
        finding=finding,
        confidence=0.9 if finding == FindingType.POSITIVE else 0.0,
        citation=Citation(
            document_title="Personal Data Protection Act 2012",
            source_url=_SOURCE_URL,
            retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
            document_sha256="0" * 64,
            char_offset_start=0,
            char_offset_end=0,
            authority_tier=AuthorityTier.TIER_1,
        ),
        verbatim_text="immaterial to layer 3",
        reasoning="Test candidate.",
    )


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def controlled_scenario(
    draw: st.DrawFn,
) -> tuple[bool, bool, FindingType, list[str], str]:
    """Independently control the LLM verdict and the keyword-baseline outcome.

    The matcher keyword is drawn from the a..h alphabet; the surrounding filler
    is drawn from the disjoint q..z alphabet. When ``baseline_found`` is true the
    keyword token is inserted into the text (so it matches); when false the text
    is filler only, in which the keyword's letters never appear (so it cannot
    match). With no deontic signals defined, ``found`` is purely keyword
    presence, giving clean, independent control of both paths.
    """
    llm_found = draw(st.booleans())
    baseline_found = draw(st.booleans())

    keyword = draw(_KW_WORD)
    filler = draw(st.lists(_MAND_WORD, min_size=0, max_size=8))

    if baseline_found:
        position = draw(st.integers(min_value=0, max_value=len(filler)))
        words = [*filler[:position], keyword, *filler[position:]]
    else:
        words = filler

    text = " ".join(words)
    finding = FindingType.POSITIVE if llm_found else FindingType.NO_EVIDENCE
    return llm_found, baseline_found, finding, [keyword], text


@st.composite
def advisory_only_passage(
    draw: st.DrawFn,
) -> tuple[str, list[str], list[str], list[str]]:
    """Generate an advisory-only passage for an indicator that distinguishes binding.

    The keyword (a..h) and an advisory signal (i..p) are present in the text; the
    mandatory signal (q..z) is defined on the indicator but absent from the text.
    The three disjoint alphabets guarantee no signal accidentally matches another
    token, so the baseline sees keyword + advisory with no mandatory -> a deontic
    conflict that suppresses ``found``.
    """
    keyword = draw(_KW_WORD)
    advisory = draw(_ADV_WORD)
    mandatory = draw(_MAND_WORD)
    text = f"{keyword} {advisory}"
    return text, [keyword], [mandatory], [advisory]


# --------------------------------------------------------------------------- #
# Property 27 — flagging is exactly the LLM-yes / keyword-no disagreement (R8.5)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(scenario=controlled_scenario())
def test_flagged_iff_llm_yes_and_keyword_no(
    scenario: tuple[bool, bool, FindingType, list[str], str],
) -> None:
    """The gate flags exactly when the LLM finds evidence and the baseline does not.

    Feature: rdtii-aegis, Property 27
    **Validates: Requirements 8.5**
    """
    llm_found, baseline_found, finding, keywords, text = scenario
    matchers = _matchers(keywords)

    # The baseline outcome is exactly the controlled keyword presence.
    baseline = run_keyword_baseline(matchers, text)
    assert baseline.found is baseline_found

    cf = _candidate(finding)
    result = dual_path_gate(cf, matchers, baseline_text=text)

    # Flagging happens iff the LLM produced a finding the baseline cannot support.
    expected_flag = llm_found and not baseline_found
    assert result.flagged is expected_flag
    assert result.verdict.decision == ("FLAG" if expected_flag else "PASS")

    # The recorded verification path faithfully summarises both independent paths.
    path = result.verification_path
    assert path.llm_found is llm_found
    assert path.keyword_baseline_found is baseline_found
    assert path.paths_agree is (llm_found == baseline_found)

    # verify_dual_path stamps that same recorded path onto a copy of the finding.
    stamped, stamped_result = verify_dual_path(cf, matchers, baseline_text=text)
    assert stamped.verification_path == path
    assert stamped_result.flagged is expected_flag


# --------------------------------------------------------------------------- #
# Property 27 — advisory-only passages are flagged disagreements (R8.5)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(passage=advisory_only_passage())
def test_advisory_only_positive_is_flagged(
    passage: tuple[str, list[str], list[str], list[str]],
) -> None:
    """A positive LLM verdict on advisory-only text is a flagged disagreement.

    Feature: rdtii-aegis, Property 27
    **Validates: Requirements 8.5**
    """
    text, keywords, mandatory, advisory = passage
    matchers = _matchers(keywords, mandatory=mandatory, advisory=advisory)

    # Deontic discrimination: the keyword is present, but advisory-only phrasing
    # with no mandatory signal suppresses the baseline (a deontic conflict), so
    # the baseline does not confirm a binding classification.
    baseline = run_keyword_baseline(matchers, text)
    assert baseline.matched_keywords == tuple(keywords)
    assert baseline.matched_advisory == tuple(advisory)
    assert baseline.matched_mandatory == ()
    assert baseline.deontic_conflict is True
    assert baseline.found is False

    # The LLM read the advisory passage as a positive (binding) finding -> the
    # paths disagree LLM-yes / keyword-no, so the finding is flagged for review.
    result = dual_path_gate(_candidate(FindingType.POSITIVE), matchers, baseline_text=text)
    assert result.flagged is True
    assert result.verdict.decision == "FLAG"
    assert result.verification_path.llm_found is True
    assert result.verification_path.keyword_baseline_found is False
    assert result.verification_path.paths_agree is False
