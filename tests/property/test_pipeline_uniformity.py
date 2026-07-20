"""Property test for pipeline uniformity across all loaded indicators.

Feature: rdtii-aegis, Property 13

Property 13: Pipeline uniformity across all loaded indicators.
*For any* loaded indicator -- mandatory (6.x, 7.x) or bonus (8.x, 9.x, 12.x) --
the identical two-pass classification and anti-hallucination pipeline executes.

**Validates: Requirements 3.9, 9.5**

R3.9: "WHERE bonus indicators for Pillars 8, 9, or 12 are loaded, THE Classifier
SHALL map clauses to those indicators using the same two-pass process."
R9.5: "WHEN a newly loaded indicator is analyzed, THE Indicator_Engine SHALL run
the standard two-pass classification process and the Anti_Hallucination_Framework
against that indicator."

Strategy
--------
The :class:`~aegis.classifier.pass2.Pass2Classifier` is exercised with fully
deterministic fakes (no Ollama / Qdrant / NLLB), so the property is proven
without any live backbone:

- ``_unit_embedder`` maps every text to the same vector, so the single indexed
  clause is always the sole Pass-1 candidate for *every* indicator. This isolates
  the per-indicator path so the only variable across runs is the indicator id /
  pillar.
- ``FakeReasoner`` replays one fixed strict-JSON verdict regardless of indicator,
  recording every call's decoding options. Because the verdict is constant, any
  difference between findings could only come from the indicator's pillar -- and
  the property asserts there is none.

Two complementary properties are checked:

1. **Uniform execution across a loaded set** -- for an arbitrary mix of mandatory
   (6.x/7.x), bonus (8.x/9.x/12.x), and other-framework indicators, every loaded
   indicator runs the identical path: one reasoner call per (indicator,
   candidate) with identical deterministic decoding, exactly one finding per
   indicator (in load order), and -- given an identical clause + verdict -- a
   finding that is byte-for-byte identical apart from the indicator label.
2. **Pillar invariance** -- a mandatory indicator and a bonus indicator that
   differ *only* by id produce identical findings except for the ``indicator``
   field, proving pillar membership never branches the two-pass +
   verbatim-slicing (anti-hallucination) pipeline.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.citation import CitationEngine
from aegis.classifier.pass2 import DocumentRef, Pass2Classifier
from aegis.classifier.retrieval import InMemoryVectorStore, Pass1Retriever
from aegis.indicators.compiler import IndicatorEngine
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.models import (
    AuthorityTier,
    Clause,
    DocFormat,
    FindingType,
    Provenance,
    StoredDocument,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Pillars the design names explicitly: mandatory (6.x, 7.x) vs bonus (8.x, 9.x,
# 12.x). "Other" pillars stress the framework-agnostic "any loaded indicator"
# claim beyond the named set.
MANDATORY_PILLARS = (6, 7)
BONUS_PILLARS = (8, 9, 12)
NAMED_PILLARS = MANDATORY_PILLARS + BONUS_PILLARS

DOCUMENT_ID = "pdpa-2012"
SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# A long English clause whose body exceeds 20 words, so a quote sliced from it
# satisfies the >=20-word verbatim rule that the anti-hallucination pipeline
# enforces on every positive finding (R3.4).
CLAUSE_TEXT = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection "
    "for the personal data so transferred to the receiving jurisdiction."
)


# --------------------------------------------------------------------------- #
# Deterministic fakes
# --------------------------------------------------------------------------- #


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector so the single clause is always retrieved."""
    return [[1.0, 0.0, 0.0] for _ in texts]


class FakeReasoner:
    """A deterministic reasoner that replays one verdict and records every call."""

    def __init__(self, response: str) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        role: Any,
        prompt: str,
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        self.calls.append({"role": role, "prompt": prompt, "options": options or {}})
        return {"response": self._response}


def _positive_verdict_json() -> str:
    """A fixed POSITIVE verdict whose quote is the full (>=20-word) clause."""
    return json.dumps(
        {
            "finding": "POSITIVE",
            "confidence": 0.9,
            "quote": CLAUSE_TEXT,
            "reasoning": "Restricts cross-border transfer of personal data.",
        }
    )


def _make_clause() -> Clause:
    return Clause.create(
        document_id=DOCUMENT_ID,
        path=["Act", "Part IX", "S.26", "(1)"],
        text=CLAUSE_TEXT,
        char_offset_start=100,
        char_offset_end=100 + len(CLAUSE_TEXT),
        language="en",
    )


def _make_document_ref() -> DocumentRef:
    provenance = Provenance(
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )
    stored = StoredDocument.create(
        document_id=DOCUMENT_ID, content=b"PDPA 2012 content", provenance=provenance
    )
    return DocumentRef(stored=stored, title="Personal Data Protection Act 2012")


def _compile_indicator(indicator_id: str, *, name: str, definition: str) -> Any:
    """Compile one indicator the way the Indicator Engine would (R9.2-R9.4).

    The pillar is parsed from the id so a mandatory (6.x/7.x) and a bonus
    (8.x/9.x/12.x) indicator are constructed by the identical code path -- the
    pillar is just data carried alongside the compiled artifacts.
    """
    pillar = int(indicator_id.split(".")[0])
    indicator = Indicator(
        id=indicator_id,
        name=name,
        definition=definition,
        keywords=["transfer", "personal data", "outside"],
        deontic_signals=DeonticSignals(mandatory=["shall"], advisory=["should"]),
        few_shot_examples=[
            FewShotExample(
                text="Data may be sent abroad freely.",
                finding="NO",
                reasoning="No restriction is imposed.",
            )
        ],
    )
    return IndicatorEngine().compile_indicator("RDTII", pillar, indicator)


def _build_classifier(reasoner: FakeReasoner, *, seed: int = 7) -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=reasoner,
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
        seed=seed,
    )


def _finding_without_indicator(finding: Any) -> dict[str, Any]:
    """A finding's full content with the indicator label removed for comparison."""
    data = finding.model_dump()
    data.pop("indicator", None)
    return data


# --------------------------------------------------------------------------- #
# Hypothesis strategies
# --------------------------------------------------------------------------- #

# Pillars drawn from the named mandatory/bonus set plus arbitrary "other"
# pillars, so the property covers every loaded indicator (R3.9, R9.5), not only
# the named pillars.
_pillar_st = st.one_of(
    st.sampled_from(NAMED_PILLARS),
    st.integers(min_value=1, max_value=99),
)
_indicator_id_st = st.builds(
    lambda pillar, sub: f"{pillar}.{sub}",
    _pillar_st,
    st.integers(min_value=1, max_value=50),
)


@st.composite
def loaded_indicator_ids(draw: st.DrawFn) -> list[str]:
    """Generate a non-empty set of distinct indicator ids spanning pillars.

    Guarantees at least one mandatory and one bonus indicator are present so each
    example genuinely mixes the pillar classes the design distinguishes, then
    adds an arbitrary spread of further ids.
    """
    mandatory = f"{draw(st.sampled_from(MANDATORY_PILLARS))}.{draw(st.integers(1, 50))}"
    bonus = f"{draw(st.sampled_from(BONUS_PILLARS))}.{draw(st.integers(1, 50))}"
    extra = draw(st.lists(_indicator_id_st, min_size=0, max_size=6))
    # Preserve first-seen order while de-duplicating (ids must be distinct so each
    # maps to exactly one finding).
    ordered: list[str] = []
    for indicator_id in [mandatory, bonus, *extra]:
        if indicator_id not in ordered:
            ordered.append(indicator_id)
    return ordered


# --------------------------------------------------------------------------- #
# Property 13 -- uniform execution across a loaded set
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(indicator_ids=loaded_indicator_ids(), seed=st.integers(min_value=0, max_value=2**31 - 1))
def test_identical_pipeline_runs_for_every_loaded_indicator(
    indicator_ids: list[str], seed: int
) -> None:
    """Every loaded indicator runs the identical two-pass + anti-hallucination path.

    Feature: rdtii-aegis, Property 13
    **Validates: Requirements 3.9, 9.5**
    """
    reasoner = FakeReasoner(_positive_verdict_json())
    classifier = _build_classifier(reasoner, seed=seed)
    clause = _make_clause()
    indicators = [
        _compile_indicator(
            indicator_id,
            name=f"Indicator {indicator_id}",
            definition=f"Definition for indicator {indicator_id}.",
        )
        for indicator_id in indicator_ids
    ]

    findings = classifier.classify(
        [clause], indicators, {DOCUMENT_ID: _make_document_ref()}
    )

    # One clause -> exactly one Pass-1 candidate per indicator -> one finding each,
    # in load order. No indicator is skipped or special-cased by pillar.
    assert [f.indicator for f in findings] == indicator_ids

    # The reasoner is invoked once per (indicator, candidate) -- the identical
    # two-pass call -- with identical deterministic decoding on every call,
    # regardless of pillar (R3.9, R15.3, R15.4).
    assert len(reasoner.calls) == len(indicators)
    expected_options = {"temperature": 0.0, "top_p": 1.0, "seed": seed}
    for call in reasoner.calls:
        assert call["role"] == "reasoner"
        assert call["options"] == expected_options

    # The anti-hallucination verbatim slicing runs uniformly: every finding is a
    # positive whose verbatim is an exact, >=20-word slice of the source clause.
    for finding in findings:
        assert finding.finding == FindingType.POSITIVE
        assert finding.verbatim_text == CLAUSE_TEXT
        assert finding.verbatim_text in clause.text
        assert len(finding.verbatim_text.split()) >= 20

    # Strongest uniformity statement: given an identical clause + verdict, the
    # produced finding is identical for mandatory, bonus, and other pillars --
    # the indicator label is the only thing that varies.
    distinct = {
        json.dumps(_finding_without_indicator(f), sort_keys=True, default=str)
        for f in findings
    }
    assert len(distinct) == 1


# --------------------------------------------------------------------------- #
# Property 13 -- pillar invariance (mandatory vs bonus)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    mandatory_pillar=st.sampled_from(MANDATORY_PILLARS),
    bonus_pillar=st.sampled_from(BONUS_PILLARS),
    sub_a=st.integers(min_value=1, max_value=50),
    sub_b=st.integers(min_value=1, max_value=50),
)
def test_mandatory_and_bonus_indicators_yield_identical_findings(
    mandatory_pillar: int, bonus_pillar: int, sub_a: int, sub_b: int
) -> None:
    """A mandatory and a bonus indicator differing only by id give identical findings.

    Feature: rdtii-aegis, Property 13
    **Validates: Requirements 3.9, 9.5**
    """
    mandatory_id = f"{mandatory_pillar}.{sub_a}"
    bonus_id = f"{bonus_pillar}.{sub_b}"
    name = "Cross-border data transfer"
    definition = "Whether the law restricts cross-border transfer of personal data."

    verdict = _positive_verdict_json()
    clause = _make_clause()

    mandatory_reasoner = FakeReasoner(verdict)
    bonus_reasoner = FakeReasoner(verdict)

    mandatory_findings = _build_classifier(mandatory_reasoner).classify(
        [clause],
        [_compile_indicator(mandatory_id, name=name, definition=definition)],
        {DOCUMENT_ID: _make_document_ref()},
    )
    bonus_findings = _build_classifier(bonus_reasoner).classify(
        [clause],
        [_compile_indicator(bonus_id, name=name, definition=definition)],
        {DOCUMENT_ID: _make_document_ref()},
    )

    # The two-pass process executes once for each, identically.
    assert len(mandatory_findings) == len(bonus_findings) == 1
    assert mandatory_reasoner.calls[0]["options"] == bonus_reasoner.calls[0]["options"]

    mandatory_finding = mandatory_findings[0]
    bonus_finding = bonus_findings[0]

    # The indicator label is the only difference; everything the anti-hallucination
    # pipeline produces (finding type, confidence, verbatim, citation span,
    # translation) is identical -- pillar membership never branches the path.
    assert mandatory_finding.indicator == mandatory_id
    assert bonus_finding.indicator == bonus_id
    assert _finding_without_indicator(mandatory_finding) == _finding_without_indicator(
        bonus_finding
    )
