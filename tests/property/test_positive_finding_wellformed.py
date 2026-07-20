"""Property test for well-formed positive findings.

Feature: rdtii-aegis, Property 11

Property 11: Positive findings are well-formed.
*For any* positive Finding, the confidence score lies in ``[0.0, 1.0]``, the
verbatim quote contains at least 20 words and is a substring of the source
clause text, and the matched indicator identifier and a one-sentence reasoning
statement are both present.

**Validates: Requirements 3.3, 3.4, 3.5**

The Two-Pass Classifier's second pass (:mod:`aegis.classifier.pass2`) is
exercised end-to-end with deterministic, dependency-free fakes:

- ``_unit_embedder`` maps every text to the same vector so the single indexed
  clause is always retrieved -- no live Qdrant/BGE-M3.
- ``FakeReasoner`` replays a strict-JSON positive verdict that quotes a
  contiguous >=20-word span of the generated clause -- no live Ollama/Qwen.
- ``IdentityTranslator`` (the Pass-2 default) stands in for NLLB; English
  clauses never invoke it.

Because the verbatim quote is *located and re-sliced from the clause* (never
regenerated), the property proves that any positive finding the classifier emits
carries an in-source quote of at least 20 words, a confidence inside the unit
interval, a matched indicator id, and a one-sentence reasoning statement.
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

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

# A Verbatim_Quote for a positive finding must be at least 20 words (R3.4).
_MIN_VERBATIM_WORDS = 20

_DOCUMENT_ID = "doc-1"
_SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# Whitespace-free lowercase word tokens. Joining these with single spaces makes
# any contiguous slice an exact substring of the clause and keeps word counts
# (via ``str.split``) unambiguous.
_WORD = st.text(
    alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
    min_size=1,
    max_size=10,
)

# Mandatory (6.x/7.x) and bonus (8.x/9.x/12.x) indicators all run this path.
_INDICATOR_IDS = st.sampled_from(
    ["6.1", "6.4", "6.5", "7.1", "7.4", "8.2", "9.3", "12.1"]
)


# --------------------------------------------------------------------------- #
# Deterministic fakes (no live Ollama / Qdrant / NLLB)
# --------------------------------------------------------------------------- #


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector, so the single indexed clause is retrieved."""
    return [[1.0, 0.0, 0.0] for _ in texts]


class FakeReasoner:
    """A deterministic reasoner backbone that replays one strict-JSON response."""

    def __init__(self, response: str) -> None:
        self._response = response

    def generate(
        self,
        role: Any,
        prompt: str,
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        return {"response": self._response}


def _make_document_ref() -> DocumentRef:
    provenance = Provenance(
        source_url=_SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )
    stored = StoredDocument.create(
        document_id=_DOCUMENT_ID, content=b"PDPA 2012 content", provenance=provenance
    )
    return DocumentRef(stored=stored, title="Personal Data Protection Act 2012")


def _make_indicator(indicator_id: str):
    """Compile a single indicator the way the Indicator Engine would (task 5.4)."""
    indicator = Indicator(
        id=indicator_id,
        name="Cross-border data transfer",
        definition="Whether the law restricts cross-border transfer of personal data.",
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
    pillar = int(indicator_id.split(".")[0])
    return IndicatorEngine().compile_indicator("RDTII", pillar, indicator)


def _build_classifier(reasoner: FakeReasoner) -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=reasoner,
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
        seed=7,
    )


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def clause_text_and_quote(draw: st.DrawFn) -> tuple[str, str]:
    """Generate a clause whose text contains a contiguous >=20-word quote span.

    A list of ``n_words`` whitespace-free tokens is joined with single spaces to
    form the clause text. A contiguous slice of at least 20 of those tokens is
    re-joined to form the quote, so the quote is guaranteed to be an exact
    in-source substring with at least 20 words. The size range straddles the
    20-word boundary so examples exercise both minimal and longer quotes.
    """
    n_words = draw(st.integers(min_value=_MIN_VERBATIM_WORDS, max_value=60))
    words = draw(st.lists(_WORD, min_size=n_words, max_size=n_words))
    clause_text = " ".join(words)

    start = draw(st.integers(min_value=0, max_value=n_words - _MIN_VERBATIM_WORDS))
    length = draw(st.integers(min_value=_MIN_VERBATIM_WORDS, max_value=n_words - start))
    quote = " ".join(words[start : start + length])
    return clause_text, quote


@st.composite
def one_sentence_reasoning(draw: st.DrawFn) -> str:
    """Generate a non-empty, single-sentence reasoning statement (R3.5)."""
    words = draw(st.lists(_WORD, min_size=3, max_size=12))
    return " ".join(words).capitalize() + "."


# --------------------------------------------------------------------------- #
# Property 11
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    clause_quote=clause_text_and_quote(),
    confidence=st.floats(min_value=0.6, max_value=1.0, allow_nan=False),
    reasoning=one_sentence_reasoning(),
    indicator_id=_INDICATOR_IDS,
)
def test_positive_findings_are_well_formed(
    clause_quote: tuple[str, str],
    confidence: float,
    reasoning: str,
    indicator_id: str,
) -> None:
    """Every positive finding the classifier emits is well-formed.

    Feature: rdtii-aegis, Property 11
    **Validates: Requirements 3.3, 3.4, 3.5**
    """
    clause_text, quote = clause_quote
    response = json.dumps(
        {
            "indicator": indicator_id,
            "finding": "POSITIVE",
            "confidence": confidence,
            "quote": quote,
            "reasoning": reasoning,
        }
    )

    classifier = _build_classifier(FakeReasoner(response))
    clause = Clause.create(
        document_id=_DOCUMENT_ID,
        path=["Act", "Part IX", "S.26", "(1)"],
        text=clause_text,
        char_offset_start=100,
        char_offset_end=100 + len(clause_text),
        language="en",
    )

    findings = classifier.classify(
        [clause], [_make_indicator(indicator_id)], {_DOCUMENT_ID: _make_document_ref()}
    )

    assert len(findings) == 1
    finding = findings[0]

    # It is a positive finding (R3.3).
    assert finding.finding == FindingType.POSITIVE

    # Confidence lies in the unit interval (R3.3).
    assert 0.0 <= finding.confidence <= 1.0

    # The verbatim quote has at least 20 words and is an exact slice of the
    # source clause text -- located and re-sliced, never regenerated (R3.4).
    assert len(finding.verbatim_text.split()) >= _MIN_VERBATIM_WORDS
    assert finding.verbatim_text in clause.text

    # The matched indicator identifier is present and attributed (R3.5).
    assert finding.indicator == indicator_id

    # A one-sentence reasoning statement is present (R3.5).
    assert finding.reasoning.strip()
    assert finding.reasoning == reasoning

    # The citation's character offsets span exactly the cited bytes, so a reader
    # can re-derive the verbatim quote from the source buffer (R3.4, R15.1).
    span = finding.citation.char_offset_end - finding.citation.char_offset_start
    assert span == len(finding.verbatim_text)
    rel_start = finding.citation.char_offset_start - clause.char_offset_start
    assert clause.text[rel_start : rel_start + span] == finding.verbatim_text
