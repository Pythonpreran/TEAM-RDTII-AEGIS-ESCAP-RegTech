"""Property test for no-evidence classifier results.

Feature: rdtii-aegis, Property 12

Property 12: No-evidence results emit no positive finding.
*For any* clause and indicator with no supporting evidence, the Classifier
outputs a NO_EVIDENCE result with confidence exactly 0.0 and emits no positive
Finding for that clause and indicator.

**Validates: Requirements 3.8**

The Pass-2 classifier (:mod:`aegis.classifier.pass2`) is exercised against a
deterministic fake reasoner backbone and an in-memory vector store, so the
property is proven without a live Ollama/Qwen backbone or a Qdrant server.

A reasoner verdict represents *no supporting evidence* in any of these shapes,
all of which the classifier must collapse to ``NO_EVIDENCE`` at confidence
``0.0`` (R3.8):

- an explicit negative label (``NO_EVIDENCE`` / ``NO`` / ``none`` / ...),
  regardless of the confidence the model attached;
- a positive label with zero confidence;
- a positive label with an empty / whitespace-only supporting quote;
- an unrecognised label (the safe default is no-evidence).

The generators below construct exactly these no-evidence verdicts (and never a
well-formed positive one), so the precondition "no supporting evidence" always
holds and the property's conclusion can be checked end to end.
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
from aegis.classifier.pass2 import (
    _NEGATIVE_TOKENS,
    _POSITIVE_TOKENS,
    DocumentRef,
    Pass2Classifier,
    normalize_finding_type,
    parse_llm_verdict,
)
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

DOCUMENT_ID = "doc-1"
SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# Indicator identifiers spanning mandatory (6.x, 7.x) and bonus (8.x, 9.x, 12.x)
# pillars, so the no-evidence guarantee is checked across the uniform pipeline.
_INDICATOR_IDS = ["6.1", "6.5", "7.1", "7.4", "8.2", "9.3", "12.1"]

# Unknown labels: tokens that are in neither the positive nor the negative
# vocabulary, so the classifier's safe default (no-evidence) applies.
_UNKNOWN_LABELS = ["maybe", "uncertain", "unclear", "partial", "review", "todo", "xyz"]


# --------------------------------------------------------------------------- #
# Deterministic fakes (no live backbone / vector DB)
# --------------------------------------------------------------------------- #


class FakeReasoner:
    """A reasoner backbone that replays a single canned JSON verdict string.

    Every ``generate`` call returns the same Ollama-style ``{"response": ...}``
    payload, so a generated no-evidence verdict is applied to every evaluated
    candidate. Decoding options are ignored here (their determinism is covered
    by the Pass-2 unit tests).
    """

    def __init__(self, raw_response: str) -> None:
        self._raw_response = raw_response

    def generate(
        self,
        role: Any,
        prompt: str,
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        return {"response": self._raw_response}


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector so all indexed clauses are retrieved."""
    return [[1.0, 0.0, 0.0] for _ in texts]


def _build_classifier(raw_response: str) -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=FakeReasoner(raw_response),
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
        seed=7,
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


def _make_indicator(indicator_id: str):
    """Compile a single indicator exactly as the Indicator Engine would."""
    pillar = int(indicator_id.split(".", 1)[0])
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
    return IndicatorEngine().compile_indicator("RDTII", pillar, indicator)


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #


def _recase(draw: st.DrawFn, token: str) -> str:
    """Randomly upper/lower/title-case a label, mirroring real model output."""
    transform = draw(st.sampled_from([str.lower, str.upper, str.title, lambda s: s]))
    return transform(token)


@st.composite
def no_evidence_verdicts(draw: st.DrawFn) -> dict[str, Any]:
    """Generate a reasoner verdict dict that denotes *no supporting evidence*.

    Each generated verdict is constructed so that, after parsing/normalization,
    it must resolve to ``NO_EVIDENCE`` at confidence ``0.0`` -- it is never a
    well-formed positive verdict (positive label + confidence > 0 + non-empty
    quote). The four categories cover the distinct no-evidence shapes the
    classifier must defend against.
    """
    category = draw(
        st.sampled_from(
            ["explicit_negative", "positive_zero_conf", "positive_empty_quote", "unknown_label"]
        )
    )
    confidence = draw(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    quote = draw(st.text(max_size=120))
    reasoning = draw(st.text(max_size=60))

    if category == "explicit_negative":
        # An explicit negative label always wins, regardless of confidence/quote.
        label = _recase(draw, draw(st.sampled_from(sorted(_NEGATIVE_TOKENS))))
    elif category == "positive_zero_conf":
        # Positive label but zero confidence -> cannot be positive (R3.8).
        label = _recase(draw, draw(st.sampled_from(sorted(_POSITIVE_TOKENS))))
        confidence = 0.0
    elif category == "positive_empty_quote":
        # Positive label but no supporting quote -> cannot be positive (R3.8).
        label = _recase(draw, draw(st.sampled_from(sorted(_POSITIVE_TOKENS))))
        quote = draw(st.sampled_from(["", " ", "\n", "\t  ", "   \n "]))
    else:  # unknown_label
        # Unrecognised label -> safe default is no-evidence.
        label = _recase(draw, draw(st.sampled_from(_UNKNOWN_LABELS)))

    return {
        "indicator": draw(st.sampled_from(_INDICATOR_IDS)),
        "finding": label,
        "confidence": confidence,
        "quote": quote,
        "reasoning": reasoning,
    }


@st.composite
def clauses(draw: st.DrawFn, *, min_size: int = 1, max_size: int = 4) -> list[Clause]:
    """Generate clauses with distinct content-addressed ids in one document.

    Sizes stay at or below the Pass-1 top-k bound (10) so every clause is
    retrieved and evaluated, making the per-(clause, indicator) count exact.
    """
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    out: list[Clause] = []
    for i in range(n):
        text = draw(st.text(min_size=1, max_size=80))
        language = draw(st.sampled_from(["en", "th", "pt", "hi"]))
        out.append(
            Clause.create(
                document_id=DOCUMENT_ID,
                path=[f"S.{i}"],
                text=text,
                char_offset_start=i,
                char_offset_end=i + len(text),
                language=language,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Property 12 — classifier level (the headline guarantee)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    clause_set=clauses(),
    indicator_ids=st.lists(
        st.sampled_from(_INDICATOR_IDS), min_size=1, max_size=3, unique=True
    ),
    verdict=no_evidence_verdicts(),
)
def test_no_evidence_emits_no_positive_finding(
    clause_set: list[Clause], indicator_ids: list[str], verdict: dict[str, Any]
) -> None:
    """No-evidence verdicts yield NO_EVIDENCE@0.0 and never a positive finding.

    Feature: rdtii-aegis, Property 12
    **Validates: Requirements 3.8**
    """
    classifier = _build_classifier(json.dumps(verdict))
    indicators = [_make_indicator(i) for i in indicator_ids]

    findings = classifier.classify(clause_set, indicators, {DOCUMENT_ID: _make_document_ref()})

    # Exactly one candidate finding per (clause, indicator) -- none silently dropped.
    assert len(findings) == len(clause_set) * len(indicators)

    for finding in findings:
        # The classifier never emits a positive finding for no-evidence input.
        assert finding.finding == FindingType.NO_EVIDENCE
        assert finding.finding != FindingType.POSITIVE
        # NO_EVIDENCE carries confidence exactly 0.0 (R3.8).
        assert finding.confidence == 0.0
        # No supporting passage was found, so no verbatim quote/translation.
        assert finding.verbatim_text == ""
        assert finding.verbatim_text_translation is None
        # The result is still attributed and traceable to an evaluated clause.
        assert finding.indicator in indicator_ids
        assert finding.citation.document_sha256


# --------------------------------------------------------------------------- #
# Property 12 — verdict-normalization level (the underlying rule)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(verdict=no_evidence_verdicts())
def test_no_evidence_verdict_parses_to_zero_confidence_non_positive(
    verdict: dict[str, Any],
) -> None:
    """Parsing any no-evidence verdict yields NO_EVIDENCE with confidence 0.0.

    Feature: rdtii-aegis, Property 12
    **Validates: Requirements 3.8**
    """
    parsed = parse_llm_verdict(json.dumps(verdict), indicator_id=verdict["indicator"])

    assert parsed.finding == FindingType.NO_EVIDENCE
    assert parsed.is_positive is False
    assert parsed.confidence == 0.0

    # The normalization rule itself never promotes these inputs to POSITIVE.
    normalized = normalize_finding_type(
        verdict["finding"], parsed.confidence, parsed.quote
    )
    assert normalized == FindingType.NO_EVIDENCE
