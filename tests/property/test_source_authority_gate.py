"""Property test for the source authority gate (Anti-Hallucination Layer 4).

Feature: rdtii-aegis, Property 28

Property 28: Source authority gate.
*For any* candidate Finding: one from a Tier-3 source never becomes an
authoritative Finding, and one from a Tier-2 source that otherwise passes is
flagged as requiring secondary-source verification.

**Validates: Requirements 8.6, 8.7**

Layer 4 (:mod:`aegis.antihallucination.authority_gate`) is a pure, deterministic
gate keyed solely off the candidate's ``citation.authority_tier``, so the
property is proven directly against ``authority_gate`` with no live discovery,
LLM, or graph. The two clauses of the property are exercised across the whole
candidate space (every tier, every finding type, arbitrary confidence and
verbatim text):

* **Tier-3 sources are never authoritative (R8.6).** For *any* Tier-3 candidate
  the result is non-authoritative and rejected (``REJECT``), so it can never
  proceed downstream as an authoritative finding. A positive Tier-3 candidate is
  additionally downgraded to a non-binding ``NO_EVIDENCE`` note with zeroed
  confidence, and the original candidate is never mutated.
* **Tier-2 sources are flagged for secondary-source verification (R8.7).** For
  *any* Tier-2 candidate the result passes (it stays authoritative and proceeds)
  but is ``FLAG``-ged with ``requires_secondary_source`` set.
* **Tier-1 sources pass cleanly** as authoritative with no secondary-source flag
  and no downgrade — the well-formed complement that keeps the verdict total.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.antihallucination import (
    AuthorityResult,
    authority_gate,
    is_authoritative_tier,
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

# A representative authoritative passage; the gate ignores its content (it keys
# only off the authority tier), so any non-empty text exercises the path.
_SAMPLE_TEXT = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    "prescribed under this Act."
)

_FINDING_TYPES = (
    FindingType.POSITIVE,
    FindingType.NO_EVIDENCE,
    FindingType.NO_EVIDENCE_FOUND,
)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def candidate_findings(draw: st.DrawFn) -> CandidateFinding:
    """An arbitrary candidate finding spanning the whole authority-gate input space.

    Varies the source authority tier (Tier 1 / 2 / 3), the finding type
    (positive / no-evidence / confirmed-absence), the confidence over the full
    ``[0, 1]`` range, and the verbatim text, so the property is asserted across
    every combination the gate can receive.
    """
    tier = draw(st.sampled_from(list(AuthorityTier)))
    finding = draw(st.sampled_from(_FINDING_TYPES))
    confidence = draw(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    verbatim_text = draw(
        st.one_of(st.just(_SAMPLE_TEXT), st.text(max_size=80))
    )

    citation = Citation(
        document_title="Source document",
        source_url=_SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_sha256="0" * 64,
        char_offset_start=0,
        char_offset_end=len(verbatim_text),
        authority_tier=tier,
    )
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="7.1",
        finding=finding,
        confidence=confidence,
        citation=citation,
        verbatim_text=verbatim_text,
        reasoning="Test candidate.",
    )


# --------------------------------------------------------------------------- #
# Property 28 — the source authority gate (R8.6, R8.7)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(cf=candidate_findings())
def test_source_authority_gate_enforces_tier_rules(cf: CandidateFinding) -> None:
    """Tier-3 is never authoritative; Tier-2 passes but is flagged for verification.

    Feature: rdtii-aegis, Property 28
    **Validates: Requirements 8.6, 8.7**
    """
    original_finding = cf.finding
    original_confidence = cf.confidence

    result = authority_gate(cf)

    # The gate always returns a well-formed result reporting the tier it judged.
    assert isinstance(result, AuthorityResult)
    assert result.tier == cf.citation.authority_tier
    # The reported authoritativeness agrees with the standalone tier predicate.
    assert result.authoritative == is_authoritative_tier(cf.citation.authority_tier)

    if cf.citation.authority_tier == AuthorityTier.TIER_3:
        # R8.6 — a Tier-3 source can never produce an authoritative finding: it
        # is non-authoritative and rejected, so it cannot proceed downstream.
        assert result.authoritative is False
        assert result.verdict.decision == "REJECT"
        assert result.passed is False
        assert result.requires_secondary_source is False
        # The positive candidate is downgraded to a non-binding NO_EVIDENCE note
        # with zeroed confidence; a non-positive candidate is left as-is.
        assert result.downgraded is not None
        if original_finding == FindingType.POSITIVE:
            assert result.downgraded.finding == FindingType.NO_EVIDENCE
            assert result.downgraded.confidence == 0.0
        else:
            assert result.downgraded.finding == original_finding
        # The original candidate is never mutated by the gate.
        assert cf.finding == original_finding
        assert cf.confidence == original_confidence

    elif cf.citation.authority_tier == AuthorityTier.TIER_2:
        # R8.7 — a Tier-2 source stays authoritative and is allowed to proceed,
        # but is flagged as requiring secondary-source verification.
        assert result.authoritative is True
        assert result.verdict.decision == "FLAG"
        assert result.passed is True
        assert result.flagged is True
        assert result.requires_secondary_source is True
        assert result.downgraded is None

    else:  # Tier 1 — authoritative primary source passes cleanly.
        assert result.tier == AuthorityTier.TIER_1
        assert result.authoritative is True
        assert result.verdict.decision == "PASS"
        assert result.passed is True
        assert result.requires_secondary_source is False
        assert result.downgraded is None
