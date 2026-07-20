"""Unit tests for Anti-Hallucination Layer 4, Layer 5, and the export gate (task 7.8).

Layer 4 — Source Authority Gate (R8.6, R8.7): Tier 1 is authoritative; Tier 2
passes but is flagged for secondary-source verification; Tier 3 can never be
authoritative and is downgraded to a non-binding ``NO_EVIDENCE`` note.

Layer 5 — Confidence Thresholding (R8.8-R8.10): confidence ``< 0.6`` is
rejected; ``[0.6, 0.8]`` requires human approval; ``> 0.8`` is accepted pending
sign-off.

Export gate (R8.11, R8.12): a finding is exportable iff it carries a recorded
human sign-off.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegis.antihallucination import (
    APPROVAL_UPPER,
    REJECT_BELOW,
    AuthorityResult,
    ConfidenceBand,
    ConfidenceResult,
    authority_gate,
    classify_confidence,
    confidence_gate,
    downgrade_to_non_binding,
    export_gate,
    is_authoritative_tier,
    is_exportable,
)
from aegis.models import (
    AuthorityTier,
    CandidateFinding,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)

SOURCE = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    "prescribed under this Act."
)


def make_citation(tier: AuthorityTier = AuthorityTier.TIER_1) -> Citation:
    return Citation(
        document_title="PDPA 2012",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 6, 15, tzinfo=UTC),
        document_sha256="a" * 64,
        char_offset_start=0,
        char_offset_end=len(SOURCE),
        authority_tier=tier,
    )


def make_candidate(
    *,
    tier: AuthorityTier = AuthorityTier.TIER_1,
    finding: FindingType = FindingType.POSITIVE,
    confidence: float = 0.9,
    verbatim_text: str = SOURCE,
) -> CandidateFinding:
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="7.1",
        finding=finding,
        confidence=confidence,
        citation=make_citation(tier),
        verbatim_text=verbatim_text,
        reasoning="Test candidate.",
    )


def make_finding(*, signoff: HumanSignoff | None) -> Finding:
    return Finding(
        jurisdiction="Singapore",
        indicator="7.1",
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=make_citation(),
        verbatim_text=SOURCE,
        reasoning="Test finding.",
        temporal_status="CURRENT",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=signoff,
    )


# --------------------------------------------------------------------------- #
# Layer 4 — Source Authority Gate (R8.6, R8.7)
# --------------------------------------------------------------------------- #


def test_tier1_passes_as_authoritative() -> None:
    result = authority_gate(make_candidate(tier=AuthorityTier.TIER_1))
    assert isinstance(result, AuthorityResult)
    assert result.verdict.decision == "PASS"
    assert result.authoritative is True
    assert result.requires_secondary_source is False
    assert result.downgraded is None


def test_tier2_passes_but_is_flagged_for_secondary_source() -> None:
    result = authority_gate(make_candidate(tier=AuthorityTier.TIER_2))
    assert result.verdict.decision == "FLAG"
    assert result.passed is True
    assert result.flagged is True
    assert result.authoritative is True
    assert result.requires_secondary_source is True
    assert "secondary" in result.verdict.reason.lower()


def test_tier3_never_authoritative_and_is_downgraded() -> None:
    candidate = make_candidate(tier=AuthorityTier.TIER_3)
    result = authority_gate(candidate)
    assert result.verdict.decision == "REJECT"
    assert result.authoritative is False
    assert result.downgraded is not None
    # The downgrade is a non-binding NO_EVIDENCE note with zeroed confidence.
    assert result.downgraded.finding == FindingType.NO_EVIDENCE
    assert result.downgraded.confidence == 0.0
    # The original candidate is never mutated.
    assert candidate.finding == FindingType.POSITIVE
    assert candidate.confidence == 0.9


def test_is_authoritative_tier() -> None:
    assert is_authoritative_tier(AuthorityTier.TIER_1) is True
    assert is_authoritative_tier(AuthorityTier.TIER_2) is True
    assert is_authoritative_tier(AuthorityTier.TIER_3) is False


def test_downgrade_leaves_non_positive_unchanged() -> None:
    candidate = make_candidate(
        tier=AuthorityTier.TIER_3,
        finding=FindingType.NO_EVIDENCE,
        confidence=0.0,
        verbatim_text="",
    )
    assert downgrade_to_non_binding(candidate) is candidate


def test_tier3_preserves_quote_and_citation_on_downgrade() -> None:
    candidate = make_candidate(tier=AuthorityTier.TIER_3)
    downgraded = authority_gate(candidate).downgraded
    assert downgraded is not None
    assert downgraded.verbatim_text == SOURCE
    assert downgraded.citation.authority_tier == AuthorityTier.TIER_3


# --------------------------------------------------------------------------- #
# Layer 5 — Confidence Thresholding (R8.8-R8.10)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("confidence", "band"),
    [
        (0.0, ConfidenceBand.REJECTED),
        (0.59, ConfidenceBand.REJECTED),
        (0.6, ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL),
        (0.7, ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL),
        (0.8, ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL),
        (0.81, ConfidenceBand.ACCEPTED_PENDING_SIGNOFF),
        (1.0, ConfidenceBand.ACCEPTED_PENDING_SIGNOFF),
    ],
)
def test_classify_confidence_bands(confidence: float, band: ConfidenceBand) -> None:
    assert classify_confidence(confidence) == band


def test_confidence_below_threshold_is_rejected() -> None:
    result = confidence_gate(make_candidate(confidence=0.4))
    assert isinstance(result, ConfidenceResult)
    assert result.verdict.decision == "REJECT"
    assert result.band == ConfidenceBand.REJECTED
    assert result.passed is False


def test_confidence_in_approval_band_passes_and_requires_approval() -> None:
    for confidence in (REJECT_BELOW, 0.7, APPROVAL_UPPER):
        result = confidence_gate(make_candidate(confidence=confidence))
        assert result.verdict.decision == "PASS"
        assert result.requires_approval is True
        assert result.pending_signoff is False


def test_confidence_above_upper_band_is_pending_signoff() -> None:
    result = confidence_gate(make_candidate(confidence=0.95))
    assert result.verdict.decision == "PASS"
    assert result.band == ConfidenceBand.ACCEPTED_PENDING_SIGNOFF
    assert result.pending_signoff is True
    assert result.requires_approval is False


def test_confidence_bands_partition_the_range() -> None:
    # Every confidence in [0,1] maps to exactly one band with no gaps.
    bands = {classify_confidence(i / 100) for i in range(101)}
    assert bands == set(ConfidenceBand)


# --------------------------------------------------------------------------- #
# Export gate (R8.11, R8.12)
# --------------------------------------------------------------------------- #


def test_export_blocked_without_signoff() -> None:
    finding = make_finding(signoff=None)
    assert is_exportable(finding) is False
    result = export_gate(finding)
    assert result.decision == "REJECT"
    assert result.rejected is True


def test_export_allowed_with_signoff() -> None:
    signoff = HumanSignoff(
        reviewer_id="analyst-1",
        decision="APPROVE",
        timestamp=datetime(2026, 6, 16, tzinfo=UTC),
    )
    finding = make_finding(signoff=signoff)
    assert is_exportable(finding) is True
    result = export_gate(finding)
    assert result.decision == "PASS"
    assert "analyst-1" in result.reason


def test_export_gate_matches_finding_property() -> None:
    # The framework-level gate delegates to the Finding model's own rule:
    # is_exportable(finding) <=> finding.human_signoff is not None.
    no_signoff = make_finding(signoff=None)
    assert is_exportable(no_signoff) == no_signoff.is_exportable

    signed = make_finding(
        signoff=HumanSignoff(
            reviewer_id="r1", decision="APPROVE", timestamp=datetime(2026, 1, 1, tzinfo=UTC)
        )
    )
    assert is_exportable(signed) == signed.is_exportable
