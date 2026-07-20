"""Unit tests for the RDTII ground-truth comparison (task 16.1).

Covers the Validation Service's comparison of system findings to ESCAP published
RDTII country profiles (R16):
- agreement/disagreement tallies are reported and internally consistent (R16.2);
- a disagreement names the indicator and carries the differing system finding(s)
  (R16.3);
- a disagreement whose indicator cannot be identified is still reported with the
  differing finding and an explicit unresolved-indicator note (R16.4);
- profile lookup by jurisdiction respects "where a published profile exists"
  (R16.1).

No external services are involved; the in-memory profile registry backs the
jurisdiction lookup.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)
from aegis.validation import (
    ComparisonVerdict,
    GroundTruthValidator,
    InMemoryProfileRegistry,
    ProfileNotFoundError,
    ProfileScore,
    PublishedProfile,
    ValidationReport,
)

# A 20+ word verbatim quote satisfying the POSITIVE finding invariant (R3.4).
VERBATIM = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    "prescribed under this Act to ensure a comparable standard of protection."
)


def _citation() -> Citation:
    return Citation(
        document_title="Personal Data Protection Act 2012",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_sha256="a" * 64,
        article="26",
        section="1",
        char_offset_start=45230,
        char_offset_end=45498,
        authority_tier=AuthorityTier.TIER_1,
    )


def make_finding(
    *,
    indicator: str = "6.4",
    jurisdiction: str = "Singapore",
    finding_type: FindingType = FindingType.POSITIVE,
    confidence: float = 0.94,
) -> Finding:
    verbatim = VERBATIM if finding_type == FindingType.POSITIVE else ""
    conf = confidence if finding_type == FindingType.POSITIVE else 0.0
    return Finding(
        jurisdiction=jurisdiction,
        indicator=indicator,
        finding=finding_type,
        confidence=conf,
        citation=_citation(),
        verbatim_text=verbatim,
        reasoning="Establishes an adequacy-based conditional transfer regime.",
        temporal_status="CURRENT",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=HumanSignoff(
            reviewer_id="analyst-07",
            decision="APPROVE",
            timestamp=datetime(2026, 6, 16, 9, 0, tzinfo=UTC),
        ),
    )


def _profile(*scores: ProfileScore, jurisdiction: str = "Singapore") -> PublishedProfile:
    return PublishedProfile(jurisdiction=jurisdiction, scores=list(scores))


# --------------------------------------------------------------------------- #
# Tally consistency (R16.2 / Property 43)
# --------------------------------------------------------------------------- #


def test_tally_partitions_compared_indicators() -> None:
    profile = _profile(
        ProfileScore(indicator="6.1", regulated=True),
        ProfileScore(indicator="6.2", regulated=False),
        ProfileScore(indicator="6.3", regulated=True),
    )
    findings = [
        make_finding(indicator="6.1"),  # agree: both regulated
        make_finding(indicator="6.3", finding_type=FindingType.NO_EVIDENCE),  # disagree
        # 6.2: no finding => ABSENT, profile not regulated => agree
    ]
    report = GroundTruthValidator().compare(profile, findings)

    assert report.agreement_count + report.disagreement_count == (
        report.compared_indicator_count
    )
    assert report.compared_indicator_count == 3
    assert report.agreement_count == 2
    assert report.disagreement_count == 1


def test_report_construction_rejects_inconsistent_tally() -> None:
    with pytest.raises(ValueError):
        ValidationReport(
            jurisdiction="Singapore",
            profile_source="ESCAP",
            compared_indicator_count=5,  # inconsistent with the counts below
            agreement_count=1,
            disagreement_count=1,
            agreements=[],  # length 0 != agreement_count 1 -> also caught
            disagreements=[],
        )


# --------------------------------------------------------------------------- #
# Disagreement attribution (R16.3)
# --------------------------------------------------------------------------- #


def test_disagreement_names_indicator_and_differing_finding() -> None:
    profile = _profile(ProfileScore(indicator="6.2", regulated=False))
    differing = make_finding(indicator="6.2")  # system says regulated
    report = GroundTruthValidator().compare(profile, [differing])

    assert report.disagreement_count == 1
    dis = report.disagreements[0]
    assert dis.indicator == "6.2"
    assert dis.indicator_resolved is True
    assert dis.verdict is ComparisonVerdict.DISAGREE
    assert dis.profile_regulated is False
    assert dis.system_regulated is True
    assert differing in dis.system_findings
    assert "6.2" in dis.note


def test_system_omission_is_disagreement_with_empty_findings() -> None:
    # Profile says regulated, system produced no finding at all -> disagreement.
    profile = _profile(ProfileScore(indicator="7.1", regulated=True))
    report = GroundTruthValidator().compare(profile, [])

    assert report.disagreement_count == 1
    dis = report.disagreements[0]
    assert dis.indicator == "7.1"
    assert dis.system_regulated is False
    assert dis.system_findings == []
    assert "no finding" in dis.note.lower()


# --------------------------------------------------------------------------- #
# Unresolved indicator (R16.4)
# --------------------------------------------------------------------------- #


def test_blank_indicator_finding_is_unresolved_disagreement() -> None:
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    blank = make_finding(indicator="   ")  # whitespace-only => unidentifiable
    agreeing = make_finding(indicator="6.1")
    report = GroundTruthValidator().compare(profile, [agreeing, blank])

    unresolved = [d for d in report.disagreements if not d.indicator_resolved]
    assert len(unresolved) == 1
    dis = unresolved[0]
    assert dis.indicator is None
    assert dis.profile_regulated is None
    assert blank in dis.system_findings
    assert "unresolved" in dis.note.lower()
    # The tally still balances with the unresolved unit counted.
    assert report.agreement_count + report.disagreement_count == (
        report.compared_indicator_count
    )


def test_finding_for_indicator_absent_from_profile_is_unresolved() -> None:
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    # System asserts regulation for 9.9, which the profile never scored.
    extra = make_finding(indicator="9.9")
    agreeing = make_finding(indicator="6.1")
    report = GroundTruthValidator().compare(profile, [agreeing, extra])

    unresolved = [d for d in report.disagreements if not d.indicator_resolved]
    assert len(unresolved) == 1
    assert extra in unresolved[0].system_findings
    assert "9.9" in unresolved[0].note


# --------------------------------------------------------------------------- #
# Jurisdiction lookup (R16.1)
# --------------------------------------------------------------------------- #


def test_validate_resolves_profile_by_jurisdiction_case_insensitive() -> None:
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    registry = InMemoryProfileRegistry([profile])
    validator = GroundTruthValidator(registry)

    report = validator.validate("singapore", [make_finding(indicator="6.1")])
    assert report.agreement_count == 1


def test_validate_raises_when_no_profile_exists() -> None:
    validator = GroundTruthValidator(InMemoryProfileRegistry())
    with pytest.raises(ProfileNotFoundError):
        validator.validate("Atlantis", [])


def test_compare_only_considers_matching_jurisdiction() -> None:
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    # A finding from another jurisdiction must not influence the comparison.
    other = make_finding(indicator="6.1", jurisdiction="India")
    report = GroundTruthValidator().compare(profile, [other])

    # No Singapore finding => 6.1 is a disagreement (system omission), and the
    # India finding is ignored entirely (not an unresolved disagreement).
    assert report.compared_indicator_count == 1
    assert report.disagreement_count == 1
    assert report.disagreements[0].indicator == "6.1"


def test_validate_without_registry_raises() -> None:
    # validate() resolves the profile by jurisdiction (R16.1); with no registry
    # configured there is no profile to look up, so it must fail loudly rather
    # than silently produce an empty comparison.
    validator = GroundTruthValidator()
    with pytest.raises(ValueError):
        validator.validate("Singapore", [make_finding(indicator="6.1")])


# --------------------------------------------------------------------------- #
# Comparison completeness and system-stance derivation (R16.1)
# --------------------------------------------------------------------------- #


def test_agreement_on_regulated_indicator_attaches_corroborating_findings() -> None:
    # When the system and the profile agree that an indicator is regulated, the
    # comparison should carry the system finding(s) that corroborate it so a
    # judge can trace the agreement back to evidence (R16.1).
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    supporting = make_finding(indicator="6.1")  # POSITIVE => system REGULATED
    report = GroundTruthValidator().compare(profile, [supporting])

    assert report.agreement_count == 1
    agreement = report.agreements[0]
    assert agreement.indicator == "6.1"
    assert agreement.verdict is ComparisonVerdict.AGREE
    assert agreement.profile_regulated is True
    assert agreement.system_regulated is True
    assert supporting in agreement.system_findings


def test_confirmed_absence_finding_agrees_with_unregulated_profile() -> None:
    # A confirmed-absence determination (NO_EVIDENCE_FOUND) reads as the system
    # asserting "not regulated"; it must agree with a profile that scores the
    # indicator as not regulated (R16.1 stance derivation).
    profile = _profile(ProfileScore(indicator="6.7", regulated=False))
    absence = make_finding(
        indicator="6.7", finding_type=FindingType.NO_EVIDENCE_FOUND
    )
    report = GroundTruthValidator().compare(profile, [absence])

    assert report.agreement_count == 1
    assert report.disagreement_count == 0
    agreement = report.agreements[0]
    assert agreement.indicator == "6.7"
    assert agreement.system_regulated is False
    assert agreement.profile_regulated is False


def test_comparisons_ordered_by_natural_indicator_key() -> None:
    # Resolved comparisons are emitted in natural indicator order so "6.2" sorts
    # before "6.10" (numeric, not lexicographic) (R16.1 deterministic output).
    profile = _profile(
        ProfileScore(indicator="6.10", regulated=True),
        ProfileScore(indicator="6.2", regulated=True),
        ProfileScore(indicator="7.1", regulated=True),
    )
    findings = [
        make_finding(indicator="6.10"),
        make_finding(indicator="6.2"),
        make_finding(indicator="7.1"),
    ]
    report = GroundTruthValidator().compare(profile, findings)

    assert [a.indicator for a in report.agreements] == ["6.2", "6.10", "7.1"]


# --------------------------------------------------------------------------- #
# Unresolved-indicator boundary (R16.4)
# --------------------------------------------------------------------------- #


def test_non_positive_unidentifiable_finding_is_not_unresolved() -> None:
    # An unresolved disagreement is only raised for a system finding that
    # *asserts regulation* it cannot tie to a scored indicator. A NO_EVIDENCE
    # result with a blank indicator asserts no regulation, so it must not be
    # reported as an unresolved disagreement (R16.4).
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    agreeing = make_finding(indicator="6.1")
    blank_no_evidence = make_finding(
        indicator="   ", finding_type=FindingType.NO_EVIDENCE
    )
    report = GroundTruthValidator().compare(profile, [agreeing, blank_no_evidence])

    unresolved = [d for d in report.disagreements if not d.indicator_resolved]
    assert unresolved == []
    # Only the resolved 6.1 indicator is compared; the blank no-evidence finding
    # contributes no compared unit.
    assert report.compared_indicator_count == 1
    assert report.agreement_count == 1
    assert report.disagreement_count == 0


def test_multiple_unresolved_findings_each_reported() -> None:
    # Several regulation-asserting findings that cannot be attributed to any
    # profile indicator are each reported as a distinct unresolved disagreement,
    # each carrying its own differing finding and an unresolved note (R16.4).
    profile = _profile(ProfileScore(indicator="6.1", regulated=True))
    blank = make_finding(indicator="  ")  # unidentifiable
    off_profile = make_finding(indicator="9.9")  # not in the profile
    agreeing = make_finding(indicator="6.1")
    report = GroundTruthValidator().compare(profile, [agreeing, blank, off_profile])

    unresolved = [d for d in report.disagreements if not d.indicator_resolved]
    assert len(unresolved) == 2
    assert all(d.indicator is None for d in unresolved)
    assert all(d.profile_regulated is None for d in unresolved)
    assert all("unresolved" in d.note.lower() for d in unresolved)
    reported = [f for d in unresolved for f in d.system_findings]
    assert blank in reported
    assert off_profile in reported
    # Tally still balances with both unresolved units counted (R16.2 invariant).
    assert report.agreement_count + report.disagreement_count == (
        report.compared_indicator_count
    )
