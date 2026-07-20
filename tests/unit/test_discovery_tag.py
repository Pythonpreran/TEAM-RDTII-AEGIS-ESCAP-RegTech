"""Unit tests for the Discovery-Tag agent (MASTER_PLAN 0.4 §5).

Covers the NEW vs KNOWN classification that drives the dedicated ``Discovery
Tag`` export column:

- an empty baseline tags every finding ``NEW`` (the default when no catalogue is
  supplied);
- a finding whose (jurisdiction, law, article/section) is in the baseline is
  tagged ``KNOWN``;
- normalization folds case/whitespace and tolerates ``Section 26`` / ``S.26`` /
  ``S. 26`` / ``sec 26`` / bare ``26`` provision-label variants;
- a finding can match on its law title *or* its law number;
- ``tag_findings`` returns copies carrying the resolved tag and leaves the
  originals (and their ``discovery_tags`` list) untouched.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from aegis.agents.discovery_tag import (
    KnownProvision,
    KnownProvisionBaseline,
    classify_discovery,
    normalize_provision,
    tag_findings,
)
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)

VERBATIM = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    "prescribed under this Act to ensure a comparable standard of protection."
)


def make_finding(
    *,
    jurisdiction: str = "Singapore",
    title: str = "Personal Data Protection Act 2012",
    law_number: str | None = None,
    section: str | None = "26",
    article: str | None = None,
    paragraph: str | None = None,
    indicator: str = "P6-I4",
    signed_off: bool = False,
) -> Finding:
    citation = Citation(
        document_title=title,
        source_url="https://sso.agc.gov.sg/Act/PDPA2012.pdf",
        retrieval_timestamp=datetime(2026, 6, 15, tzinfo=timezone.utc),
        document_sha256="a" * 64,
        law_number=law_number,
        article=article,
        section=section,
        paragraph=paragraph,
        char_offset_start=10,
        char_offset_end=300,
        authority_tier=AuthorityTier.TIER_1,
    )
    signoff = (
        HumanSignoff(
            reviewer_id="analyst-1",
            decision="APPROVE",
            timestamp=datetime(2026, 6, 16, tzinfo=timezone.utc),
        )
        if signed_off
        else None
    )
    return Finding(
        jurisdiction=jurisdiction,
        indicator=indicator,
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=citation,
        verbatim_text=VERBATIM,
        reasoning="Conditional cross-border transfer regime.",
        temporal_status="CURRENT",
        discovery_tags=["cross-border"],
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=signoff,
    )


# --------------------------------------------------------------------------- #
# Empty baseline => everything NEW
# --------------------------------------------------------------------------- #


def test_empty_baseline_tags_everything_new() -> None:
    baseline = KnownProvisionBaseline.empty()
    assert baseline.is_empty
    assert len(baseline) == 0
    assert classify_discovery(make_finding(), baseline) == "NEW"


def test_from_records_empty_iterable_is_empty_baseline() -> None:
    baseline = KnownProvisionBaseline.from_records([])
    assert baseline.is_empty
    assert classify_discovery(make_finding(), baseline) == "NEW"


# --------------------------------------------------------------------------- #
# KNOWN when the provision is catalogued
# --------------------------------------------------------------------------- #


def test_finding_in_baseline_is_known() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            KnownProvision(
                "Singapore",
                "Personal Data Protection Act 2012",
                "Section 26",
                "P6-I4",
            )
        ]
    )
    assert classify_discovery(make_finding(section="26"), baseline) == "KNOWN"


def test_finding_not_in_baseline_is_new() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            KnownProvision(
                "Singapore",
                "Personal Data Protection Act 2012",
                "Section 99",
                "P6-I4",
            )
        ]
    )
    # Same law, different section => NEW (beyond the catalogue).
    assert classify_discovery(make_finding(section="26"), baseline) == "NEW"


def test_different_jurisdiction_is_new() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            KnownProvision(
                "Malaysia",
                "Personal Data Protection Act 2012",
                "Section 26",
                "P6-I4",
            )
        ]
    )
    assert classify_discovery(make_finding(jurisdiction="Singapore"), baseline) == "NEW"


# --------------------------------------------------------------------------- #
# Normalization: Section / S. / number variants + case/whitespace
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "value, expected",
    [
        ("Section 26", "26"),
        ("section 26", "26"),
        ("S.26", "26"),
        ("S. 26", "26"),
        ("s 26", "26"),
        ("Sec 26", "26"),
        ("sect. 26", "26"),
        ("26", "26"),
        ("  26  ", "26"),
        ("Article 26", "26"),
        ("Art. 26", "26"),
        ("Section 26 (2)", "26(2)"),
        ("§26", "26"),
        ("Paragraph 4", "4"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_provision_variants(value, expected) -> None:
    assert normalize_provision(value) == expected


def test_normalize_does_not_eat_schedule_word() -> None:
    # A bare "s" label must not consume the leading letter of "Schedule".
    assert normalize_provision("Schedule 2") == "schedule2"


@pytest.mark.parametrize(
    "baseline_provision, finding_section",
    [
        ("Section 26", "26"),
        ("S.26", "Section 26"),
        ("S. 26", "s26"),
        ("26", "Section 26"),
        ("sec 26", "S.26"),
    ],
)
def test_section_variants_match_across_baseline_and_finding(
    baseline_provision, finding_section
) -> None:
    baseline = KnownProvisionBaseline.from_records(
        [("Singapore", "Personal Data Protection Act 2012", baseline_provision, "P6-I4")]
    )
    assert classify_discovery(make_finding(section=finding_section), baseline) == "KNOWN"


def test_case_and_whitespace_insensitive_match() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            (
                "  SINGAPORE ",
                "  personal data protection act 2012 ",
                "section 26",
                "P6-I4",
            )
        ]
    )
    finding = make_finding(
        jurisdiction="Singapore",
        title="Personal Data Protection Act 2012",
        section="26",
    )
    assert classify_discovery(finding, baseline) == "KNOWN"


# --------------------------------------------------------------------------- #
# Matching on law number, paragraph combination, and mapping records
# --------------------------------------------------------------------------- #


def test_matches_on_law_number() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [("Malaysia", "Act 709", "Section 129", "P6-I4")]
    )
    finding = make_finding(
        jurisdiction="Malaysia",
        title="Personal Data Protection Act 2010",
        law_number="Act 709",
        section="129",
    )
    assert classify_discovery(finding, baseline) == "KNOWN"


def test_matches_section_paragraph_combination() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            (
                "Singapore",
                "Personal Data Protection Act 2012",
                "Section 26(2)",
                "P6-I4",
            )
        ]
    )
    finding = make_finding(section="26", paragraph="2")
    assert classify_discovery(finding, baseline) == "KNOWN"


def test_from_records_accepts_mapping() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            {
                "economy": "Singapore",
                "law_name": "Personal Data Protection Act 2012",
                "article_section": "Section 26",
                "indicator_id": "P6-I4",
            }
        ]
    )
    assert classify_discovery(make_finding(section="26"), baseline) == "KNOWN"


def test_from_records_rejects_too_short_tuple() -> None:
    with pytest.raises(ValueError):
        KnownProvisionBaseline.from_records([("Singapore",)])


# --------------------------------------------------------------------------- #
# tag_findings
# --------------------------------------------------------------------------- #


def test_tag_findings_records_tag_and_preserves_originals() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            (
                "Singapore",
                "Personal Data Protection Act 2012",
                "Section 26",
                "P6-I4",
            )
        ]
    )
    known = make_finding(section="26")
    new = make_finding(section="99")

    tagged = tag_findings([known, new], baseline)

    assert [f.discovery_tag for f in tagged] == ["KNOWN", "NEW"]
    # Existing discovery_tags list is preserved unchanged for backward compat.
    assert tagged[0].discovery_tags == ["cross-border"]
    # Originals are untouched (pure function returns copies).
    assert known.discovery_tag is None
    assert new.discovery_tag is None


def test_tag_findings_empty_baseline_all_new() -> None:
    findings = [make_finding(section="26"), make_finding(section="99")]
    tagged = tag_findings(findings, KnownProvisionBaseline.empty())
    assert all(f.discovery_tag == "NEW" for f in tagged)


def test_same_law_and_provision_for_different_indicator_is_new() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [
            (
                "Singapore",
                "Personal Data Protection Act 2012",
                "Section 26",
                "P6-I1",
            )
        ]
    )
    assert classify_discovery(make_finding(indicator="P6-I4"), baseline) == "NEW"


def test_indicatorless_baseline_record_does_not_claim_known() -> None:
    baseline = KnownProvisionBaseline.from_records(
        [("Singapore", "Personal Data Protection Act 2012", "Section 26")]
    )
    assert classify_discovery(make_finding(), baseline) == "NEW"
