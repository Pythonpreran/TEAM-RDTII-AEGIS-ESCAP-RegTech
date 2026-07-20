"""Unit tests for the Temporal Agent (task 12.1).

Covers the three responsibilities of Requirement 5 implemented in task 12.1:

- Record enactment/amendment dates and status (R5.1).
- Select the version with the latest enacted amendment date as current (R5.2).
- Write ``supersedes`` edges (newer -> older) for every earlier version (R5.3).

Supersession is written through an injected :class:`InMemoryEvidenceGraph` so the
tests run without a live Neo4j database.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from aegis.agents import (
    AmendmentInfo,
    ProvisionVersion,
    ReviewFlagKind,
    StatusClassification,
    TemporalAgent,
)
from aegis.graph import EdgeType, InMemoryEvidenceGraph
from aegis.models import (
    AuthorityTier,
    Citation,
    DocFormat,
    DocStatus,
    Finding,
    FindingType,
    StructuredDocument,
    TemporalMetadata,
    VerificationPath,
)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

_SHA = "a" * 64


def make_agent() -> tuple[TemporalAgent, InMemoryEvidenceGraph]:
    graph = InMemoryEvidenceGraph()
    return TemporalAgent(graph), graph


def make_doc(
    temporal: TemporalMetadata,
    *,
    title: str = "Personal Data Protection Act",
    document_id: str = "doc-1",
    doc_format: DocFormat = DocFormat.HTML,
) -> StructuredDocument:
    return StructuredDocument(
        document_id=document_id,
        title=title,
        jurisdiction="Singapore",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        sha256=_SHA,
        doc_format=doc_format,
        normalized_text="An Act to govern the collection of personal data.",
        structure=[],
        temporal=temporal,
    )


def make_positive_finding() -> Finding:
    """A valid POSITIVE finding (>=20-word quote, confidence >= 0.6)."""
    quote = (
        "An organisation shall not transfer any personal data to a country or "
        "territory outside Singapore except in accordance with requirements "
        "prescribed under this Act to ensure a comparable standard of protection."
    )
    citation = Citation(
        document_title="Personal Data Protection Act",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        document_sha256=_SHA,
        article=None,
        section="26",
        char_offset_start=0,
        char_offset_end=len(quote),
        authority_tier=AuthorityTier.TIER_1,
    )
    return Finding(
        jurisdiction="Singapore",
        indicator="6.4",
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=citation,
        verbatim_text=quote,
        reasoning="Establishes an adequacy-based conditional transfer regime.",
        temporal_status="CURRENT",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
    )


# --------------------------------------------------------------------------- #
# R5.1 — record dates and status
# --------------------------------------------------------------------------- #


def test_record_dates_captures_dates_and_status() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=date(2012, 10, 15),
        last_amended_date=date(2020, 11, 2),
        status=DocStatus.IN_FORCE,
    )
    recorded = agent.record_dates(make_doc(temporal))

    assert recorded.enactment_date == date(2012, 10, 15)
    assert recorded.last_amended_date == date(2020, 11, 2)
    assert recorded.status is DocStatus.IN_FORCE


def test_record_dates_preserves_status_and_is_a_copy() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=None,
        last_amended_date=None,
        status=DocStatus.NOT_YET_IN_FORCE,
        missing_temporal_flag=True,
    )
    recorded = agent.record_dates(make_doc(temporal))

    # Status (and flags) carried by the document are preserved as-is (R5.1);
    # classification/transitions are task 12.3, not here.
    assert recorded.status is DocStatus.NOT_YET_IN_FORCE
    assert recorded.missing_temporal_flag is True
    # A copy is returned, not the document's own instance.
    assert recorded is not temporal


# --------------------------------------------------------------------------- #
# R5.2 — current effective version selection
# --------------------------------------------------------------------------- #


def test_latest_amendment_date_is_current_version() -> None:
    agent, graph = make_agent()
    v_old = ProvisionVersion(
        node_id="v2012",
        enactment_date=date(2012, 1, 1),
        last_amended_date=None,
    )
    v_amended = ProvisionVersion(
        node_id="v2020",
        enactment_date=date(2012, 1, 1),
        last_amended_date=date(2020, 6, 1),
    )
    res = agent.resolve_versions([v_old, v_amended])

    assert res.current_version_id == "v2020"
    assert res.current_effective_date == date(2020, 6, 1)
    assert res.superseded_version_ids == ["v2012"]


def test_undated_versions_never_outrank_dated_versions() -> None:
    agent, _ = make_agent()
    dated = ProvisionVersion(node_id="dated", enactment_date=date(2000, 1, 1))
    undated = ProvisionVersion(node_id="undated")
    res = agent.resolve_versions([undated, dated])

    assert res.current_version_id == "dated"
    assert res.superseded_version_ids == ["undated"]


def test_equal_effective_dates_break_ties_deterministically() -> None:
    agent, _ = make_agent()
    same_date = date(2019, 3, 3)
    a = ProvisionVersion(node_id="aaa", last_amended_date=same_date)
    b = ProvisionVersion(node_id="bbb", last_amended_date=same_date)

    # Order of inputs must not change the outcome (deterministic, R15.3).
    assert agent.resolve_versions([a, b]).current_version_id == "bbb"
    agent2, _ = make_agent()
    assert agent2.resolve_versions([b, a]).current_version_id == "bbb"


def test_single_version_resolves_without_supersession() -> None:
    agent, graph = make_agent()
    only = ProvisionVersion(node_id="solo", enactment_date=date(2015, 5, 5))
    res = agent.resolve_versions([only])

    assert res.current_version_id == "solo"
    assert res.superseded_version_ids == []
    assert res.supersedes_edges == []
    assert graph.edge_count() == 0


def test_empty_group_is_rejected() -> None:
    agent, _ = make_agent()
    with pytest.raises(ValueError, match="at least one version"):
        agent.resolve_versions([])


# --------------------------------------------------------------------------- #
# R5.3 — supersedes edges for earlier versions
# --------------------------------------------------------------------------- #


def test_supersedes_edges_written_newer_to_older() -> None:
    agent, graph = make_agent()
    v1 = ProvisionVersion(node_id="v1", last_amended_date=date(2010, 1, 1))
    v2 = ProvisionVersion(node_id="v2", last_amended_date=date(2015, 1, 1))
    v3 = ProvisionVersion(node_id="v3", last_amended_date=date(2020, 1, 1))

    res = agent.resolve_versions([v1, v2, v3])

    assert res.current_version_id == "v3"
    # Every earlier version superseded by the current one (R5.3).
    assert set(res.superseded_version_ids) == {"v1", "v2"}
    edges = graph.edges()
    assert ("v3", "v1", EdgeType.SUPERSEDES) in edges
    assert ("v3", "v2", EdgeType.SUPERSEDES) in edges
    assert graph.edge_count() == 2
    # Reported edges mirror what was written to the graph.
    assert set(res.supersedes_edges) == {("v3", "v1"), ("v3", "v2")}


def test_write_supersedes_false_computes_without_persisting() -> None:
    agent, graph = make_agent()
    v1 = ProvisionVersion(node_id="v1", last_amended_date=date(2010, 1, 1))
    v2 = ProvisionVersion(node_id="v2", last_amended_date=date(2020, 1, 1))

    res = agent.resolve_versions([v1, v2], write_supersedes=False)

    assert res.current_version_id == "v2"
    assert res.superseded_version_ids == ["v1"]
    # Selection is computed but no edge is written to the graph.
    assert res.supersedes_edges == []
    assert graph.edge_count() == 0


def test_provision_version_from_temporal_uses_amendment_as_effective_date() -> None:
    temporal = TemporalMetadata(
        enactment_date=date(2012, 1, 1),
        last_amended_date=date(2021, 9, 9),
        status=DocStatus.IN_FORCE,
    )
    version = ProvisionVersion.from_temporal("node-x", temporal)
    assert version.node_id == "node-x"
    assert version.effective_date == date(2021, 9, 9)


# --------------------------------------------------------------------------- #
# R5.4 — draft/proposed -> NOT_YET_IN_FORCE
# --------------------------------------------------------------------------- #


def test_draft_bill_without_enacted_date_is_not_yet_in_force() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=None,
        last_amended_date=None,
        # The incoming status is irrelevant; classification derives it.
        status=DocStatus.IN_FORCE,
    )
    doc = make_doc(temporal, title="Digital Personal Data Protection Bill, 2022")

    result = agent.classify_status(doc)

    # Draft signals + no dates -> NOT_YET_IN_FORCE with the missing-temporal flag (R5.6).
    assert result.status is DocStatus.NOT_YET_IN_FORCE
    assert result.is_draft is True
    assert result.missing_temporal_flag is True


@pytest.mark.parametrize(
    "title",
    [
        "Data Protection (Proposed) Regulations",
        "Draft Cybersecurity Code",
        "Exposure Draft of the Privacy Act",
        "Consultation Draft: Cross-Border Data Rules",
    ],
)
def test_various_draft_signals_detected(title: str) -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(status=DocStatus.IN_FORCE)
    result = agent.classify_status(make_doc(temporal, title=title))
    assert result.is_draft is True
    assert result.status is DocStatus.NOT_YET_IN_FORCE


def test_non_draft_title_keyword_does_not_false_trigger() -> None:
    agent, _ = make_agent()
    # "billing" must not match the "bill" draft signal.
    temporal = TemporalMetadata(
        enactment_date=date(2018, 5, 1), status=DocStatus.IN_FORCE
    )
    result = agent.classify_status(
        make_doc(temporal, title="Electronic Billing Standards Act")
    )
    assert result.is_draft is False
    # Non-draft status is preserved unchanged.
    assert result.status is DocStatus.IN_FORCE


# --------------------------------------------------------------------------- #
# R5.5 — previously-draft instrument gains an enacted date -> IN_FORCE
# --------------------------------------------------------------------------- #


def test_draft_with_enacted_amendment_date_becomes_in_force() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=None,
        last_amended_date=date(2023, 8, 11),
        status=DocStatus.NOT_YET_IN_FORCE,
    )
    doc = make_doc(temporal, title="Digital Personal Data Protection Bill, 2023")

    result = agent.classify_status(doc)

    assert result.status is DocStatus.IN_FORCE
    assert result.is_draft is True
    assert result.missing_temporal_flag is False
    assert result.review_flag is None


def test_draft_with_enactment_date_becomes_in_force() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=date(2023, 8, 11),
        last_amended_date=None,
        status=DocStatus.NOT_YET_IN_FORCE,
    )
    result = agent.classify_status(
        make_doc(temporal, title="Privacy Protection Bill")
    )
    assert result.status is DocStatus.IN_FORCE


# --------------------------------------------------------------------------- #
# R5.6 — draft + missing/zero dates -> NOT_YET_IN_FORCE + missing-temporal flag
# --------------------------------------------------------------------------- #


def test_draft_with_zero_dates_flags_missing_temporal_for_review() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=date.min,  # zero/sentinel date
        last_amended_date=date.min,
        status=DocStatus.IN_FORCE,
    )
    doc = make_doc(temporal, title="Draft Data Governance Bill", document_id="bill-9")

    result = agent.classify_status(doc)

    assert result.status is DocStatus.NOT_YET_IN_FORCE
    assert result.missing_temporal_flag is True
    assert result.review_flag is not None
    assert result.review_flag.kind is ReviewFlagKind.MISSING_TEMPORAL
    assert result.review_flag.document_id == "bill-9"


def test_apply_status_overlays_status_on_recorded_dates() -> None:
    agent, _ = make_agent()
    temporal = TemporalMetadata(
        enactment_date=None,
        last_amended_date=None,
        status=DocStatus.IN_FORCE,
    )
    doc = make_doc(temporal, title="Cyber Resilience Bill")

    applied = agent.apply_status(doc)

    # Dates preserved (R5.1), status reclassified (R5.4-R5.6).
    assert applied.enactment_date is None
    assert applied.last_amended_date is None
    assert applied.status is DocStatus.NOT_YET_IN_FORCE
    assert applied.missing_temporal_flag is True


def test_status_classification_to_temporal_preserves_dates() -> None:
    base = TemporalMetadata(
        enactment_date=date(2012, 1, 1),
        last_amended_date=date(2020, 1, 1),
        status=DocStatus.IN_FORCE,
    )
    classification = StatusClassification(
        status=DocStatus.NOT_YET_IN_FORCE,
        missing_temporal_flag=True,
        is_draft=True,
    )
    out = classification.to_temporal(base)
    assert out.enactment_date == date(2012, 1, 1)
    assert out.last_amended_date == date(2020, 1, 1)
    assert out.status is DocStatus.NOT_YET_IN_FORCE
    assert out.missing_temporal_flag is True


# --------------------------------------------------------------------------- #
# R5.7 — amendment notes on findings
# --------------------------------------------------------------------------- #


def test_annotate_finding_attaches_amendment_note() -> None:
    agent, _ = make_agent()
    finding = make_positive_finding()
    assert finding.amendment_note is None

    amendment = AmendmentInfo(
        amendment_date=date(2020, 11, 2),
        superseded_text="The earlier transfer regime permitted broad disclosure.",
    )
    annotated = agent.annotate_finding(finding, amendment)

    assert annotated.amendment_note is not None
    assert "2020-11-02" in annotated.amendment_note
    assert "earlier transfer regime" in annotated.amendment_note
    # Original finding is not mutated.
    assert finding.amendment_note is None


def test_annotate_finding_is_idempotent_in_shape() -> None:
    agent, _ = make_agent()
    amendment = AmendmentInfo(
        amendment_date=date(2019, 3, 3),
        superseded_text="Prior text.",
    )
    once = agent.annotate_finding(make_positive_finding(), amendment)
    twice = agent.annotate_finding(once, amendment)
    # Re-annotating rebuilds the note rather than appending.
    assert once.amendment_note == twice.amendment_note


# --------------------------------------------------------------------------- #
# R5.8 — amendment-as-scan vs stale online act discrepancy flag
# --------------------------------------------------------------------------- #


def test_scanned_amendment_newer_than_online_act_is_flagged() -> None:
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            enactment_date=date(2012, 1, 1),
            last_amended_date=date(2018, 1, 1),
            status=DocStatus.IN_FORCE,
        ),
        title="Personal Data Protection Act (Consolidated)",
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1),
            status=DocStatus.IN_FORCE,
        ),
        title="PDPA Amendment Act 2021",
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )

    flag = agent.flag_discrepancy(online, scanned)

    assert flag is not None
    assert flag.kind is ReviewFlagKind.AMENDMENT_SCAN_DISCREPANCY
    assert flag.document_id == "online-act"
    assert flag.related_document_id == "scan-amend"
    assert "2021-06-01" in flag.detail


def test_online_act_already_updated_is_not_flagged() -> None:
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1),
            status=DocStatus.IN_FORCE,
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1),
            status=DocStatus.IN_FORCE,
        ),
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )
    assert agent.flag_discrepancy(online, scanned) is None


def test_non_scanned_amendment_is_not_a_discrepancy() -> None:
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            last_amended_date=date(2018, 1, 1), status=DocStatus.IN_FORCE
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    # A native-PDF "amendment" does not meet the amendment-only-as-scan precondition.
    other = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1), status=DocStatus.IN_FORCE
        ),
        document_id="native-amend",
        doc_format=DocFormat.NATIVE_PDF,
    )
    assert agent.flag_discrepancy(online, other) is None


def test_online_act_with_no_amendment_date_is_flagged_against_scan() -> None:
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            enactment_date=date(2012, 1, 1),
            last_amended_date=None,
            status=DocStatus.IN_FORCE,
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1), status=DocStatus.IN_FORCE
        ),
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )
    flag = agent.flag_discrepancy(online, scanned)
    assert flag is not None
    assert "no recorded amendment" in flag.detail


def test_flag_detail_reports_online_act_recorded_amendment_date() -> None:
    # When the online act *does* carry an amendment date (but an older one), the
    # discrepancy detail must name that recorded date so the reviewer can see how
    # stale the consolidated act is (R5.8).
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            enactment_date=date(2012, 1, 1),
            last_amended_date=date(2018, 1, 1),
            status=DocStatus.IN_FORCE,
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1), status=DocStatus.IN_FORCE
        ),
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )
    flag = agent.flag_discrepancy(online, scanned)
    assert flag is not None
    # Both the stale online date and the newer scanned date appear in the detail.
    assert "2018-01-01" in flag.detail
    assert "2021-06-01" in flag.detail
    assert "no recorded amendment" not in flag.detail


def test_scanned_document_without_amendment_date_is_not_flagged() -> None:
    # A scanned document with no amendment date gives nothing to compare against,
    # so no discrepancy can be asserted (R5.8 precondition not met).
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            last_amended_date=date(2018, 1, 1), status=DocStatus.IN_FORCE
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(last_amended_date=None, status=DocStatus.IN_FORCE),
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )
    assert agent.flag_discrepancy(online, scanned) is None


def test_scanned_document_with_zero_amendment_date_is_not_flagged() -> None:
    # A zero/sentinel amendment date on the scan is treated as missing (R5.8).
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            last_amended_date=date(2018, 1, 1), status=DocStatus.IN_FORCE
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(last_amended_date=date.min, status=DocStatus.IN_FORCE),
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )
    assert agent.flag_discrepancy(online, scanned) is None


def test_online_act_newer_than_scanned_amendment_is_not_flagged() -> None:
    # The consolidated online act is already ahead of the scanned amendment, so
    # it is not stale and no discrepancy is raised (R5.8).
    agent, _ = make_agent()
    online = make_doc(
        TemporalMetadata(
            last_amended_date=date(2022, 9, 1), status=DocStatus.IN_FORCE
        ),
        document_id="online-act",
        doc_format=DocFormat.HTML,
    )
    scanned = make_doc(
        TemporalMetadata(
            last_amended_date=date(2021, 6, 1), status=DocStatus.IN_FORCE
        ),
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
    )
    assert agent.flag_discrepancy(online, scanned) is None
