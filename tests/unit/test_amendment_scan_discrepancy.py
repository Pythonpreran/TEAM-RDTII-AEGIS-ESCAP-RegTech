"""Unit test for amendment-scan discrepancy flagging (task 12.6).

Validates: Requirements 5.8

Requirement 5.8 (Temporal Agent):

    IF an amendment is found only as a scanned document while the consolidated
    online act remains un-updated, THEN THE Temporal_Agent SHALL flag the
    discrepancy for human review.

This focused suite exercises :meth:`aegis.agents.TemporalAgent.flag_discrepancy`
in isolation. It lives in its own file (separate from ``test_temporal_agent.py``)
so the R5.8 behavior has a dedicated, collision-free home as called for by the
task. The discrepancy logic is pure — it compares the consolidated online act's
recorded amendment date against a *scanned* amendment's amendment date — so no
graph or database is required.

Design references (design.md):
- "Amendment-only-as-scan vs. un-updated consolidated online act → discrepancy
  flag (R5.8)."
- Edge-case table: "Amendment-as-scan vs stale online act | Discrepancy flag for
  human review. | R5.8".
"""

from __future__ import annotations

from datetime import date

import pytest

from aegis.agents import ReviewFlagKind, TemporalAgent
from aegis.graph import InMemoryEvidenceGraph
from aegis.models import DocFormat, DocStatus, StructuredDocument, TemporalMetadata

_SHA = "b" * 64


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


@pytest.fixture
def agent() -> TemporalAgent:
    """A Temporal Agent over an in-memory graph (no DB needed for R5.8)."""
    return TemporalAgent(InMemoryEvidenceGraph())


def _doc(
    *,
    document_id: str,
    doc_format: DocFormat,
    last_amended_date: date | None,
    enactment_date: date | None = date(2012, 1, 1),
    title: str = "Personal Data Protection Act",
) -> StructuredDocument:
    """Build a minimal StructuredDocument carrying the given temporal dates."""
    return StructuredDocument(
        document_id=document_id,
        title=title,
        jurisdiction="Singapore",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        sha256=_SHA,
        doc_format=doc_format,
        normalized_text="An Act to govern the collection of personal data.",
        structure=[],
        temporal=TemporalMetadata(
            enactment_date=enactment_date,
            last_amended_date=last_amended_date,
            status=DocStatus.IN_FORCE,
        ),
    )


def _online_act(last_amended_date: date | None) -> StructuredDocument:
    """The consolidated online (HTML) act."""
    return _doc(
        document_id="online-act",
        doc_format=DocFormat.HTML,
        last_amended_date=last_amended_date,
        title="Personal Data Protection Act (Consolidated)",
    )


def _scanned_amendment(last_amended_date: date | None) -> StructuredDocument:
    """A scanned-PDF amendment document."""
    return _doc(
        document_id="scan-amend",
        doc_format=DocFormat.SCANNED_PDF,
        last_amended_date=last_amended_date,
        enactment_date=None,
        title="PDPA Amendment Act",
    )


# --------------------------------------------------------------------------- #
# R5.8 — discrepancy IS flagged
# --------------------------------------------------------------------------- #


def test_scanned_amendment_newer_than_online_act_raises_discrepancy_flag(
    agent: TemporalAgent,
) -> None:
    """Stale online act + newer scanned amendment ⇒ a discrepancy flag (R5.8)."""
    online = _online_act(date(2018, 1, 1))
    scanned = _scanned_amendment(date(2021, 6, 1))

    flag = agent.flag_discrepancy(online, scanned)

    assert flag is not None
    assert flag.kind is ReviewFlagKind.AMENDMENT_SCAN_DISCREPANCY
    # The flag is raised against the stale consolidated online act, and points
    # back to the scanned amendment as the related document.
    assert flag.document_id == "online-act"
    assert flag.related_document_id == "scan-amend"
    # The reviewer-facing detail names both the stale online date and the newer
    # scanned amendment date.
    assert "2021-06-01" in flag.detail
    assert "2018-01-01" in flag.detail


def test_online_act_missing_amendment_date_is_flagged_against_scan(
    agent: TemporalAgent,
) -> None:
    """An online act with no recorded amendment date is stale vs. any scan (R5.8)."""
    online = _online_act(None)
    scanned = _scanned_amendment(date(2021, 6, 1))

    flag = agent.flag_discrepancy(online, scanned)

    assert flag is not None
    assert flag.kind is ReviewFlagKind.AMENDMENT_SCAN_DISCREPANCY
    assert "no recorded amendment" in flag.detail
    assert "2021-06-01" in flag.detail


# --------------------------------------------------------------------------- #
# R5.8 — no discrepancy (precondition not met / online act not stale)
# --------------------------------------------------------------------------- #


def test_online_act_already_reflecting_amendment_is_not_flagged(
    agent: TemporalAgent,
) -> None:
    """Equal amendment dates ⇒ online act is current, no discrepancy (R5.8)."""
    online = _online_act(date(2021, 6, 1))
    scanned = _scanned_amendment(date(2021, 6, 1))

    assert agent.flag_discrepancy(online, scanned) is None


def test_online_act_newer_than_scanned_amendment_is_not_flagged(
    agent: TemporalAgent,
) -> None:
    """An online act ahead of the scan is not stale ⇒ no discrepancy (R5.8)."""
    online = _online_act(date(2022, 9, 1))
    scanned = _scanned_amendment(date(2021, 6, 1))

    assert agent.flag_discrepancy(online, scanned) is None


@pytest.mark.parametrize("other_format", [DocFormat.HTML, DocFormat.NATIVE_PDF])
def test_amendment_not_a_scan_does_not_trigger_discrepancy(
    agent: TemporalAgent, other_format: DocFormat
) -> None:
    """The 'amendment only as a scan' precondition fails for non-scanned docs (R5.8)."""
    online = _online_act(date(2018, 1, 1))
    other = _doc(
        document_id="other-amend",
        doc_format=other_format,
        last_amended_date=date(2021, 6, 1),
        enactment_date=None,
        title="PDPA Amendment Act",
    )
    assert agent.flag_discrepancy(online, other) is None


@pytest.mark.parametrize("scan_date", [None, date.min])
def test_scanned_amendment_without_usable_date_is_not_flagged(
    agent: TemporalAgent, scan_date: date | None
) -> None:
    """A scan with a missing or zero amendment date gives nothing to compare (R5.8)."""
    online = _online_act(date(2018, 1, 1))
    scanned = _scanned_amendment(scan_date)
    assert agent.flag_discrepancy(online, scanned) is None
