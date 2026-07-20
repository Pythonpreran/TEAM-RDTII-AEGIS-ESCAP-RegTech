"""Integration test for the external known-legislation cross-check (task 13.5).

**Validates: Requirements 6.4**

R6.4 requires that *when a negative-evidence determination is initiated*, the
Negative Evidence Agent cross-checks the determination against an **external
known-legislation reference** for the jurisdiction. In production that reference
wraps an outside service (UNCTAD's Global Cyberlaw Tracker, DLA Piper's
data-protection survey); the agent depends only on the small
:class:`ExternalLegislationReference` structural interface, so this integration
test wires the agent to a **mocked external dependency** that records every
lookup it receives.

These tests exercise the wiring between the agent and the external reference
(rather than a single pure function in isolation), asserting that:

- the external reference is consulted exactly once, with the analysed
  ``(jurisdiction, indicator)`` pair, whenever a determination is initiated;
- a confirmation of absence flows through to a ``NO_EVIDENCE_FOUND`` result with
  the cross-check recorded on the audit trail;
- a contradiction from the external world blocks the determination
  (``INCONCLUSIVE``) while still recording the cross-check;
- the external dependency is **not** contacted when no determination is
  initiated (clauses found) or coverage is inadequate.
"""

from __future__ import annotations

import pytest

from aegis.agents import (
    CrawlStats,
    ExternalRefResult,
    NegativeEvidenceAgent,
    NegativeEvidenceOutcome,
)
from aegis.models import FindingType

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Mocked external dependency
# --------------------------------------------------------------------------- #


class RecordingExternalReference:
    """A mocked external known-legislation reference that records its calls.

    Stands in for an outside service (e.g. UNCTAD Global Cyberlaw Tracker). It is
    backed by a table of ``(jurisdiction, indicator)`` pairs for which
    legislation is *known to exist*; a lookup that hits the table reports
    ``confirms_absence=False`` (the external world contradicts an empty corpus),
    otherwise ``confirms_absence=True``. Every lookup is appended to ``calls`` so
    the test can assert the cross-check actually happened and with which pair.
    Jurisdiction matching is case-insensitive, mirroring a real lookup service.
    """

    def __init__(
        self,
        known_legislation: set[tuple[str, str]] | None = None,
        *,
        reference_name: str = "MockedCyberlawTracker",
    ) -> None:
        self._known = {
            (jurisdiction.casefold(), indicator)
            for jurisdiction, indicator in (known_legislation or set())
        }
        self._reference_name = reference_name
        self.calls: list[tuple[str, str]] = []

    def check(self, jurisdiction: str, indicator: str) -> ExternalRefResult:
        self.calls.append((jurisdiction, indicator))
        known = (jurisdiction.casefold(), indicator) in self._known
        return ExternalRefResult(
            reference_name=self._reference_name,
            confirms_absence=not known,
            detail=(
                "known legislation on record" if known else "no known legislation"
            ),
        )


# --------------------------------------------------------------------------- #
# Cross-check is consulted when a determination is initiated (R6.4)
# --------------------------------------------------------------------------- #


def test_external_reference_is_consulted_with_jurisdiction_and_indicator() -> None:
    """An initiated determination cross-checks the external reference exactly once."""
    external = RecordingExternalReference()  # confirms absence for any pair
    agent = NegativeEvidenceAgent(external)

    agent.evaluate(
        "Singapore",
        "6.4",
        CrawlStats(docs_scanned=18, portals_crawled=3),
        relevant_clause_count=0,
    )

    # The cross-check happened once, against the jurisdiction/indicator analysed.
    assert external.calls == [("Singapore", "6.4")]


def test_confirmed_absence_records_external_crosscheck_on_audit_trail() -> None:
    """Confirmed absence ⇒ NO_EVIDENCE_FOUND with the cross-check recorded (R6.4, R6.5)."""
    external = RecordingExternalReference(reference_name="MockedCyberlawTracker")
    agent = NegativeEvidenceAgent(external)

    result = agent.evaluate(
        "Kenya",
        "6.2",
        CrawlStats(docs_scanned=22, portals_crawled=4),
        relevant_clause_count=0,
    )

    assert external.calls == [("Kenya", "6.2")]
    assert result.outcome is NegativeEvidenceOutcome.NO_EVIDENCE_FOUND
    assert result.finding_type is FindingType.NO_EVIDENCE_FOUND
    assert result.positive_for_absence is True

    crosscheck = result.audit_trail.external_reference
    assert crosscheck is not None
    assert crosscheck.reference_name == "MockedCyberlawTracker"
    assert crosscheck.confirms_absence is True


def test_external_contradiction_blocks_determination_but_records_crosscheck() -> None:
    """Known external legislation ⇒ INCONCLUSIVE, cross-check still recorded (R6.4)."""
    external = RecordingExternalReference({("Brazil", "7.1")})
    agent = NegativeEvidenceAgent(external)

    result = agent.evaluate(
        "Brazil",
        "7.1",
        CrawlStats(docs_scanned=30, portals_crawled=5),
        relevant_clause_count=0,
    )

    assert external.calls == [("Brazil", "7.1")]
    assert result.outcome is NegativeEvidenceOutcome.INCONCLUSIVE
    assert result.positive_for_absence is False
    assert result.finding_type is None

    crosscheck = result.audit_trail.external_reference
    assert crosscheck is not None
    assert crosscheck.confirms_absence is False


def test_external_reference_lookup_is_case_insensitive_on_jurisdiction() -> None:
    """A differently-cased jurisdiction still resolves against the external table."""
    external = RecordingExternalReference({("India", "6.1")})
    agent = NegativeEvidenceAgent(external)

    result = agent.evaluate(
        "india",
        "6.1",
        CrawlStats(docs_scanned=15, portals_crawled=3),
        relevant_clause_count=0,
    )

    assert external.calls == [("india", "6.1")]
    assert result.outcome is NegativeEvidenceOutcome.INCONCLUSIVE


# --------------------------------------------------------------------------- #
# Cross-check is NOT consulted when no determination is initiated
# --------------------------------------------------------------------------- #


def test_external_reference_not_consulted_when_relevant_clauses_found() -> None:
    """No determination is initiated when clauses exist, so no cross-check (R6.1)."""
    external = RecordingExternalReference()
    agent = NegativeEvidenceAgent(external)

    result = agent.evaluate(
        "Thailand",
        "7.2",
        CrawlStats(docs_scanned=12, portals_crawled=2),
        relevant_clause_count=4,
    )

    assert external.calls == []
    assert result.outcome is NegativeEvidenceOutcome.NOT_INITIATED
    assert result.audit_trail.external_reference is None


@pytest.mark.parametrize(("docs", "portals"), [(0, 5), (5, 0), (0, 0)])
def test_external_reference_not_consulted_without_search_coverage(
    docs: int, portals: int
) -> None:
    """Inadequate coverage withholds the determination before any cross-check (R6.2)."""
    external = RecordingExternalReference()
    agent = NegativeEvidenceAgent(external)

    result = agent.evaluate(
        "Singapore",
        "6.3",
        CrawlStats(docs_scanned=docs, portals_crawled=portals),
        relevant_clause_count=0,
    )

    assert external.calls == []
    assert result.outcome is NegativeEvidenceOutcome.INSUFFICIENT_COVERAGE
    assert result.audit_trail.external_reference is None
