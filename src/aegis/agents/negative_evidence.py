"""Negative Evidence Agent — proving the absence of regulation (R6).

The Negative Evidence Agent replaces the analyst's judgement call of "there is
simply no law here." It never *guesses* absence: a determination is only made
when a full corpus scan yields zero relevant clauses (R6.1), the search had
adequate coverage (R6.2), and an **independent external known-legislation
reference** corroborates the absence (R6.4, R6.5). Every evaluation records an
audit trail of how many documents and portals were searched (R6.3, R6.6), and
the confidence assigned to a confirmed absence rises monotonically with the
number of sources searched (R6.7).

Determination flow (``NegativeEvidenceAgent.evaluate``)
------------------------------------------------------
1. **Trigger guard (R6.1).** If the corpus scan found one or more relevant
   clauses, no determination is initiated — evidence exists, so absence is not
   the question. Outcome: ``NOT_INITIATED``.
2. **Coverage guard (R6.2).** With zero relevant clauses the determination is
   initiated, but if ``docs_scanned == 0`` *or* ``portals_crawled == 0`` the
   search was too shallow to assert absence. The determination is **withheld**
   and insufficient coverage is reported. Outcome: ``INSUFFICIENT_COVERAGE``.
3. **External cross-check (R6.4).** With adequate coverage, the agent consults
   an external known-legislation reference for the jurisdiction/indicator.
4. **Determination (R6.5).** Zero corpus matches *and* external confirmation of
   absence ⇒ ``NO_EVIDENCE_FOUND``, the indicator is scored
   positive-for-absence, and a coverage-scaled confidence is assigned (R6.7).
   If the external reference instead knows of legislation, the corpus and the
   world disagree, so absence cannot be asserted. Outcome: ``INCONCLUSIVE``.

Every branch returns a :class:`NegativeEvidenceResult` carrying the
:class:`AuditTrail` of document and portal counts (R6.3, R6.6); the external
cross-check result is attached whenever it was consulted.

External references are injected through the small
:class:`ExternalLegislationReference` structural interface so the agent stays
unit/property-testable without network access; :class:`InMemoryExternalReference`
backs tests, while a real implementation would wrap UNCTAD's Global Cyberlaw
Tracker or DLA Piper's data-protection survey.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from aegis.models import FindingType

__all__ = [
    "CrawlStats",
    "NegativeEvidenceOutcome",
    "ExternalRefResult",
    "ExternalLegislationReference",
    "InMemoryExternalReference",
    "AuditTrail",
    "NegativeEvidenceResult",
    "NegativeEvidenceAgent",
]


# --------------------------------------------------------------------------- #
# Search statistics
# --------------------------------------------------------------------------- #


class CrawlStats(BaseModel):
    """Search-coverage statistics produced by the Discovery Agent (R6.2, R6.3).

    ``docs_scanned`` is the number of documents the corpus scan inspected and
    ``portals_crawled`` the number of government portals visited. Both are
    non-negative; the coverage guard (R6.2) requires both to be strictly
    positive before a negative-evidence determination may be asserted.
    """

    docs_scanned: int = Field(ge=0)
    portals_crawled: int = Field(ge=0)

    @property
    def total_sources(self) -> int:
        """Combined number of sources searched (documents + portals) (R6.7)."""
        return self.docs_scanned + self.portals_crawled


# --------------------------------------------------------------------------- #
# Outcomes
# --------------------------------------------------------------------------- #


class NegativeEvidenceOutcome(str, Enum):
    """The disposition of a negative-evidence evaluation.

    - ``NOT_INITIATED`` — relevant clauses were found, so no determination is
      attempted (R6.1).
    - ``INSUFFICIENT_COVERAGE`` — the determination is withheld because the
      search lacked coverage (R6.2).
    - ``NO_EVIDENCE_FOUND`` — confirmed absence; the indicator is scored
      positive-for-absence (R6.5).
    - ``INCONCLUSIVE`` — adequate coverage and zero corpus matches, but the
      external reference did not confirm absence, so absence is not asserted.
    """

    NOT_INITIATED = "NOT_INITIATED"
    INSUFFICIENT_COVERAGE = "INSUFFICIENT_COVERAGE"
    NO_EVIDENCE_FOUND = "NO_EVIDENCE_FOUND"
    INCONCLUSIVE = "INCONCLUSIVE"


# --------------------------------------------------------------------------- #
# External known-legislation reference (R6.4)
# --------------------------------------------------------------------------- #


class ExternalRefResult(BaseModel):
    """Outcome of cross-checking an external known-legislation reference (R6.4).

    ``confirms_absence`` is ``True`` when the external reference shows *no* known
    legislation for the jurisdiction/indicator (corroborating the empty corpus
    scan) and ``False`` when it knows of legislation (contradicting it).
    """

    reference_name: str
    confirms_absence: bool
    detail: str = ""


@runtime_checkable
class ExternalLegislationReference(Protocol):
    """Structural interface for an external known-legislation reference (R6.4).

    Implementations answer, for a ``(jurisdiction, indicator)`` pair, whether the
    external authority corroborates the absence of regulation. The agent depends
    only on this contract, so a real UNCTAD/DLA-Piper-backed reference and the
    in-memory test double are interchangeable.
    """

    def check(
        self, jurisdiction: str, indicator: str
    ) -> ExternalRefResult:  # pragma: no cover - protocol
        """Return whether the external reference confirms absence for the pair."""
        ...


class InMemoryExternalReference:
    """In-memory :class:`ExternalLegislationReference` for tests/local runs.

    Constructed with the set of ``(jurisdiction, indicator)`` pairs for which
    legislation is *known to exist*. A lookup that matches a known pair reports
    ``confirms_absence=False`` (the external world contradicts the empty corpus);
    any other pair reports ``confirms_absence=True`` (the external world
    corroborates absence). Jurisdiction matching is case-insensitive so
    ``"Singapore"`` and ``"singapore"`` behave identically.
    """

    def __init__(
        self,
        known_legislation: set[tuple[str, str]] | None = None,
        *,
        reference_name: str = "UNCTAD Global Cyberlaw Tracker",
    ) -> None:
        self._known = {
            (jurisdiction.casefold(), indicator)
            for jurisdiction, indicator in (known_legislation or set())
        }
        self._reference_name = reference_name

    def check(self, jurisdiction: str, indicator: str) -> ExternalRefResult:
        known = (jurisdiction.casefold(), indicator) in self._known
        return ExternalRefResult(
            reference_name=self._reference_name,
            confirms_absence=not known,
            detail=(
                "external reference lists known legislation for this indicator"
                if known
                else "external reference shows no known legislation for this indicator"
            ),
        )


# --------------------------------------------------------------------------- #
# Audit trail and result
# --------------------------------------------------------------------------- #


class AuditTrail(BaseModel):
    """Exhaustive-search audit trail for a negative-evidence evaluation (R6.6).

    Records the jurisdiction, indicator, and the number of documents and portals
    searched (R6.3, R6.6). The external cross-check result is attached whenever
    the reference was consulted (i.e. when coverage was adequate). ``note`` is a
    human-readable summary for the Audit UI.
    """

    jurisdiction: str
    indicator: str
    documents_scanned: int = Field(ge=0)
    portals_crawled: int = Field(ge=0)
    external_reference: ExternalRefResult | None = None
    note: str


class NegativeEvidenceResult(BaseModel):
    """The full disposition of a negative-evidence evaluation (R6.1-R6.7).

    Carries the ``outcome``, whether a determination was ``initiated`` (R6.1) and
    whether coverage was adequate (R6.2), the ``positive_for_absence`` score
    (R6.5), the coverage-scaled ``confidence`` (R6.7), the
    ``insufficient_coverage_reported`` flag (R6.2), and the :class:`AuditTrail`
    of counts (R6.3, R6.6). ``finding_type`` is :data:`FindingType.NO_EVIDENCE_FOUND`
    exactly when a confirmed absence is determined, tying the result to the
    canonical finding taxonomy.
    """

    jurisdiction: str
    indicator: str
    outcome: NegativeEvidenceOutcome
    initiated: bool
    coverage_sufficient: bool
    positive_for_absence: bool
    confidence: float = Field(ge=0.0, le=1.0)
    insufficient_coverage_reported: bool
    audit_trail: AuditTrail
    finding_type: FindingType | None = None


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


class NegativeEvidenceAgent:
    """Determines and documents the absence of regulation with an audit trail (R6).

    The agent is a pure decision function over the corpus-scan result
    (``relevant_clause_count``), the search coverage (:class:`CrawlStats`), and
    an injected external known-legislation reference. It holds no mutable state,
    which keeps every clause of Requirement 6 independently testable.

    Confidence model (R6.7)
    -----------------------
    ``_confidence`` maps the number of sources searched to a value in ``[0, 1)``
    via ``sources / (sources + half_saturation)``. This is **monotonically
    non-decreasing** in ``sources`` (its derivative is strictly positive), so a
    determination backed by more documents/portals never receives a lower
    confidence than one backed by fewer. ``half_saturation`` is the source count
    at which confidence reaches 0.5 and is a positive tunable constant.
    """

    def __init__(
        self,
        external_reference: ExternalLegislationReference,
        *,
        half_saturation: float = 10.0,
    ) -> None:
        if half_saturation <= 0:
            raise ValueError("half_saturation must be positive")
        self._external = external_reference
        self._half_saturation = float(half_saturation)

    # ----- public API ------------------------------------------------------ #

    def evaluate(
        self,
        jurisdiction: str,
        indicator: str,
        stats: CrawlStats,
        *,
        relevant_clause_count: int = 0,
    ) -> NegativeEvidenceResult:
        """Evaluate the absence of regulation for ``jurisdiction``/``indicator``.

        ``relevant_clause_count`` is the number of relevant clauses the corpus
        scan found; a determination is initiated only when it is zero (R6.1).
        ``stats`` carries the search coverage used by the coverage guard (R6.2)
        and the confidence scaling (R6.7). See the module docstring for the full
        determination flow.
        """
        # R6.1: only initiate a determination when the corpus scan found nothing.
        if relevant_clause_count > 0:
            return NegativeEvidenceResult(
                jurisdiction=jurisdiction,
                indicator=indicator,
                outcome=NegativeEvidenceOutcome.NOT_INITIATED,
                initiated=False,
                coverage_sufficient=self._coverage_ok(stats),
                positive_for_absence=False,
                confidence=0.0,
                insufficient_coverage_reported=False,
                audit_trail=self._audit_trail(
                    jurisdiction,
                    indicator,
                    stats,
                    external=None,
                    note=(
                        f"{relevant_clause_count} relevant clause(s) found; "
                        "negative-evidence determination not initiated (R6.1)."
                    ),
                ),
                finding_type=None,
            )

        # R6.2: with zero relevant clauses the determination is initiated, but a
        # search with no documents or no portals is too shallow to assert
        # absence — withhold the determination and report insufficient coverage.
        if not self._coverage_ok(stats):
            return NegativeEvidenceResult(
                jurisdiction=jurisdiction,
                indicator=indicator,
                outcome=NegativeEvidenceOutcome.INSUFFICIENT_COVERAGE,
                initiated=True,
                coverage_sufficient=False,
                positive_for_absence=False,
                confidence=0.0,
                insufficient_coverage_reported=True,
                audit_trail=self._audit_trail(
                    jurisdiction,
                    indicator,
                    stats,
                    external=None,
                    note=(
                        "Insufficient search coverage: "
                        f"{stats.docs_scanned} document(s) across "
                        f"{stats.portals_crawled} portal(s); determination "
                        "withheld (R6.2)."
                    ),
                ),
                finding_type=None,
            )

        # R6.4: adequate coverage — cross-check the external known-legislation
        # reference before asserting absence.
        external = self._external_check(jurisdiction, indicator)

        if external.confirms_absence:
            # R6.5: zero corpus matches AND external confirmation of absence ⇒
            # NO_EVIDENCE_FOUND, indicator scored positive-for-absence.
            confidence = self._confidence(stats)
            return NegativeEvidenceResult(
                jurisdiction=jurisdiction,
                indicator=indicator,
                outcome=NegativeEvidenceOutcome.NO_EVIDENCE_FOUND,
                initiated=True,
                coverage_sufficient=True,
                positive_for_absence=True,
                confidence=confidence,
                insufficient_coverage_reported=False,
                audit_trail=self._audit_trail(
                    jurisdiction,
                    indicator,
                    stats,
                    external=external,
                    note=(
                        "Confirmed absence of regulation: "
                        f"{stats.docs_scanned} document(s) across "
                        f"{stats.portals_crawled} portal(s) searched with zero "
                        "relevant clauses; corroborated by "
                        f"{external.reference_name} (R6.5, R6.6)."
                    ),
                ),
                finding_type=FindingType.NO_EVIDENCE_FOUND,
            )

        # Adequate coverage and an empty corpus, but the external reference knows
        # of legislation: corpus and external world disagree, so absence cannot
        # be asserted. This is a flag for human review, not a determination.
        return NegativeEvidenceResult(
            jurisdiction=jurisdiction,
            indicator=indicator,
            outcome=NegativeEvidenceOutcome.INCONCLUSIVE,
            initiated=True,
            coverage_sufficient=True,
            positive_for_absence=False,
            confidence=0.0,
            insufficient_coverage_reported=False,
            audit_trail=self._audit_trail(
                jurisdiction,
                indicator,
                stats,
                external=external,
                note=(
                    "Corpus scan found no clauses but "
                    f"{external.reference_name} indicates known legislation; "
                    "absence not asserted (inconclusive)."
                ),
            ),
            finding_type=None,
        )

    # ----- decision helpers ------------------------------------------------ #

    def _coverage_ok(self, stats: CrawlStats) -> bool:
        """Coverage is adequate iff both documents and portals are positive (R6.2)."""
        return stats.docs_scanned > 0 and stats.portals_crawled > 0

    def _external_check(
        self, jurisdiction: str, indicator: str
    ) -> ExternalRefResult:
        """Cross-check the external known-legislation reference (R6.4)."""
        return self._external.check(jurisdiction, indicator)

    def _confidence(self, stats: CrawlStats) -> float:
        """Confidence in a confirmed absence, monotonic in sources searched (R6.7).

        Returns ``sources / (sources + half_saturation)`` where ``sources`` is
        ``docs_scanned + portals_crawled``. The function is monotonically
        non-decreasing in ``sources`` and bounded in ``[0, 1)``, so searching
        more sources never lowers — and generally raises — the confidence.
        """
        sources = stats.total_sources
        return sources / (sources + self._half_saturation)

    # ----- audit trail ----------------------------------------------------- #

    @staticmethod
    def _audit_trail(
        jurisdiction: str,
        indicator: str,
        stats: CrawlStats,
        *,
        external: ExternalRefResult | None,
        note: str,
    ) -> AuditTrail:
        """Build the audit trail recording the documents and portals searched (R6.6)."""
        return AuditTrail(
            jurisdiction=jurisdiction,
            indicator=indicator,
            documents_scanned=stats.docs_scanned,
            portals_crawled=stats.portals_crawled,
            external_reference=external,
            note=note,
        )
