"""Temporal Agent — versioning, status transitions, and discrepancy flagging (R5).

The Temporal Agent tracks how a provision changes over time so that every
citation reflects the law *currently in force*. Task 12.1 implemented the first
three responsibilities of Requirement 5; task 12.3 adds status classification,
amendment notes, and discrepancy flagging:

- **Record dates and status (R5.1).** :meth:`TemporalAgent.record_dates` records
  the enactment date, the most recent amendment date, and the document status
  carried by a stored :class:`~aegis.models.StructuredDocument` as a canonical
  :class:`~aegis.models.TemporalMetadata` record.
- **Select the current effective version (R5.2).** Given several versions of the
  same provision, :meth:`TemporalAgent.resolve_versions` selects the version with
  the latest *enacted amendment date* (its effective date) as the current
  effective version.
- **Mark earlier versions superseded (R5.3).** Every other version of the
  provision receives a ``supersedes`` edge **from** the current version (newer
  ``-[:SUPERSEDES]->`` older), written through the injected Evidence Graph
  Service.
- **Classify status and transitions (R5.4-R5.6).**
  :meth:`TemporalAgent.classify_status` maps draft/proposed signals to
  ``NOT_YET_IN_FORCE`` (R5.4), promotes a previously-draft instrument that has
  gained an enacted amendment date to ``IN_FORCE`` (R5.5), and — for a draft with
  missing or zero enactment *and* amendment dates — keeps it ``NOT_YET_IN_FORCE``
  while raising a missing-temporal review flag (R5.6).
- **Attach amendment notes to findings (R5.7).**
  :meth:`TemporalAgent.annotate_finding` stamps a finding that cites an amended
  provision with a note identifying the amendment date and the superseded prior
  text.
- **Flag amendment-scan discrepancies (R5.8).**
  :meth:`TemporalAgent.flag_discrepancy` raises a review flag when an amendment
  exists only as a scanned document while the consolidated online act remains
  un-updated.

Scope note
----------
:meth:`record_dates` deliberately preserves the status already present on the
document rather than (re)deriving it; status *classification* is the separate,
explicit responsibility of :meth:`classify_status` (and the convenience
:meth:`apply_status`), so each clause of Requirement 5 stays independently
testable and the two task-12.1 records remain unchanged.

Testability / injected graph
----------------------------
Following the repository pattern used elsewhere (the Discovery Agent's
``DocumentStorage`` and the Evidence Graph Service), the ``supersedes`` writes go
through an injected :class:`~aegis.graph.EvidenceGraph`. Tests pass an
:class:`~aegis.graph.InMemoryEvidenceGraph` and assert on the edges written,
while production wires in the Neo4j-backed implementation. ``resolve_versions``
also returns the computed ``supersedes`` edges, so the selection logic can be
verified independently of any persistence side effect.
"""

from __future__ import annotations

import re
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field

from aegis.graph import EdgeType, EvidenceGraph, NodeId
from aegis.models import (
    DocFormat,
    DocStatus,
    Finding,
    StructuredDocument,
    TemporalMetadata,
)

__all__ = [
    "ProvisionVersion",
    "VersionResolution",
    "ReviewFlagKind",
    "ReviewFlag",
    "StatusClassification",
    "AmendmentInfo",
    "TemporalAgent",
]


# Words in a document title that signal a proposed/draft instrument (R5.4-R5.6).
# Matched case-insensitively on word boundaries so "bill" does not match
# "billing" and "draft" does not match "drafting".
_DRAFT_SIGNAL_PATTERN = re.compile(
    r"\b(draft|proposed|proposal|bill|exposure\s+draft|consultation\s+draft)\b",
    re.IGNORECASE,
)


def _is_missing_or_zero(value: date | None) -> bool:
    """True when a temporal date is absent or a zero/sentinel date (R5.6).

    A date is treated as *missing or zero* when it is ``None`` or equals
    :data:`datetime.date.min` (``0001-01-01``), the sentinel used here for a
    "zero" date that some source systems emit in place of a real date.
    """
    return value is None or value == date.min


# --------------------------------------------------------------------------- #
# Version model
# --------------------------------------------------------------------------- #


class ProvisionVersion(BaseModel):
    """One stored version of a provision, keyed by its graph node id (R5.2).

    A *version* is the state of a provision after a particular enactment or
    amendment. ``node_id`` is the Evidence Graph node (a clause id) representing
    this version; ``enactment_date`` and ``last_amended_date`` are its temporal
    dates (either may be absent).

    The :pyattr:`effective_date` — the date this version took effect — is its
    ``last_amended_date`` when amended, otherwise its ``enactment_date``. Version
    selection (R5.2) ranks versions by this date.
    """

    node_id: NodeId
    enactment_date: date | None = None
    last_amended_date: date | None = None

    @property
    def effective_date(self) -> date | None:
        """The date this version took effect: amendment date, else enactment date."""
        return self.last_amended_date or self.enactment_date

    @classmethod
    def from_temporal(
        cls, node_id: NodeId, temporal: TemporalMetadata
    ) -> "ProvisionVersion":
        """Build a version from a graph node id and its :class:`TemporalMetadata`."""
        return cls(
            node_id=node_id,
            enactment_date=temporal.enactment_date,
            last_amended_date=temporal.last_amended_date,
        )


# --------------------------------------------------------------------------- #
# Resolution result
# --------------------------------------------------------------------------- #


class VersionResolution(BaseModel):
    """The outcome of resolving the current effective version of a provision (R5.2, R5.3).

    ``current_version_id`` is the node selected as the current effective version;
    ``current_effective_date`` is its effective date (``None`` only when no
    version carries any date). ``superseded_version_ids`` lists every other
    version, and ``supersedes_edges`` records the ``(current, earlier)`` pairs for
    which a ``supersedes`` edge was written to the Evidence Graph (R5.3) — empty
    when the provision has a single version or when edge writing was suppressed.
    """

    current_version_id: NodeId
    current_effective_date: date | None = None
    superseded_version_ids: list[NodeId] = Field(default_factory=list)
    supersedes_edges: list[tuple[NodeId, NodeId]] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Status classification (R5.4-R5.6)
# --------------------------------------------------------------------------- #


class ReviewFlagKind(str, Enum):
    """The kind of human-review flag raised by the Temporal Agent.

    - ``MISSING_TEMPORAL`` — a draft instrument with missing/zero enactment and
      amendment dates; the temporal metadata must be confirmed by a human (R5.6).
    - ``AMENDMENT_SCAN_DISCREPANCY`` — an amendment exists only as a scanned
      document while the consolidated online act remains un-updated (R5.8).
    """

    MISSING_TEMPORAL = "MISSING_TEMPORAL"
    AMENDMENT_SCAN_DISCREPANCY = "AMENDMENT_SCAN_DISCREPANCY"


class ReviewFlag(BaseModel):
    """A flag routing a temporal anomaly to a human reviewer (R5.6, R5.8).

    ``kind`` identifies why review is needed; ``document_id`` is the document the
    flag is about (the online/consolidated act for a discrepancy); ``detail`` is a
    human-readable explanation for the Audit UI; and ``related_document_id``
    carries the second document involved in a discrepancy (the scanned amendment),
    if any.
    """

    kind: ReviewFlagKind
    document_id: str
    detail: str
    related_document_id: str | None = None


class StatusClassification(BaseModel):
    """The result of classifying a document's temporal status (R5.4-R5.6).

    ``status`` is the classified :class:`~aegis.models.DocStatus`;
    ``missing_temporal_flag`` mirrors the R5.6 condition; ``is_draft`` records
    whether the document presented draft/proposed signals; and ``review_flag``
    carries a :class:`ReviewFlag` when human review is required (only for the
    R5.6 missing-temporal case), otherwise ``None``.
    """

    status: DocStatus
    missing_temporal_flag: bool = False
    is_draft: bool = False
    review_flag: ReviewFlag | None = None

    def to_temporal(self, base: TemporalMetadata) -> TemporalMetadata:
        """Project this classification onto a copy of ``base`` temporal metadata.

        Returns a new :class:`~aegis.models.TemporalMetadata` equal to ``base``
        but with ``status`` and ``missing_temporal_flag`` updated to the
        classified values, leaving the recorded dates untouched.
        """
        return base.model_copy(
            update={
                "status": self.status,
                "missing_temporal_flag": self.missing_temporal_flag,
            }
        )


# --------------------------------------------------------------------------- #
# Amendment note (R5.7)
# --------------------------------------------------------------------------- #


class AmendmentInfo(BaseModel):
    """The amendment context attached to a finding on an amended provision (R5.7).

    ``amendment_date`` is the date the cited provision was amended and
    ``superseded_text`` is the prior text that the amendment replaced. Both are
    surfaced in the note :meth:`TemporalAgent.annotate_finding` writes onto a
    finding.
    """

    amendment_date: date
    superseded_text: str


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


class TemporalAgent:
    """Records dates, resolves the current version, and writes supersession (R5.1-R5.3).

    Constructed with the Evidence Graph Service it writes ``supersedes`` edges to.
    The agent holds no other mutable state, keeping each clause of Requirement 5
    independently testable.

    Version selection (R5.2)
    ------------------------
    The current effective version is the one with the latest effective date (its
    amendment date, or its enactment date when never amended). Versions that
    carry a date always outrank undated versions, and ties are broken
    deterministically by ``node_id`` so the same set of versions yields the same
    current version across runs (supports the reproducibility guarantee, R15.3).
    """

    def __init__(self, graph: EvidenceGraph) -> None:
        self._graph = graph

    # ----- R5.1: record dates and status ----------------------------------- #

    def record_dates(self, doc: StructuredDocument) -> TemporalMetadata:
        """Record enactment/amendment dates and status for ``doc`` (R5.1).

        Returns a canonical :class:`TemporalMetadata` capturing the enactment
        date, the most recent amendment date, and the document status. The status
        present on the document is preserved as-is; status *classification* and
        transitions (R5.4-R5.6) are handled by task 12.3, not here.
        """
        return doc.temporal.model_copy(deep=True)

    # ----- R5.2, R5.3: version resolution and supersession ------------------ #

    def resolve_versions(
        self,
        provision_group: list[ProvisionVersion],
        *,
        write_supersedes: bool = True,
    ) -> VersionResolution:
        """Select the current effective version and mark earlier ones superseded.

        ``provision_group`` is the set of versions of *the same* provision. The
        version with the latest effective date is selected as current (R5.2);
        every other version is reported as superseded and, when
        ``write_supersedes`` is true, receives a ``supersedes`` edge written from
        the current version through the injected Evidence Graph (R5.3).

        A single-version group resolves to that version with no supersession.
        Raises :class:`ValueError` on an empty group.
        """
        if not provision_group:
            raise ValueError("provision_group must contain at least one version")

        current = max(provision_group, key=self._rank_key)
        superseded = [
            v for v in provision_group if v.node_id != current.node_id
        ]

        edges: list[tuple[NodeId, NodeId]] = []
        if write_supersedes:
            for earlier in superseded:
                # Newer version SUPERSEDES the older one:
                # (current)-[:SUPERSEDES]->(earlier) per EDGE_TOPOLOGY (R5.3).
                self._graph.link(
                    current.node_id, earlier.node_id, EdgeType.SUPERSEDES
                )
                edges.append((current.node_id, earlier.node_id))

        return VersionResolution(
            current_version_id=current.node_id,
            current_effective_date=current.effective_date,
            superseded_version_ids=[v.node_id for v in superseded],
            supersedes_edges=edges,
        )

    # ----- R5.4-R5.6: status classification and transitions ---------------- #

    def classify_status(self, doc: StructuredDocument) -> StatusClassification:
        """Classify a document's temporal status from its signals and dates (R5.4-R5.6).

        The classification follows the three Requirement 5 transitions:

        - **Draft + missing/zero dates (R5.6).** A document presenting
          draft/proposed signals whose enactment *and* amendment dates are both
          missing or zero is ``NOT_YET_IN_FORCE`` with the missing-temporal flag
          set and a :class:`ReviewFlag` raised for human confirmation.
        - **Draft promoted by an enacted amendment date (R5.5).** A draft that
          carries an enacted amendment date (or an enactment date) is **in force**
          — the instrument has since been enacted — so it classifies as
          ``IN_FORCE``.
        - **Draft/proposed (R5.4).** A draft with no enacting date is
          ``NOT_YET_IN_FORCE``.

        A document with no draft signals keeps the status already recorded on it
        (defaulting to ``IN_FORCE`` only is *not* assumed here): its existing
        status is returned unchanged, so a ``SUPERSEDED`` or ``REPEALED``
        instrument is never silently reclassified.

        Draft signals are detected from the document title (e.g. "Bill", "Draft",
        "Proposed"); ``record_dates`` should be used alongside this method to
        persist the dates themselves (R5.1).
        """
        temporal = doc.temporal
        is_draft = self._has_draft_signals(doc)

        if not is_draft:
            # No draft/proposed signals: do not reclassify. Preserve the status
            # the document already carries (e.g. IN_FORCE, SUPERSEDED, REPEALED)
            # and its existing missing-temporal flag.
            return StatusClassification(
                status=temporal.status,
                missing_temporal_flag=temporal.missing_temporal_flag,
                is_draft=False,
                review_flag=None,
            )

        enactment_missing = _is_missing_or_zero(temporal.enactment_date)
        amendment_missing = _is_missing_or_zero(temporal.last_amended_date)

        # R5.6: draft signals + missing/zero enactment AND amendment dates ⇒
        # NOT_YET_IN_FORCE with the missing-temporal flag and a review flag.
        if enactment_missing and amendment_missing:
            return StatusClassification(
                status=DocStatus.NOT_YET_IN_FORCE,
                missing_temporal_flag=True,
                is_draft=True,
                review_flag=ReviewFlag(
                    kind=ReviewFlagKind.MISSING_TEMPORAL,
                    document_id=doc.document_id,
                    detail=(
                        "Document presents draft/proposed signals but has missing "
                        "or zero enactment and amendment dates; status set to "
                        "NOT_YET_IN_FORCE pending human confirmation of the "
                        "temporal metadata (R5.6)."
                    ),
                ),
            )

        # R5.5: a previously-draft instrument that has gained an enacted date
        # (amendment date, or an enactment date) is now in force.
        return StatusClassification(
            status=DocStatus.IN_FORCE,
            missing_temporal_flag=False,
            is_draft=True,
            review_flag=None,
        )

    def apply_status(self, doc: StructuredDocument) -> TemporalMetadata:
        """Classify ``doc`` and return temporal metadata with the status applied.

        Convenience over :meth:`classify_status` + :meth:`record_dates`: records
        the document's dates (R5.1) and overlays the classified status and
        missing-temporal flag (R5.4-R5.6), leaving the recorded dates intact. The
        returned :class:`~aegis.models.TemporalMetadata` is a fresh copy; the
        document is not mutated.
        """
        recorded = self.record_dates(doc)
        classification = self.classify_status(doc)
        return classification.to_temporal(recorded)

    # ----- R5.7: amendment notes on findings ------------------------------- #

    def annotate_finding(
        self, finding: Finding, amendment: AmendmentInfo
    ) -> Finding:
        """Attach an amendment note to a finding on an amended provision (R5.7).

        Returns a copy of ``finding`` whose ``amendment_note`` identifies the
        amendment date and the superseded prior text, so a reviewer can see that
        the cited provision was amended and what it previously said. The original
        finding is not mutated. Re-annotating is idempotent in shape: the note is
        always rebuilt from ``amendment`` rather than appended to.
        """
        note = self._format_amendment_note(amendment)
        return finding.model_copy(update={"amendment_note": note})

    # ----- R5.8: amendment-scan discrepancy flag --------------------------- #

    def flag_discrepancy(
        self,
        online_doc: StructuredDocument,
        scanned_amendment: StructuredDocument,
    ) -> ReviewFlag | None:
        """Flag an amendment-only-as-scan vs. stale online act discrepancy (R5.8).

        Returns a :class:`ReviewFlag` when ``scanned_amendment`` is a scanned
        document carrying an amendment date that the consolidated ``online_doc``
        has not yet incorporated — i.e. the online act's most recent amendment
        date predates the scanned amendment's date (or the online act records no
        amendment date at all). Returns ``None`` when there is no discrepancy
        (the online act already reflects the amendment, or the scanned document
        is not actually a more recent scanned amendment).
        """
        if scanned_amendment.doc_format is not DocFormat.SCANNED_PDF:
            # The "amendment only as a scan" precondition does not hold.
            return None

        scanned_date = scanned_amendment.temporal.last_amended_date
        if _is_missing_or_zero(scanned_date):
            # Without a scanned amendment date there is nothing to compare.
            return None

        online_date = online_doc.temporal.last_amended_date
        online_is_stale = _is_missing_or_zero(online_date) or online_date < scanned_date
        if not online_is_stale:
            return None

        online_desc = (
            online_date.isoformat()
            if not _is_missing_or_zero(online_date)
            else "no recorded amendment"
        )
        return ReviewFlag(
            kind=ReviewFlagKind.AMENDMENT_SCAN_DISCREPANCY,
            document_id=online_doc.document_id,
            related_document_id=scanned_amendment.document_id,
            detail=(
                "Amendment dated "
                f"{scanned_date.isoformat()} exists only as a scanned document "
                f"({scanned_amendment.document_id}) while the consolidated online "
                f"act ({online_doc.document_id}, {online_desc}) remains "
                "un-updated; flagged for human review (R5.8)."
            ),
        )

    # ----- selection helper ------------------------------------------------- #

    @staticmethod
    def _rank_key(version: ProvisionVersion) -> tuple[bool, date, NodeId]:
        """Sort key selecting the latest effective version deterministically (R5.2).

        Orders by (1) whether the version has any effective date — dated versions
        outrank undated ones, (2) the effective date itself, and (3) ``node_id``
        as a stable tie-break so equal-dated versions resolve identically across
        runs. ``max`` over this key yields the current effective version.
        """
        effective = version.effective_date
        return (effective is not None, effective or date.min, version.node_id)

    # ----- draft-signal and note helpers ----------------------------------- #

    @staticmethod
    def _has_draft_signals(doc: StructuredDocument) -> bool:
        """True when the document's title signals a proposed/draft instrument (R5.4).

        Detection is keyword-based on the title — "Bill", "Draft", "Proposed",
        "Proposal", "Exposure draft", "Consultation draft" — matched
        case-insensitively on word boundaries so unrelated words (e.g. "billing")
        do not trigger a false draft classification.
        """
        return bool(_DRAFT_SIGNAL_PATTERN.search(doc.title or ""))

    @staticmethod
    def _format_amendment_note(amendment: AmendmentInfo) -> str:
        """Format the R5.7 amendment note identifying the date and prior text."""
        return (
            f"Provision amended on {amendment.amendment_date.isoformat()}. "
            f"Superseded prior text: {amendment.superseded_text}"
        )
