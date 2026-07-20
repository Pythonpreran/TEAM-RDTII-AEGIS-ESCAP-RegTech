"""Layer 5 — Confidence Thresholding + the Export Gate (R8.8-R8.12).

The fifth and final anti-hallucination gate maps a candidate finding's
confidence onto a fixed set of bands and, independently, enforces the single
export chokepoint (design §"Layer 5 — Confidence Thresholding + Human Gate").

**Confidence bands (pure mapping, Property 29):**

* ``confidence < 0.6`` → ``REJECT`` (below threshold, R8.8);
* ``0.6 <= confidence <= 0.8`` → ``PASS`` as ``ACCEPTED_REQUIRES_APPROVAL`` —
  accepted into the graph but requiring explicit human approval before it is
  eligible for export (R8.9);
* ``confidence > 0.8`` → ``PASS`` as ``ACCEPTED_PENDING_SIGNOFF`` — accepted
  pending human sign-off (R8.10).

The two boundaries are inclusive on the middle band exactly as the requirement
states ("between 0.6 and 0.8 inclusive"), so ``0.6`` and ``0.8`` both require
approval while ``> 0.8`` is the pending-sign-off band.

**The export gate (Property 30):** independently of the band, a finding is
exportable *if and only if* it carries a recorded human sign-off —
``is_exportable(finding) <=> finding.human_signoff is not None`` (R8.11, R8.12).
The :class:`~aegis.models.finding.Finding` model already encodes this rule as its
``is_exportable`` property; :func:`is_exportable` here is the framework-level
chokepoint shared with the Export Engine so the rule has one definition.

Every function is pure and deterministic, keeping the verdict reproducible (R15)
and Properties 29 and 30 directly assertable on the returned values.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from aegis.antihallucination.gates import GateResult
from aegis.models.finding import CandidateFinding, Finding

__all__ = [
    "ConfidenceBand",
    "REJECT_BELOW",
    "APPROVAL_UPPER",
    "ConfidenceResult",
    "classify_confidence",
    "confidence_gate",
    "is_exportable",
    "export_gate",
]

#: Findings with confidence strictly below this floor are rejected (R8.8).
REJECT_BELOW = 0.6

#: Upper bound (inclusive) of the human-approval band; above it a finding is
#: accepted pending sign-off (R8.9, R8.10).
APPROVAL_UPPER = 0.8


class ConfidenceBand(str, Enum):
    """The band a finding's confidence falls into (R8.8-R8.10)."""

    REJECTED = "REJECTED"  # confidence < 0.6 (R8.8)
    ACCEPTED_REQUIRES_APPROVAL = "ACCEPTED_REQUIRES_APPROVAL"  # 0.6 <= c <= 0.8 (R8.9)
    ACCEPTED_PENDING_SIGNOFF = "ACCEPTED_PENDING_SIGNOFF"  # c > 0.8 (R8.10)


@dataclass(frozen=True)
class ConfidenceResult:
    """The complete Layer 5 outcome for one candidate finding (R8.8-R8.10).

    Bundles the gate ``verdict`` (PASS / REJECT) with the resolved ``band`` and
    the ``confidence`` the decision was based on. ``requires_approval`` is the
    audit-facing flag (true iff the confidence lies in ``[0.6, 0.8]``, matching
    the Audit UI's approval indicator, R10.7). Frozen so a recorded verdict
    cannot be mutated after the fact.
    """

    verdict: GateResult
    band: ConfidenceBand
    confidence: float

    @property
    def passed(self) -> bool:
        """True iff the finding clears the confidence threshold (``PASS``)."""
        return self.verdict.passed

    @property
    def requires_approval(self) -> bool:
        """True iff the finding falls in the human-approval band ``[0.6, 0.8]`` (R8.9)."""
        return self.band == ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL

    @property
    def pending_signoff(self) -> bool:
        """True iff the finding was accepted pending sign-off (confidence > 0.8, R8.10)."""
        return self.band == ConfidenceBand.ACCEPTED_PENDING_SIGNOFF


def classify_confidence(confidence: float) -> ConfidenceBand:
    """Map ``confidence`` onto its band (R8.8-R8.10).

    Below ``0.6`` is :attr:`ConfidenceBand.REJECTED`; ``[0.6, 0.8]`` inclusive is
    :attr:`ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL`; strictly above ``0.8`` is
    :attr:`ConfidenceBand.ACCEPTED_PENDING_SIGNOFF`. The bands partition the whole
    ``[0.0, 1.0]`` confidence range with no gaps or overlaps.
    """
    if confidence < REJECT_BELOW:
        return ConfidenceBand.REJECTED
    if confidence <= APPROVAL_UPPER:
        return ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL
    return ConfidenceBand.ACCEPTED_PENDING_SIGNOFF


def confidence_gate(cf: CandidateFinding) -> ConfidenceResult:
    """Apply Layer 5 to a candidate finding, returning a :class:`ConfidenceResult`.

    Reads ``cf.confidence`` and resolves the band:

    * below ``0.6`` → ``REJECT`` (R8.8);
    * ``[0.6, 0.8]`` → ``PASS`` requiring human approval (R8.9);
    * above ``0.8`` → ``PASS`` accepted pending sign-off (R8.10).
    """
    confidence = cf.confidence
    band = classify_confidence(confidence)

    if band == ConfidenceBand.REJECTED:
        verdict = GateResult(
            "REJECT",
            f"confidence {confidence:.3f} is below the {REJECT_BELOW} threshold (R8.8)",
        )
    elif band == ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL:
        verdict = GateResult(
            "PASS",
            (
                f"confidence {confidence:.3f} in [{REJECT_BELOW}, {APPROVAL_UPPER}]; "
                "accepted but requires human approval before export (R8.9)"
            ),
        )
    else:
        verdict = GateResult(
            "PASS",
            (
                f"confidence {confidence:.3f} above {APPROVAL_UPPER}; "
                "accepted pending human sign-off (R8.10)"
            ),
        )

    return ConfidenceResult(verdict=verdict, band=band, confidence=confidence)


def is_exportable(finding: Finding) -> bool:
    """The export gate: a finding is exportable iff it has a recorded sign-off.

    ``is_exportable(finding) <=> finding.human_signoff is not None`` for every
    finding regardless of confidence band (R8.11, R8.12). This is the single
    chokepoint shared by the Anti-Hallucination Framework and the Export Engine;
    it delegates to the :class:`~aegis.models.finding.Finding` model's own
    ``is_exportable`` property so the rule has exactly one definition.
    """
    return finding.is_exportable


def export_gate(finding: Finding) -> GateResult:
    """Apply the export gate to a finding, returning a :class:`GateResult` (R8.11, R8.12).

    ``PASS`` iff a human sign-off has been recorded; otherwise ``REJECT`` —
    blocking the finding from export until a reviewer signs off. The verdict is a
    pure function of ``finding.human_signoff``.
    """
    if is_exportable(finding):
        signoff = finding.human_signoff
        assert signoff is not None  # guaranteed by is_exportable
        return GateResult(
            "PASS",
            (
                f"human sign-off recorded by {signoff.reviewer_id} "
                f"({signoff.decision}); finding is exportable (R8.11, R8.12)"
            ),
        )
    return GateResult(
        "REJECT",
        "no human sign-off recorded; finding is blocked from export (R8.12)",
    )
