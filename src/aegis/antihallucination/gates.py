"""Shared verification-gate result type for the Anti-Hallucination Framework.

Each of the five layers is a pure verification gate that, given a candidate
finding and its context, returns a :class:`GateResult` recording an
accept/reject/flag verdict plus a human-readable reason. The ordered pipeline
(isolation → verbatim → dual-path → authority → confidence) is assembled from
these gates (design §"The 5-Layer Anti-Hallucination Framework").

This module holds only the shared result vocabulary so that every layer — added
incrementally across tasks 7.2, 7.5 and 7.8 — speaks the same language.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["Decision", "GateResult"]

#: A gate's verdict. ``PASS`` lets the candidate proceed to the next gate,
#: ``REJECT`` drops it from the pipeline, and ``FLAG`` lets it proceed but marks
#: it for mandatory human review.
Decision = Literal["PASS", "REJECT", "FLAG"]


@dataclass(frozen=True)
class GateResult:
    """The outcome of applying a single verification gate (design §AHF).

    ``decision`` is the verdict and ``reason`` is a human-readable explanation
    suitable for the audit trail. Instances are immutable so a recorded verdict
    cannot be mutated after the fact.
    """

    decision: Decision
    reason: str

    @property
    def passed(self) -> bool:
        """True iff the candidate may proceed (``PASS`` or ``FLAG``)."""
        return self.decision != "REJECT"

    @property
    def rejected(self) -> bool:
        """True iff the gate rejected the candidate."""
        return self.decision == "REJECT"

    @property
    def flagged(self) -> bool:
        """True iff the gate flagged the candidate for human review."""
        return self.decision == "FLAG"
