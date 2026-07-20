"""Layer 4 — Source Authority Gate (R8.6, R8.7).

The fourth anti-hallucination gate decides whether a candidate finding may stand
as an *authoritative* statement of law, using only the authority tier of the
source document it was extracted from (design §"Layer 4 — Source Authority
Gate"). The tier is carried on the finding's :class:`~aegis.models.finding.Citation`
(``citation.authority_tier``), so the gate is a pure function of the candidate:

* **Tier 1 — statute / primary legislation** → ``PASS``. The finding is
  authoritative and proceeds unchanged to Layer 5.
* **Tier 2 — regulation / secondary legislation** → ``PASS`` but ``FLAG``-ged
  "secondary source — verify" (R8.7). It is authoritative enough to proceed, yet
  the audit trail records that a primary-source cross-check is required.
* **Tier 3 — guideline / commentary (non-binding)** → ``REJECT`` as authoritative
  (R8.6). A Tier-3 source can *never* produce an authoritative finding; the
  candidate is downgraded to a non-binding contextual note and reported as
  ``NO_EVIDENCE`` "from an authoritative source" for the indicator (design
  flowchart node ``REJ3``).

This is exactly what Property 28 asserts: a Tier-3 candidate never becomes an
authoritative finding, and a Tier-2 candidate that otherwise passes is flagged
for secondary-source verification.

Every function here is pure and deterministic — the same candidate always yields
the same verdict and downgrade — which keeps the verdict reproducible (R15) and
the property directly assertable on the returned value.
"""

from __future__ import annotations

from dataclasses import dataclass

from aegis.antihallucination.gates import GateResult
from aegis.models.enums import AuthorityTier
from aegis.models.finding import CandidateFinding, FindingType

__all__ = [
    "AuthorityResult",
    "is_authoritative_tier",
    "downgrade_to_non_binding",
    "authority_gate",
]


@dataclass(frozen=True)
class AuthorityResult:
    """The complete Layer 4 outcome for one candidate finding (R8.6, R8.7).

    Bundles the gate ``verdict`` (PASS / FLAG / REJECT) with the decision's
    derived facts so callers never have to re-interpret the tier:

    * ``tier`` — the source authority tier the verdict was based on;
    * ``authoritative`` — ``True`` iff the finding may stand as an authoritative
      statement (Tier 1 or Tier 2); ``False`` for Tier 3;
    * ``requires_secondary_source`` — ``True`` for a Tier-2 finding flagged for a
      primary-source cross-check (R8.7);
    * ``downgraded`` — for a Tier-3 *positive* candidate, the non-binding
      ``NO_EVIDENCE`` rewrite that replaces it (R8.6); ``None`` otherwise.

    Frozen so a recorded authority verdict cannot be mutated after the fact.
    """

    verdict: GateResult
    tier: AuthorityTier
    authoritative: bool
    requires_secondary_source: bool = False
    downgraded: CandidateFinding | None = None

    @property
    def passed(self) -> bool:
        """True iff the candidate may proceed to Layer 5 (``PASS`` or ``FLAG``)."""
        return self.verdict.passed

    @property
    def flagged(self) -> bool:
        """True iff the gate flagged the finding for secondary-source verification."""
        return self.verdict.flagged


def is_authoritative_tier(tier: AuthorityTier) -> bool:
    """Whether ``tier`` can yield an authoritative finding (R8.6).

    Tier 1 (statute) and Tier 2 (regulation) are authoritative sources; Tier 3
    (guideline / commentary) is non-binding and can never produce an
    authoritative finding.
    """
    return tier != AuthorityTier.TIER_3


def downgrade_to_non_binding(cf: CandidateFinding) -> CandidateFinding:
    """Rewrite a Tier-3 candidate as a non-binding ``NO_EVIDENCE`` note (R8.6).

    A Tier-3 source cannot support an authoritative finding, so a positive
    candidate is downgraded: the finding type becomes ``NO_EVIDENCE`` with
    confidence ``0.0`` (the same shape the Classifier emits when an authoritative
    passage carries no evidence, R3.8), while the verbatim quote and citation are
    preserved as a contextual note. A candidate that is already non-positive is
    returned unchanged. The input is never mutated — a copy is returned.
    """
    if cf.finding != FindingType.POSITIVE:
        return cf
    return cf.model_copy(
        update={
            "finding": FindingType.NO_EVIDENCE,
            "confidence": 0.0,
        }
    )


def authority_gate(cf: CandidateFinding) -> AuthorityResult:
    """Apply Layer 4 to a candidate finding, returning an :class:`AuthorityResult`.

    The tier is read from ``cf.citation.authority_tier`` and drives the verdict
    per the design flowchart:

    * Tier 1 → ``PASS`` (authoritative);
    * Tier 2 → ``FLAG`` "secondary source — verify" (R8.7), still authoritative
      and allowed to proceed;
    * Tier 3 → ``REJECT`` as authoritative (R8.6), with the positive candidate
      downgraded to a non-binding ``NO_EVIDENCE`` note via
      :func:`downgrade_to_non_binding`.
    """
    tier = cf.citation.authority_tier

    if tier == AuthorityTier.TIER_1:
        return AuthorityResult(
            verdict=GateResult("PASS", "Tier-1 primary source; finding is authoritative"),
            tier=tier,
            authoritative=True,
        )

    if tier == AuthorityTier.TIER_2:
        return AuthorityResult(
            verdict=GateResult(
                "FLAG",
                "Tier-2 secondary source; flagged for secondary-source verification (R8.7)",
            ),
            tier=tier,
            authoritative=True,
            requires_secondary_source=True,
        )

    # Tier 3 — non-binding guideline/commentary: never authoritative (R8.6).
    return AuthorityResult(
        verdict=GateResult(
            "REJECT",
            (
                "Tier-3 non-binding source cannot produce an authoritative finding; "
                "downgraded to a contextual note and reported as NO_EVIDENCE from an "
                "authoritative source (R8.6)"
            ),
        ),
        tier=tier,
        authoritative=False,
        downgraded=downgrade_to_non_binding(cf),
    )
