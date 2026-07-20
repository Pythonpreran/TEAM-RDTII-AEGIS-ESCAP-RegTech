"""RDTII ground-truth comparison against ESCAP published country profiles (R16).

The Validation Service is the system's self-assessment harness: it places the
AEGIS findings for a jurisdiction next to ESCAP's *published* RDTII country
profile and reports, per indicator, whether the system agrees with the
authoritative ground truth. This is what lets a hackathon judge gauge accuracy
against an external reference rather than the system's own confidence (R16.1).

Comparison model
----------------
The published profile is the **ground-truth set**: the indicators ESCAP scored
for the jurisdiction define the universe of *compared indicators* (R16.1). For
each profile indicator the service derives the system's stance from its findings
and compares the two:

- **System stance.** An indicator is ``REGULATED`` for the system if it has at
  least one ``POSITIVE`` finding; otherwise it is ``ABSENT`` (a confirmed
  ``NO_EVIDENCE_FOUND`` determination, a per-clause ``NO_EVIDENCE`` result, or no
  finding at all all read as "the system found no regulation").
- **Profile stance.** Each :class:`ProfileScore` records whether the published
  profile says the indicator is ``regulated``.
- **Verdict.** Agreement iff the two stances match; otherwise disagreement.

Every disagreement names the indicator and carries the differing system
finding(s) (R16.3). When the system produces a finding that *cannot* be
attributed to any profile indicator — its indicator field is blank or otherwise
unidentifiable — the disagreement is still reported, together with the offending
finding and an explicit *unresolved-indicator* note (R16.4).

Tally invariant (R16.2 / design Property 43)
--------------------------------------------
Every compared unit is classified exactly once, so::

    agreement_count + disagreement_count == compared_indicator_count

where ``compared_indicator_count`` is the number of profile indicators plus the
number of unresolved system findings. The resolved verdicts partition the
profile indicators (no overlap, none missed); unresolved disagreements are the
only extra units.

Profiles are looked up through the small :class:`ProfileRegistry` structural
interface so the service stays unit/property-testable without external data;
:class:`InMemoryProfileRegistry` backs tests and local runs, while a real
implementation would wrap ESCAP's published RDTII country-profile dataset.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import Enum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from aegis.models import Finding, FindingType

__all__ = [
    "ProfileScore",
    "PublishedProfile",
    "SystemStance",
    "ComparisonVerdict",
    "IndicatorComparison",
    "ValidationReport",
    "ProfileRegistry",
    "InMemoryProfileRegistry",
    "ProfileNotFoundError",
    "GroundTruthValidator",
    "natural_indicator_key",
]


# --------------------------------------------------------------------------- #
# Ordering helper
# --------------------------------------------------------------------------- #


def natural_indicator_key(indicator: str | None) -> tuple[object, ...]:
    """Sort key giving natural numeric ordering of indicator ids.

    ``"6.2"`` sorts before ``"6.10"`` (numeric, not lexicographic) and pillars
    order ahead of one another (``"6.5"`` before ``"7.1"``). Non-numeric
    segments fall back to string comparison, and a numeric/string tie-break flag
    keeps the key total so ``sorted`` never raises on mixed segment types. A
    ``None`` indicator (an unresolved disagreement) sorts last.
    """
    if indicator is None:
        return ((2,),)
    parts: list[tuple[int, object]] = []
    for segment in str(indicator).split("."):
        if segment.isdigit():
            parts.append((0, int(segment)))
        else:
            parts.append((1, segment))
    return tuple(parts)


# --------------------------------------------------------------------------- #
# Published profile (ESCAP ground truth)
# --------------------------------------------------------------------------- #


class ProfileScore(BaseModel):
    """A single indicator score from an ESCAP published RDTII profile (R16.1).

    ``regulated`` is the comparison primitive: ``True`` when the published
    profile records that the jurisdiction regulates the indicator, ``False`` when
    it records an absence of regulation. ``score`` optionally carries the raw
    published RDTII value for transparency; it does not affect the verdict.
    """

    indicator: str = Field(min_length=1)
    regulated: bool
    score: float | None = None
    note: str = ""


class PublishedProfile(BaseModel):
    """An ESCAP published RDTII country profile for one jurisdiction (R16.1).

    The set of ``scores`` defines the universe of *compared indicators*. Indicator
    ids must be unique within a profile so the comparison cleanly partitions
    them into agreements and disagreements.
    """

    jurisdiction: str = Field(min_length=1)
    source: str = "ESCAP RDTII Country Profile"
    scores: list[ProfileScore]

    @model_validator(mode="after")
    def _unique_indicators(self) -> PublishedProfile:
        seen = [s.indicator for s in self.scores]
        if len(seen) != len(set(seen)):
            duplicates = sorted({i for i in seen if seen.count(i) > 1})
            raise ValueError(
                f"published profile has duplicate indicator(s): {duplicates}"
            )
        return self

    def score_for(self, indicator: str) -> ProfileScore | None:
        """Return the published score for ``indicator`` or ``None`` if absent."""
        for s in self.scores:
            if s.indicator == indicator:
                return s
        return None


# --------------------------------------------------------------------------- #
# Comparison outcomes
# --------------------------------------------------------------------------- #


class SystemStance(str, Enum):
    """The system's derived stance on an indicator from its findings.

    - ``REGULATED`` — at least one ``POSITIVE`` finding for the indicator.
    - ``ABSENT`` — no ``POSITIVE`` finding (confirmed absence, per-clause
      no-evidence, or no finding at all all read as "no regulation found").
    """

    REGULATED = "REGULATED"
    ABSENT = "ABSENT"

    @property
    def regulated(self) -> bool:
        """``True`` iff the stance asserts regulation exists."""
        return self is SystemStance.REGULATED


class ComparisonVerdict(str, Enum):
    """Whether the system stance agrees with the published profile (R16.2)."""

    AGREE = "AGREE"
    DISAGREE = "DISAGREE"


class IndicatorComparison(BaseModel):
    """The comparison of one indicator (or one unresolved finding) (R16.2-R16.4).

    For a resolved comparison ``indicator`` names the profile indicator and
    ``profile_regulated`` is the ground-truth stance. For an *unresolved*
    disagreement (R16.4) ``indicator`` is ``None``, ``indicator_resolved`` is
    ``False``, ``profile_regulated`` is ``None``, and ``note`` explains that the
    indicator could not be identified. ``system_findings`` always carries the
    system finding(s) that produced — or, for a disagreement, *differ from* — the
    comparison (R16.3); it is empty only when the system produced no finding for
    a profile indicator that the profile says is regulated.
    """

    indicator: str | None
    indicator_resolved: bool
    verdict: ComparisonVerdict
    profile_regulated: bool | None
    system_regulated: bool
    system_findings: list[Finding] = Field(default_factory=list)
    note: str = ""


class ValidationReport(BaseModel):
    """The full result of comparing system findings to a published profile (R16).

    Reports the agreement and disagreement tallies (R16.2) and the underlying
    per-indicator comparisons. ``compared_indicator_count`` is the number of
    compared units — profile indicators plus unresolved system findings — and
    always equals ``agreement_count + disagreement_count`` (design Property 43).
    """

    jurisdiction: str
    profile_source: str
    compared_indicator_count: int = Field(ge=0)
    agreement_count: int = Field(ge=0)
    disagreement_count: int = Field(ge=0)
    agreements: list[IndicatorComparison] = Field(default_factory=list)
    disagreements: list[IndicatorComparison] = Field(default_factory=list)

    @model_validator(mode="after")
    def _tally_consistent(self) -> ValidationReport:
        """The agreement/disagreement counts must match the lists and the total.

        Encodes design Property 43: agreements + disagreements == compared
        indicators (R16.2). Construction fails if the report is ever internally
        inconsistent, so an invalid tally can never be produced.
        """
        if self.agreement_count != len(self.agreements):
            raise ValueError(
                "agreement_count does not match the agreements list "
                f"({self.agreement_count} != {len(self.agreements)})"
            )
        if self.disagreement_count != len(self.disagreements):
            raise ValueError(
                "disagreement_count does not match the disagreements list "
                f"({self.disagreement_count} != {len(self.disagreements)})"
            )
        if self.compared_indicator_count != (
            self.agreement_count + self.disagreement_count
        ):
            raise ValueError(
                "compared_indicator_count must equal agreement_count + "
                f"disagreement_count ({self.compared_indicator_count} != "
                f"{self.agreement_count} + {self.disagreement_count})"
            )
        return self


# --------------------------------------------------------------------------- #
# Profile registry (R16.1 — "where a published profile exists")
# --------------------------------------------------------------------------- #


class ProfileNotFoundError(LookupError):
    """Raised when no published profile exists for a requested jurisdiction (R16.1)."""

    def __init__(self, jurisdiction: str) -> None:
        self.jurisdiction = jurisdiction
        super().__init__(
            f"no published RDTII profile exists for jurisdiction {jurisdiction!r}"
        )


@runtime_checkable
class ProfileRegistry(Protocol):
    """Structural interface for looking up ESCAP published profiles (R16.1)."""

    def profile_for(
        self, jurisdiction: str
    ) -> PublishedProfile | None:  # pragma: no cover - protocol
        """Return the published profile for ``jurisdiction`` or ``None``."""
        ...


class InMemoryProfileRegistry:
    """In-memory :class:`ProfileRegistry` for tests/local runs.

    Constructed with the published profiles known to the system. Jurisdiction
    lookup is case-insensitive so ``"Singapore"`` and ``"singapore"`` resolve to
    the same profile.
    """

    def __init__(self, profiles: Iterable[PublishedProfile] = ()) -> None:
        self._profiles: dict[str, PublishedProfile] = {
            p.jurisdiction.casefold(): p for p in profiles
        }

    def add(self, profile: PublishedProfile) -> None:
        """Register (or replace) the profile for its jurisdiction."""
        self._profiles[profile.jurisdiction.casefold()] = profile

    def profile_for(self, jurisdiction: str) -> PublishedProfile | None:
        return self._profiles.get(jurisdiction.casefold())


# --------------------------------------------------------------------------- #
# Validator
# --------------------------------------------------------------------------- #


class GroundTruthValidator:
    """Compare system findings to an ESCAP published RDTII profile (R16).

    The validator is a pure comparison function over a :class:`PublishedProfile`
    and a collection of :class:`~aegis.models.Finding`. It holds no mutable
    state, which keeps every clause of Requirement 16 independently testable. A
    :class:`ProfileRegistry` may be injected so callers can validate by
    jurisdiction (R16.1); the registry is optional for direct
    :meth:`compare` calls against a profile already in hand.
    """

    def __init__(self, registry: ProfileRegistry | None = None) -> None:
        self._registry = registry

    # ----- public API ------------------------------------------------------ #

    def validate(
        self, jurisdiction: str, findings: Sequence[Finding]
    ) -> ValidationReport:
        """Look up the jurisdiction's published profile and compare (R16.1).

        Resolves the profile through the injected :class:`ProfileRegistry`; if no
        profile exists for the jurisdiction, :class:`ProfileNotFoundError` is
        raised (the precondition "where a published profile exists" of R16.1 is
        not met).
        """
        if self._registry is None:
            raise ValueError(
                "no ProfileRegistry configured; call compare(profile, findings) "
                "with a profile, or construct with a registry"
            )
        profile = self._registry.profile_for(jurisdiction)
        if profile is None:
            raise ProfileNotFoundError(jurisdiction)
        return self.compare(profile, findings)

    def compare(
        self, profile: PublishedProfile, findings: Sequence[Finding]
    ) -> ValidationReport:
        """Compare ``findings`` to a published ``profile`` (R16.1-R16.4).

        Only findings for the profile's jurisdiction participate (matched
        case-insensitively), so callers may pass an unfiltered finding set. The
        profile indicators form the compared universe; each is classified as an
        agreement or a disagreement, and any system finding whose indicator
        cannot be identified is reported as an unresolved disagreement (R16.4).
        """
        relevant = [
            f
            for f in findings
            if f.jurisdiction.casefold() == profile.jurisdiction.casefold()
        ]

        # Group the resolvable findings by their (identifiable) indicator id.
        by_indicator: dict[str, list[Finding]] = {}
        unidentifiable: list[Finding] = []
        for finding in relevant:
            if self._is_identifiable(finding.indicator):
                by_indicator.setdefault(finding.indicator.strip(), []).append(finding)
            else:
                unidentifiable.append(finding)

        agreements: list[IndicatorComparison] = []
        disagreements: list[IndicatorComparison] = []

        # 1) Resolved comparisons: one per profile indicator (the ground truth).
        for score in sorted(
            profile.scores, key=lambda s: natural_indicator_key(s.indicator)
        ):
            indicator_findings = by_indicator.get(score.indicator, [])
            stance = self._system_stance(indicator_findings)
            comparison = self._build_resolved(score, stance, indicator_findings)
            if comparison.verdict is ComparisonVerdict.AGREE:
                agreements.append(comparison)
            else:
                disagreements.append(comparison)

        # 2) Unresolved disagreements: system findings asserting regulation that
        #    cannot be attributed to any profile indicator (R16.4).
        for finding in self._unresolved_disagreeing_findings(
            profile, by_indicator, unidentifiable
        ):
            disagreements.append(self._build_unresolved(finding))

        return ValidationReport(
            jurisdiction=profile.jurisdiction,
            profile_source=profile.source,
            compared_indicator_count=len(agreements) + len(disagreements),
            agreement_count=len(agreements),
            disagreement_count=len(disagreements),
            agreements=agreements,
            disagreements=disagreements,
        )

    # ----- comparison helpers ---------------------------------------------- #

    @staticmethod
    def _is_identifiable(indicator: str | None) -> bool:
        """An indicator is identifiable iff it is a non-blank string (R16.4)."""
        return bool(indicator and indicator.strip())

    @staticmethod
    def _system_stance(indicator_findings: Sequence[Finding]) -> SystemStance:
        """Derive the system's stance on an indicator from its findings.

        Any ``POSITIVE`` finding means the system asserts regulation
        (``REGULATED``); otherwise the system found no regulation (``ABSENT``),
        whether via a confirmed ``NO_EVIDENCE_FOUND`` determination, a per-clause
        ``NO_EVIDENCE`` result, or the absence of any finding.
        """
        if any(f.finding == FindingType.POSITIVE for f in indicator_findings):
            return SystemStance.REGULATED
        return SystemStance.ABSENT

    def _build_resolved(
        self,
        score: ProfileScore,
        stance: SystemStance,
        indicator_findings: list[Finding],
    ) -> IndicatorComparison:
        """Build the comparison for a single profile indicator (R16.2, R16.3)."""
        agree = stance.regulated == score.regulated
        verdict = (
            ComparisonVerdict.AGREE if agree else ComparisonVerdict.DISAGREE
        )

        if agree:
            note = (
                f"System and ESCAP profile agree that indicator {score.indicator} "
                f"is {'regulated' if score.regulated else 'not regulated'}."
            )
            # On agreement, attach the corroborating findings (if any).
            findings_out = list(indicator_findings)
        else:
            # Disagreement: name the indicator and the differing system finding(s)
            # (R16.3). When the system produced no finding for a regulated
            # indicator, the difference is a system omission, so the list is empty
            # and the note records it.
            findings_out = self._differing_findings(score, indicator_findings)
            if findings_out:
                note = (
                    f"Disagreement on indicator {score.indicator}: ESCAP profile "
                    f"says {'regulated' if score.regulated else 'not regulated'} "
                    f"but system findings indicate "
                    f"{'regulated' if stance.regulated else 'not regulated'}."
                )
            else:
                note = (
                    f"Disagreement on indicator {score.indicator}: ESCAP profile "
                    f"says {'regulated' if score.regulated else 'not regulated'} "
                    "but the system produced no finding for this indicator."
                )

        return IndicatorComparison(
            indicator=score.indicator,
            indicator_resolved=True,
            verdict=verdict,
            profile_regulated=score.regulated,
            system_regulated=stance.regulated,
            system_findings=findings_out,
            note=note,
        )

    @staticmethod
    def _differing_findings(
        score: ProfileScore, indicator_findings: list[Finding]
    ) -> list[Finding]:
        """Select the system finding(s) that differ from the profile (R16.3).

        When the profile says *not regulated* but the system asserts regulation,
        the differing findings are the ``POSITIVE`` ones. Otherwise the entire
        finding set for the indicator is the differing evidence (it may be empty
        when the system simply missed a regulated indicator).
        """
        if not score.regulated:
            positives = [
                f for f in indicator_findings if f.finding == FindingType.POSITIVE
            ]
            if positives:
                return positives
        return list(indicator_findings)

    def _unresolved_disagreeing_findings(
        self,
        profile: PublishedProfile,
        by_indicator: dict[str, list[Finding]],
        unidentifiable: list[Finding],
    ) -> list[Finding]:
        """Collect system findings that disagree but cannot be attributed (R16.4).

        Two situations yield an unresolved disagreement, both limited to
        ``POSITIVE`` findings (the system asserting regulation it cannot tie to a
        scored indicator):

        - the finding's indicator field is blank/unidentifiable; or
        - the finding names an indicator that is absent from the published
          profile, so there is no ground-truth score to compare against.
        """
        unresolved: list[Finding] = []

        # Blank/unidentifiable indicators.
        unresolved.extend(
            f for f in unidentifiable if f.finding == FindingType.POSITIVE
        )

        # Identifiable indicators that are not covered by the profile.
        for indicator, indicator_findings in by_indicator.items():
            if profile.score_for(indicator) is not None:
                continue
            unresolved.extend(
                f for f in indicator_findings if f.finding == FindingType.POSITIVE
            )

        return unresolved

    @staticmethod
    def _build_unresolved(finding: Finding) -> IndicatorComparison:
        """Build an unresolved-indicator disagreement for ``finding`` (R16.4)."""
        raw = (finding.indicator or "").strip()
        if raw:
            note = (
                "Disagreement reported but the indicator could not be resolved "
                f"against the published profile: system finding cites indicator "
                f"{raw!r}, which is not present in the ESCAP profile. Indicator "
                "marked unresolved (R16.4)."
            )
        else:
            note = (
                "Disagreement reported but the indicator could not be identified: "
                "the system finding carries no indicator id. Indicator marked "
                "unresolved (R16.4)."
            )
        return IndicatorComparison(
            indicator=None,
            indicator_resolved=False,
            verdict=ComparisonVerdict.DISAGREE,
            profile_regulated=None,
            system_regulated=True,
            system_findings=[finding],
            note=note,
        )
