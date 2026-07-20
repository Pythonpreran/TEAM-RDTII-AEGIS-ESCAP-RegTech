"""Property test for an exhaustive, attributed validation tally.

Feature: rdtii-aegis, Property 43

Property 43: Validation tally is exhaustive and attributed.
*For any* set of system Findings compared against a published RDTII profile, the
count of agreements plus the count of disagreements equals the number of compared
indicators, and every disagreement names the indicator and the differing system
Finding.

**Validates: Requirements 16.2, 16.3**

The property is exercised against the real
:class:`~aegis.validation.GroundTruthValidator` (a pure comparison function — no
external services). Profiles are generated with a unique subset of RDTII
indicator ids, and findings are generated as a mix of finding types and indicator
ids that deliberately spans three regimes so the tally is meaningfully stressed:

* indicators that *are* scored by the profile (drive agreements and resolved
  disagreements),
* indicators that are *not* in the profile (drive unresolved disagreements,
  R16.4), and
* blank/whitespace indicator ids (also unresolved).

A handful of findings are tagged with a different jurisdiction to confirm that
off-jurisdiction findings are excluded entirely and never perturb the tally.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    VerificationPath,
)
from aegis.validation import (
    ComparisonVerdict,
    GroundTruthValidator,
    ProfileScore,
    PublishedProfile,
    natural_indicator_key,
)

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

# A POSITIVE finding requires a verbatim quote of at least 20 whitespace tokens.
_MIN_VERBATIM_WORDS = 20

# The profile's (and most findings') jurisdiction.
_JURISDICTION = "Singapore"

# Indicator ids the published profile may score. The "6.10" entry guards natural
# numeric (not lexicographic) ordering of the resolved comparisons.
_PROFILE_INDICATORS = (
    "6.1",
    "6.2",
    "6.4",
    "6.5",
    "6.10",
    "7.1",
    "7.3",
    "8.2",
)

# Identifiable indicator ids the profile never scores -> unresolved when a
# regulation-asserting finding cites them (R16.4 boundary, exercised here only to
# confirm the tally stays exhaustive).
_OFF_PROFILE_INDICATORS = ("9.9", "12.3", "99.1")

# Blank/whitespace indicator ids -> unidentifiable (R16.4).
_BLANK_INDICATORS = ("", "   ", "\t")

_FINDING_INDICATORS = _PROFILE_INDICATORS + _OFF_PROFILE_INDICATORS + _BLANK_INDICATORS

# Non-empty whitespace-free tokens used to build >= 20-word verbatim quotes.
_WORD = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
    min_size=1,
    max_size=8,
)

# URL-path-safe characters so every generated source_url is a valid HttpUrl.
_URL_PATH = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_/",
    max_size=20,
)

# 64 lowercase hex characters — the SHA-256 digest pattern Citation enforces.
_SHA256 = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)

_TIMESTAMPS = st.datetimes(
    min_value=datetime(2000, 1, 1),
    max_value=datetime(2030, 12, 31),
)


@st.composite
def _citations(draw: st.DrawFn) -> Citation:
    """Generate a well-formed citation with ordered offsets."""
    start = draw(st.integers(min_value=0, max_value=100_000))
    end = start + draw(st.integers(min_value=0, max_value=5_000))
    return Citation(
        document_title="Personal Data Protection Act 2012",
        source_url="https://sso.example.gov/" + draw(_URL_PATH),
        retrieval_timestamp=draw(_TIMESTAMPS),
        document_sha256=draw(_SHA256),
        article="26",
        section="1",
        char_offset_start=start,
        char_offset_end=end,
        authority_tier=draw(st.sampled_from(list(AuthorityTier))),
    )


@st.composite
def _findings(draw: st.DrawFn) -> Finding:
    """Generate a valid English-language Finding spanning all finding types.

    POSITIVE carries a >= 20-word verbatim quote with confidence >= 0.6,
    NO_EVIDENCE carries confidence exactly 0.0, and NO_EVIDENCE_FOUND is
    unconstrained. Indicators are drawn from the profile-scored, off-profile, and
    blank pools, and a minority of findings are tagged with a different
    jurisdiction so off-jurisdiction exclusion is exercised.
    """
    finding_type = draw(st.sampled_from(list(FindingType)))
    indicator = draw(st.sampled_from(_FINDING_INDICATORS))
    # Mostly the profile jurisdiction; occasionally another so the comparison's
    # jurisdiction filter is stressed without starving the in-jurisdiction space.
    jurisdiction = draw(
        st.sampled_from((_JURISDICTION, _JURISDICTION, _JURISDICTION, "India"))
    )

    if finding_type == FindingType.POSITIVE:
        words = draw(
            st.lists(
                _WORD, min_size=_MIN_VERBATIM_WORDS, max_size=_MIN_VERBATIM_WORDS + 8
            )
        )
        verbatim = " ".join(words)
        confidence = draw(
            st.floats(
                min_value=0.6, max_value=1.0, allow_nan=False, allow_infinity=False
            )
        )
    elif finding_type == FindingType.NO_EVIDENCE:
        verbatim = ""
        confidence = 0.0
    else:  # NO_EVIDENCE_FOUND — confirmed absence; no construction invariant.
        verbatim = ""
        confidence = draw(
            st.floats(
                min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
            )
        )

    return Finding(
        jurisdiction=jurisdiction,
        indicator=indicator,
        finding=finding_type,
        confidence=confidence,
        citation=draw(_citations()),
        verbatim_text=verbatim,
        language="en",
        reasoning="Generated finding for the validation tally property.",
        temporal_status="CURRENT",
        verification_path=VerificationPath(
            llm_found=draw(st.booleans()),
            keyword_baseline_found=draw(st.booleans()),
            paths_agree=draw(st.booleans()),
        ),
    )


@st.composite
def _profiles(draw: st.DrawFn) -> PublishedProfile:
    """Generate a published profile scoring a unique subset of indicators."""
    indicators = draw(
        st.lists(
            st.sampled_from(_PROFILE_INDICATORS),
            min_size=1,
            max_size=len(_PROFILE_INDICATORS),
            unique=True,
        )
    )
    scores = [
        ProfileScore(indicator=ind, regulated=draw(st.booleans()))
        for ind in indicators
    ]
    return PublishedProfile(jurisdiction=_JURISDICTION, scores=scores)


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(profile=_profiles(), finding_list=st.lists(_findings(), max_size=14))
def test_validation_tally_is_exhaustive_and_attributed(
    profile: PublishedProfile, finding_list: list[Finding]
) -> None:
    """Agreements + disagreements partition the compared indicators, and every
    disagreement names its indicator (or is explicitly unresolved) and carries
    the differing system finding(s).

    Feature: rdtii-aegis, Property 43
    **Validates: Requirements 16.2, 16.3**
    """
    report = GroundTruthValidator().compare(profile, finding_list)

    # --- Exhaustive tally (R16.2). ---------------------------------------- #
    # The reported counts match the underlying lists, and the agreement and
    # disagreement counts sum to the number of compared units.
    assert report.agreement_count == len(report.agreements)
    assert report.disagreement_count == len(report.disagreements)
    assert report.compared_indicator_count == (
        report.agreement_count + report.disagreement_count
    )

    # The resolved comparisons partition exactly the profile's indicators: one
    # resolved comparison per scored indicator, none missed, none duplicated.
    resolved = [
        c for c in (*report.agreements, *report.disagreements) if c.indicator_resolved
    ]
    unresolved = [c for c in report.disagreements if not c.indicator_resolved]
    assert all(c.indicator_resolved for c in report.agreements)
    assert len(resolved) == len(profile.scores)
    assert sorted(
        (c.indicator for c in resolved), key=natural_indicator_key
    ) == sorted((s.indicator for s in profile.scores), key=natural_indicator_key)

    # An indicator can never be both an agreement and a disagreement (partition).
    agree_indicators = {c.indicator for c in report.agreements}
    dis_resolved_indicators = {c.indicator for c in report.disagreements if c.indicator_resolved}
    assert agree_indicators.isdisjoint(dis_resolved_indicators)

    # Compared universe == profile indicators + the unresolved system findings.
    assert report.compared_indicator_count == len(profile.scores) + len(unresolved)

    # --- Agreement consistency. ------------------------------------------- #
    for agr in report.agreements:
        assert agr.verdict is ComparisonVerdict.AGREE
        assert agr.indicator is not None and agr.indicator.strip()
        assert agr.profile_regulated is not None
        # An agreement means the two stances match.
        assert agr.system_regulated == agr.profile_regulated

    # --- Attribution of every disagreement (R16.3). ----------------------- #
    relevant = [
        f
        for f in finding_list
        if f.jurisdiction.casefold() == profile.jurisdiction.casefold()
    ]
    for dis in report.disagreements:
        assert dis.verdict is ComparisonVerdict.DISAGREE
        # A disagreement is always explained.
        assert dis.note

        # Every attached finding is a real input finding for this jurisdiction.
        for f in dis.system_findings:
            assert f in relevant

        if dis.indicator_resolved:
            # Names the indicator and records both stances (R16.3).
            assert dis.indicator is not None and dis.indicator.strip()
            assert dis.profile_regulated is not None
            # Stances genuinely differ for a disagreement.
            assert dis.system_regulated != dis.profile_regulated
            if dis.system_regulated:
                # System over-asserts regulation: the differing finding(s) that
                # drive the disagreement must be named (R16.3).
                assert dis.system_findings
                assert all(
                    f.finding == FindingType.POSITIVE for f in dis.system_findings
                )
                assert all(
                    f.indicator.strip() == dis.indicator for f in dis.system_findings
                )
            # else: pure system omission (profile regulated, system found
            # nothing) — the indicator is still named; there is no differing
            # finding to attach.
        else:
            # Unresolved indicator (R16.4): still reported, with the differing
            # finding carried and an explicit unresolved note.
            assert dis.indicator is None
            assert dis.profile_regulated is None
            assert dis.system_findings
            assert "unresolved" in dis.note.lower()
