"""Property test for the export sign-off gate.

Feature: rdtii-aegis, Property 30

Property 30: Export requires human sign-off.
*For any* Finding regardless of confidence, it is eligible for export if and only
if a human sign-off has been recorded for it; findings without recorded sign-off
are blocked from export.

**Validates: Requirements 8.11, 8.12, 10.8, 11.4**

The property is exercised against the real Layer-5 export chokepoint —
:func:`~aegis.antihallucination.confidence_gate.is_exportable` and
:func:`~aegis.antihallucination.confidence_gate.export_gate` — together with the
:class:`~aegis.models.Finding` model's own ``is_exportable`` property, which is
the single shared definition of the rule (no external services involved).

Findings are generated across the *whole* confidence range (including the
< 0.6 / [0.6, 0.8] / > 0.8 bands) and with the human sign-off independently
present or absent, so the test confirms the gate is governed solely by the
presence of a recorded sign-off and never by confidence.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.antihallucination.confidence_gate import export_gate, is_exportable
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

# A POSITIVE finding requires a verbatim quote of at least 20 whitespace tokens.
_MIN_VERBATIM_WORDS = 20

# JSON/text-safe content excluding surrogates and control characters.
_SAFE_TEXT = st.text(
    alphabet=st.characters(
        min_codepoint=0x20,
        max_codepoint=0x2FA1F,
        blacklist_categories=("Cs",),
    ),
    max_size=24,
)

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

# Bounded, naive datetimes.
_TIMESTAMPS = st.datetimes(
    min_value=datetime(2000, 1, 1),
    max_value=datetime(2030, 12, 31),
)

_SIGNOFF_DECISIONS = ("APPROVE", "REJECT", "FLAG", "EDIT")


@st.composite
def citations(draw: st.DrawFn) -> Citation:
    """Generate an exact, well-formed citation with ordered offsets."""
    start = draw(st.integers(min_value=0, max_value=100_000))
    end = start + draw(st.integers(min_value=0, max_value=5_000))
    optional_label = st.one_of(st.none(), _SAFE_TEXT.filter(lambda s: s != ""))
    return Citation(
        document_title=draw(_SAFE_TEXT.filter(lambda s: s != "")),
        source_url="https://sso.example.gov/" + draw(_URL_PATH),
        retrieval_timestamp=draw(_TIMESTAMPS),
        document_sha256=draw(_SHA256),
        article=draw(optional_label),
        section=draw(optional_label),
        paragraph=draw(optional_label),
        char_offset_start=start,
        char_offset_end=end,
        authority_tier=draw(st.sampled_from(list(AuthorityTier))),
    )


@st.composite
def findings(draw: st.DrawFn) -> Finding:
    """Generate a valid English Finding spanning all confidence bands.

    The finding type and confidence are drawn together so every confidence band
    is reachable — POSITIVE carries a >= 20-word quote with confidence >= 0.6,
    NO_EVIDENCE carries confidence exactly 0.0, and NO_EVIDENCE_FOUND ranges over
    the whole [0.0, 1.0] interval (covering < 0.6, [0.6, 0.8] and > 0.8). The
    human sign-off is independently present or absent so exportability is decoupled
    from confidence.
    """
    finding_type = draw(st.sampled_from(list(FindingType)))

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
        verbatim = draw(_SAFE_TEXT)
        confidence = 0.0
    else:  # NO_EVIDENCE_FOUND — unconstrained confidence covers every band.
        verbatim = draw(_SAFE_TEXT)
        confidence = draw(
            st.floats(
                min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
            )
        )

    signed_off = draw(st.booleans())
    signoff = (
        HumanSignoff(
            reviewer_id=draw(_SAFE_TEXT.filter(lambda s: s != "")),
            decision=draw(st.sampled_from(_SIGNOFF_DECISIONS)),
            timestamp=draw(_TIMESTAMPS),
        )
        if signed_off
        else None
    )

    return Finding(
        jurisdiction=draw(_SAFE_TEXT.filter(lambda s: s != "")),
        indicator=draw(st.sampled_from(("6.1", "6.4", "7.1", "7.3", "8.2", "12.3"))),
        finding=finding_type,
        confidence=confidence,
        citation=draw(citations()),
        verbatim_text=verbatim,
        language="en",
        reasoning=draw(_SAFE_TEXT.filter(lambda s: s != "")),
        temporal_status=draw(_SAFE_TEXT),
        verification_path=VerificationPath(
            llm_found=draw(st.booleans()),
            keyword_baseline_found=draw(st.booleans()),
            paths_agree=draw(st.booleans()),
        ),
        human_signoff=signoff,
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(finding=findings())
def test_export_requires_human_signoff(finding: Finding) -> None:
    """A finding is exportable iff a human sign-off has been recorded for it,
    independently of its confidence.

    Feature: rdtii-aegis, Property 30
    **Validates: Requirements 8.11, 8.12, 10.8, 11.4**
    """
    has_signoff = finding.human_signoff is not None

    # --- The biconditional: exportable iff a sign-off is recorded (R8.11, R8.12). ---
    assert is_exportable(finding) is has_signoff
    # The framework chokepoint and the model property share one definition.
    assert finding.is_exportable is has_signoff

    # --- The export gate's verdict tracks the same rule (R11.4). ---
    verdict = export_gate(finding)
    if has_signoff:
        # A recorded sign-off PASSes the gate; nothing else may admit it.
        assert verdict.decision == "PASS"
        assert verdict.passed is True
    else:
        # No sign-off is blocked from export regardless of confidence (R8.12, R10.8).
        assert verdict.decision == "REJECT"
        assert verdict.rejected is True
        assert is_exportable(finding) is False
