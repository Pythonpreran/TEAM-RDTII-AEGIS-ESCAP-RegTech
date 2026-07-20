"""Property test for grouped, complete, schema-conformant export.

Feature: rdtii-aegis, Property 36

Property 36: Export is grouped, complete, and schema-conformant.
*For any* set of signed-off Findings, the JSON export is organized per RDTII
indicator and includes all of them; each exported Finding contains its verbatim
quote, exact citation (document title, article, section, character offsets,
source URL) and discovery tags; and the JSON validates against the citation
schema.

**Validates: Requirements 11.1, 11.3, 11.5**

The property is exercised against the real :class:`~aegis.export.ExportEngine`
(no external services — JSON export is pure standard-library work). Findings are
generated as a mix of signed-off and not-yet-signed-off records so the property
simultaneously confirms the sign-off gate never leaks an unsigned finding while
the signed-off subset is grouped, complete, and schema-conformant. Schema
conformance (R11.5) is asserted by round-tripping every exported finding object
back through the canonical :class:`~aegis.models.Finding` model.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.export import ExportEngine, natural_indicator_key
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

# RDTII indicator ids spanning the mandatory pillars (6.x, 7.x) and bonus pillars
# (8.x, 9.x, 12.x). Sampling from a fixed pool makes multiple findings share an
# indicator often, so the per-indicator grouping is meaningfully exercised. The
# "6.10" entry guards numeric (not lexicographic) ordering of the JSON keys.
_INDICATORS = (
    "6.1",
    "6.2",
    "6.4",
    "6.5",
    "6.10",
    "7.1",
    "7.3",
    "8.2",
    "9.1",
    "12.3",
)

# Broad, JSON-safe text: spans many scripts (multilingual citations are real)
# while excluding surrogates and control characters so the JSON serialization
# (ensure_ascii=False) round-trips cleanly.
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

# Bounded, naive datetimes (serialize identically on both sides of the round-trip).
_TIMESTAMPS = st.datetimes(
    min_value=datetime(2000, 1, 1),
    max_value=datetime(2030, 12, 31),
)


@st.composite
def citations(draw: st.DrawFn) -> Citation:
    """Generate an exact, well-formed citation (R11.3).

    Offsets are ordered (``end >= start``), the SHA-256 matches the required
    pattern, the source URL is a valid HTTPS URL, and article/section/paragraph
    are independently present-or-absent to cover both shapes.
    """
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
    """Generate a valid English-language Finding, signed-off or not.

    Covers all three finding types under their construction-time invariants:
    POSITIVE carries a >= 20-word verbatim quote with confidence >= 0.6,
    NO_EVIDENCE carries confidence exactly 0.0, and NO_EVIDENCE_FOUND is
    unconstrained. Roughly half are given a recorded human sign-off so the
    export sign-off gate is exercised alongside the grouping/completeness claim.
    """
    finding_type = draw(st.sampled_from(list(FindingType)))

    if finding_type == FindingType.POSITIVE:
        words = draw(
            st.lists(_WORD, min_size=_MIN_VERBATIM_WORDS, max_size=_MIN_VERBATIM_WORDS + 8)
        )
        verbatim = " ".join(words)
        confidence = draw(
            st.floats(min_value=0.6, max_value=1.0, allow_nan=False, allow_infinity=False)
        )
    elif finding_type == FindingType.NO_EVIDENCE:
        verbatim = draw(_SAFE_TEXT)
        confidence = 0.0
    else:  # NO_EVIDENCE_FOUND — no special construction invariant.
        verbatim = draw(_SAFE_TEXT)
        confidence = draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        )

    signed_off = draw(st.booleans())
    signoff = (
        HumanSignoff(
            reviewer_id=draw(_SAFE_TEXT.filter(lambda s: s != "")),
            decision=draw(st.sampled_from(("APPROVE", "REJECT", "FLAG", "EDIT"))),
            timestamp=draw(_TIMESTAMPS),
        )
        if signed_off
        else None
    )

    return Finding(
        jurisdiction=draw(_SAFE_TEXT.filter(lambda s: s != "")),
        indicator=draw(st.sampled_from(_INDICATORS)),
        finding=finding_type,
        confidence=confidence,
        citation=draw(citations()),
        verbatim_text=verbatim,
        language="en",
        reasoning=draw(_SAFE_TEXT.filter(lambda s: s != "")),
        cross_references=draw(st.lists(_SAFE_TEXT, max_size=3)),
        discovery_tags=draw(st.lists(_SAFE_TEXT, max_size=4)),
        discovery_tag=draw(st.sampled_from((None, "NEW", "KNOWN"))),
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
@given(finding_list=st.lists(findings(), max_size=12))
def test_export_is_grouped_complete_and_schema_conformant(
    finding_list: list[Finding],
) -> None:
    """The JSON export groups signed-off findings per indicator, completely,
    and every exported finding conforms to the citation schema.

    Feature: rdtii-aegis, Property 36
    **Validates: Requirements 11.1, 11.3, 11.5**
    """
    engine = ExportEngine()
    export = engine.export_json(finding_list)

    # The signed-off subset is the only thing the export may contain (R11.4 gate),
    # in input order, which is also the order the engine preserves within a group.
    # Each exported finding is the canonical Finding dump *plus* the brief's
    # recommended extra fields (§0.5); those are stripped here so the comparison
    # targets the canonical, schema-conformant content (R11.1/R11.5 intent).
    _EXTRA_FIELDS = {
        "source_pdf_path",
        "ocr_quality_cer",
        "processing_time",
        "model_version",
        "provisions",
        "raw_context",
    }

    def _canonical(payload: dict) -> dict:
        return {k: v for k, v in payload.items() if k not in _EXTRA_FIELDS}

    signed = [f for f in finding_list if f.is_exportable]
    expected: dict[str, list[dict]] = {}
    for finding in signed:
        expected.setdefault(finding.indicator, []).append(finding.model_dump(mode="json"))

    # --- Completeness: every signed-off finding is exported, none added (R11.1). ---
    assert export["finding_count"] == len(signed)
    assert export["framework"] == "RDTII"

    # --- Grouped per indicator, keyed correctly, in natural numeric order (R11.1). ---
    assert set(export["indicators"]) == set(expected)
    assert export["indicator_count"] == len(expected)
    keys = list(export["indicators"])
    assert keys == sorted(keys, key=natural_indicator_key)

    # The whole envelope is serializable JSON conforming to the schema (R11.5).
    json.loads(engine.export_json_str(finding_list))

    for indicator, group in export["indicators"].items():
        payloads = group["findings"]

        # Grouping metadata is internally consistent and complete for this group.
        assert group["indicator"] == indicator
        assert group["finding_count"] == len(payloads)
        # Complete + grouped + order-preserving: exactly the signed findings for
        # this indicator, in input order. The canonical content (extras stripped)
        # must equal the canonical Finding dump.
        assert [_canonical(p) for p in payloads] == expected[indicator]

        for payload in payloads:
            # Filed under the correct indicator (grouping).
            assert payload["indicator"] == indicator

            # R11.3: verbatim quote present.
            assert "verbatim_text" in payload

            # R11.3: the exact citation — document title, article, section,
            # character offsets, and source URL — is present and well-formed.
            citation = payload["citation"]
            for field in (
                "document_title",
                "article",
                "section",
                "char_offset_start",
                "char_offset_end",
                "source_url",
            ):
                assert field in citation
            assert citation["document_title"]
            assert citation["source_url"]
            assert isinstance(citation["char_offset_start"], int)
            assert isinstance(citation["char_offset_end"], int)
            assert citation["char_offset_end"] >= citation["char_offset_start"]

            # R11.3: discovery tags present; the NEW/KNOWN discovery tag is too.
            assert "discovery_tags" in payload
            assert "discovery_tag" in payload
            assert payload["discovery_tag"] in (None, "NEW", "KNOWN")

            # MASTER_PLAN §0.5: the recommended extra fields are always present
            # (null/empty rather than omitted), so the schema is stable.
            for field in (
                "source_pdf_path",
                "ocr_quality_cer",
                "processing_time",
                "model_version",
                "provisions",
                "raw_context",
            ):
                assert field in payload

            # R11.5: schema-conformant — each exported finding round-trips back
            # into the canonical Finding model, and only signed-off findings ship.
            restored = Finding.model_validate(payload)
            assert restored.indicator == indicator
            assert restored.is_exportable
