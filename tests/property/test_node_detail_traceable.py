"""Property test for complete, fully traceable node detail.

Feature: rdtii-aegis, Property 23

Property 23: Node detail is complete and fully traceable.
*For any* accepted Finding stored in the graph, querying its node returns the
text content, source URL, article/section identifiers, confidence score,
authority tier, and temporal metadata, and the complete provenance chain from
the indicator to the exact source clause is resolvable.

**Validates: Requirements 7.1, 7.6, 15.2**

The property is exercised against :class:`~aegis.graph.InMemoryEvidenceGraph`,
the driver-free backend, so it is proven without a live Neo4j connection. A
smart composite generator (:func:`findings`) yields *valid* :class:`Finding`
objects spanning all three finding types (POSITIVE / NO_EVIDENCE /
NO_EVIDENCE_FOUND), English and non-English quotes, optional article/section
identifiers, and optional human sign-off — constraining each draw to the
finding's construction invariants (POSITIVE needs a >=20-word quote and
confidence >= 0.6; NO_EVIDENCE needs confidence 0.0; non-English positives need
a translation).

For every generated finding the test does ``upsert_finding`` then ``get_node``
and asserts that:

- every R7.6 display field (text, source URL, article/section, confidence,
  authority tier, temporal metadata) round-trips from the stored finding, and
- the R15.2 provenance chain (indicator, jurisdiction, document title +
  SHA-256 + URL + retrieval time, and the exact character-offset span) is fully
  resolvable and consistent with the citation.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.graph import InMemoryEvidenceGraph, NodeDetail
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

# A Verbatim_Quote for a positive finding must be at least 20 words (R3.4).
_MIN_VERBATIM_WORDS = 20

# Confidence band floor for a positive finding (R8.8).
_MIN_POSITIVE_CONFIDENCE = 0.6

# Lowercase hexadecimal characters used to build a 64-char SHA-256 digest.
_HEX = "0123456789abcdef"

# Whitespace-free lowercase word tokens; joining them with single spaces keeps
# word counts (via ``str.split``) unambiguous.
_WORD = st.text(
    alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
    min_size=1,
    max_size=10,
)

# Mandatory (6.x/7.x) and bonus (8.x/9.x/12.x) indicators all flow into the graph.
_INDICATOR_IDS = st.sampled_from(
    ["6.1", "6.4", "6.5", "7.1", "7.4", "8.2", "9.3", "12.1"]
)

_JURISDICTIONS = st.sampled_from(
    ["Singapore", "Thailand", "India", "Kenya", "Brazil"]
)

# Languages AEGIS processes (R14.1); non-English positives need a translation.
_LANGUAGES = st.sampled_from(["en", "th", "pt", "hi"])


@st.composite
def sha256_hex(draw: st.DrawFn) -> str:
    """Generate a syntactically valid 64-char lowercase SHA-256 hex digest."""
    chars = draw(st.lists(st.sampled_from(_HEX), min_size=64, max_size=64))
    return "".join(chars)


@st.composite
def source_urls(draw: st.DrawFn) -> str:
    """Generate a valid https URL the :class:`Citation` ``HttpUrl`` accepts."""
    host = draw(
        st.text(
            alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
            min_size=2,
            max_size=12,
        )
    )
    path = draw(
        st.text(
            alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
            min_size=1,
            max_size=16,
        )
    )
    return f"https://{host}.gov/{path}"


@st.composite
def phrases(draw: st.DrawFn, *, min_words: int, max_words: int) -> str:
    """Generate a single-space-joined phrase with ``[min_words, max_words]`` words."""
    n_words = draw(st.integers(min_value=min_words, max_value=max_words))
    words = draw(st.lists(_WORD, min_size=n_words, max_size=n_words))
    return " ".join(words)


@st.composite
def citations(draw: st.DrawFn) -> Citation:
    """Generate a valid :class:`Citation` with ordered offsets and optional ids."""
    start = draw(st.integers(min_value=0, max_value=10_000))
    length = draw(st.integers(min_value=0, max_value=5_000))
    return Citation(
        document_title=draw(phrases(min_words=1, max_words=8)),
        source_url=draw(source_urls()),
        retrieval_timestamp=draw(
            st.datetimes(
                min_value=datetime(2000, 1, 1),
                max_value=datetime(2030, 12, 31),
            ).map(lambda dt: dt.replace(tzinfo=UTC))
        ),
        document_sha256=draw(sha256_hex()),
        article=draw(st.none() | phrases(min_words=1, max_words=3)),
        section=draw(st.none() | phrases(min_words=1, max_words=3)),
        paragraph=draw(st.none() | phrases(min_words=1, max_words=3)),
        char_offset_start=start,
        char_offset_end=start + length,
        authority_tier=draw(st.sampled_from(list(AuthorityTier))),
    )


@st.composite
def verification_paths(draw: st.DrawFn) -> VerificationPath:
    """Generate a dual-path verification outcome with a consistent ``paths_agree``."""
    llm = draw(st.booleans())
    keyword = draw(st.booleans())
    return VerificationPath(
        llm_found=llm,
        keyword_baseline_found=keyword,
        paths_agree=(llm == keyword),
    )


@st.composite
def findings(draw: st.DrawFn) -> Finding:
    """Generate a *valid*, accepted :class:`Finding` for storage in the graph.

    The draw is constrained to each finding type's construction invariants so the
    generator never wastes examples on inputs the model would reject:

    - ``POSITIVE``     -> verbatim quote of >=20 words and confidence in [0.6, 1.0]
      (with an English translation supplied whenever the language is non-English),
    - ``NO_EVIDENCE``  -> confidence pinned to exactly 0.0,
    - ``NO_EVIDENCE_FOUND`` -> any confidence in [0.0, 1.0].
    """
    finding_type = draw(st.sampled_from(list(FindingType)))
    language = draw(_LANGUAGES)

    if finding_type is FindingType.POSITIVE:
        verbatim = draw(phrases(min_words=_MIN_VERBATIM_WORDS, max_words=60))
        confidence = draw(
            st.floats(
                min_value=_MIN_POSITIVE_CONFIDENCE, max_value=1.0, allow_nan=False
            )
        )
    elif finding_type is FindingType.NO_EVIDENCE:
        verbatim = draw(phrases(min_words=0, max_words=10))
        confidence = 0.0
    else:  # NO_EVIDENCE_FOUND
        verbatim = draw(phrases(min_words=0, max_words=10))
        confidence = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))

    # A non-English POSITIVE finding must carry an English translation (R14.3/14.4).
    needs_translation = finding_type is FindingType.POSITIVE and language != "en"
    translation = (
        draw(phrases(min_words=1, max_words=20)) if needs_translation else None
    )

    signoff = draw(
        st.none()
        | st.builds(
            HumanSignoff,
            reviewer_id=st.text(min_size=1, max_size=12),
            decision=st.sampled_from(["APPROVE", "REJECT", "FLAG", "EDIT"]),
            timestamp=st.datetimes(
                min_value=datetime(2000, 1, 1), max_value=datetime(2030, 12, 31)
            ).map(lambda dt: dt.replace(tzinfo=UTC)),
        )
    )

    return Finding(
        jurisdiction=draw(_JURISDICTIONS),
        indicator=draw(_INDICATOR_IDS),
        finding=finding_type,
        confidence=confidence,
        citation=draw(citations()),
        verbatim_text=verbatim,
        verbatim_text_translation=translation,
        language=language,
        reasoning=draw(phrases(min_words=1, max_words=15)),
        temporal_status=draw(
            st.sampled_from(
                ["IN_FORCE", "CURRENT (amended 2020)", "NOT_YET_IN_FORCE", ""]
            )
        ),
        verification_path=draw(verification_paths()),
        human_signoff=signoff,
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(finding=findings())
def test_node_detail_is_complete_and_fully_traceable(finding: Finding) -> None:
    """Querying a stored finding's node returns complete, traceable detail.

    Feature: rdtii-aegis, Property 23
    **Validates: Requirements 7.1, 7.6, 15.2**
    """
    graph = InMemoryEvidenceGraph()

    # R7.1: an accepted Finding is stored as a graph node, addressable by its id.
    node_id = graph.upsert_finding(finding)

    detail = graph.get_node(node_id)
    assert isinstance(detail, NodeDetail)
    assert detail.node_id == node_id

    citation = finding.citation

    # --- R7.6: every mandated display field is present and round-trips ------ #
    # Text content is the stored verbatim text (re-sliced, never regenerated).
    assert detail.text == finding.verbatim_text
    # Source URL is the stored citation URL (normalized by HttpUrl).
    assert detail.source_url == str(citation.source_url)
    # Article and section identifiers (each may legitimately be absent).
    assert detail.article == citation.article
    assert detail.section == citation.section
    # Confidence score and authority tier.
    assert detail.confidence == finding.confidence
    assert detail.authority_tier == citation.authority_tier
    assert isinstance(detail.authority_tier, AuthorityTier)
    # Temporal metadata.
    assert detail.temporal_status == finding.temporal_status
    # Finding type is preserved as the typed node kind.
    assert detail.finding_type == finding.finding

    # --- R15.2: the complete provenance chain is resolvable ----------------- #
    chain = detail.provenance
    # The chain ties the node back to its own id.
    assert chain.finding_id == node_id
    # Indicator -> jurisdiction: the head of the chain.
    assert chain.indicator == finding.indicator
    assert chain.jurisdiction == finding.jurisdiction
    # Source document identity: title, content hash, URL, retrieval time.
    assert chain.document_title == citation.document_title
    assert chain.document_sha256 == citation.document_sha256
    assert chain.source_url == str(citation.source_url)
    assert chain.retrieval_timestamp == citation.retrieval_timestamp
    # Exact location within the source clause: identifiers + character offsets.
    assert chain.article == citation.article
    assert chain.section == citation.section
    assert chain.paragraph == citation.paragraph
    assert chain.char_offset_start == citation.char_offset_start
    assert chain.char_offset_end == citation.char_offset_end
    # The offsets form a well-ordered span, so the cited slice is re-derivable.
    assert chain.char_offset_end >= chain.char_offset_start
