"""Property test for amendment notes on findings.

Feature: rdtii-aegis, Property 17

Property 17: Findings on amended provisions carry amendment notes.
*For any* Finding that cites a provision which has been amended, the Finding
carries an amendment note identifying the amendment date and the superseded prior
text.

**Validates: Requirements 5.7**

The property is exercised against :meth:`~aegis.agents.TemporalAgent.annotate_finding`,
the pure R5.7 responsibility of the Temporal Agent. The agent is wired to an
:class:`~aegis.graph.InMemoryEvidenceGraph` only to satisfy its constructor —
``annotate_finding`` performs no graph writes, so no live Neo4j connection is
needed.

Generators
----------
``findings`` builds *valid* :class:`~aegis.models.Finding` objects across the
finding types, respecting the construction-time invariants (POSITIVE ⇒ ≥20-word
quote and confidence ≥ 0.6; NO_EVIDENCE ⇒ confidence 0.0), and always with
``amendment_note`` unset so the post-condition is unambiguous. ``amendments``
builds :class:`~aegis.agents.AmendmentInfo` from an arbitrary amendment date and
a non-empty superseded-text string. Together they span the full input space of
"a finding on an amended provision".
"""

from __future__ import annotations

import string

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.agents import AmendmentInfo, TemporalAgent
from aegis.graph import InMemoryEvidenceGraph
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    VerificationPath,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Word alphabet for building verbatim quotes / free text without control chars.
_WORD = st.text(alphabet=string.ascii_letters, min_size=1, max_size=10)

# A handful of valid source URLs (HttpUrl) so the Citation validates.
_SOURCE_URLS = [
    "https://sso.agc.gov.sg/Act/PDPA2012",
    "https://www.meity.gov.in/dpdp-act",
    "https://kenyalaw.org/akn/ke/act/2019/03",
    "https://www.planalto.gov.br/lgpd",
]


def _sentence(min_words: int) -> st.SearchStrategy[str]:
    """A space-joined string of at least ``min_words`` words."""
    return st.lists(_WORD, min_size=min_words, max_size=min_words + 12).map(
        " ".join
    )


@st.composite
def citations(draw: st.DrawFn) -> Citation:
    """A valid, traceable :class:`Citation` with ordered char offsets."""
    start = draw(st.integers(min_value=0, max_value=5000))
    end = start + draw(st.integers(min_value=0, max_value=5000))
    return Citation(
        document_title=draw(_sentence(2)),
        source_url=draw(st.sampled_from(_SOURCE_URLS)),
        retrieval_timestamp=draw(st.datetimes()),
        document_sha256=draw(
            st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)
        ),
        article=draw(st.none() | st.text(alphabet=string.digits, min_size=1, max_size=3)),
        section=draw(st.none() | st.text(alphabet=string.digits, min_size=1, max_size=3)),
        char_offset_start=start,
        char_offset_end=end,
        authority_tier=draw(st.sampled_from(list(AuthorityTier))),
    )


@st.composite
def findings(draw: st.DrawFn) -> Finding:
    """A valid English :class:`Finding` with no pre-existing amendment note.

    Spans the finding types while honouring the model's construction invariants:
    a POSITIVE finding carries a ≥20-word quote and confidence ≥ 0.6; a
    NO_EVIDENCE result carries confidence 0.0; NO_EVIDENCE_FOUND is unconstrained.
    ``amendment_note`` is deliberately left unset so the test asserts the note is
    populated purely by :meth:`TemporalAgent.annotate_finding`.
    """
    finding_type = draw(st.sampled_from(list(FindingType)))

    if finding_type is FindingType.POSITIVE:
        verbatim = draw(_sentence(20))
        confidence = draw(
            st.floats(min_value=0.6, max_value=1.0, allow_nan=False)
        )
    elif finding_type is FindingType.NO_EVIDENCE:
        verbatim = draw(_sentence(1))
        confidence = 0.0
    else:  # NO_EVIDENCE_FOUND
        verbatim = draw(_sentence(1))
        confidence = draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
        )

    llm_found = draw(st.booleans())
    keyword_found = draw(st.booleans())

    return Finding(
        jurisdiction=draw(
            st.sampled_from(["Singapore", "Thailand", "India", "Kenya", "Brazil"])
        ),
        indicator=draw(st.sampled_from(["6.1", "6.4", "7.2", "7.4", "8.1"])),
        finding=finding_type,
        confidence=confidence,
        citation=draw(citations()),
        verbatim_text=verbatim,
        reasoning=draw(_sentence(3)),
        temporal_status=draw(st.sampled_from(["CURRENT", "CURRENT (amended)", ""])),
        verification_path=VerificationPath(
            llm_found=llm_found,
            keyword_baseline_found=keyword_found,
            paths_agree=(llm_found == keyword_found),
        ),
    )


@st.composite
def amendments(draw: st.DrawFn) -> AmendmentInfo:
    """An :class:`AmendmentInfo` with an arbitrary date and non-empty prior text."""
    return AmendmentInfo(
        amendment_date=draw(st.dates()),
        superseded_text=draw(
            st.text(
                alphabet=string.ascii_letters + string.digits + " .,;:-()",
                min_size=1,
                max_size=160,
            )
        ),
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(finding=findings(), amendment=amendments())
def test_annotated_finding_carries_amendment_date_and_prior_text(
    finding: Finding, amendment: AmendmentInfo
) -> None:
    """Annotating a finding stamps a note naming the amendment date and prior text.

    R5.7 — for any finding citing an amended provision, the annotated finding
    carries a non-empty ``amendment_note`` that identifies both the amendment
    date (ISO-8601) and the superseded prior text, while every other field — and
    the original finding — is left unchanged.

    Feature: rdtii-aegis, Property 17
    **Validates: Requirements 5.7**
    """
    graph = InMemoryEvidenceGraph()
    agent = TemporalAgent(graph)

    # Precondition: the un-annotated finding carries no amendment note.
    assert finding.amendment_note is None

    annotated = agent.annotate_finding(finding, amendment)

    # ----- R5.7: a note is attached identifying the amendment ---------------- #
    assert annotated.amendment_note is not None
    assert annotated.amendment_note.strip() != ""
    # The note identifies the amendment date in ISO-8601 form.
    assert amendment.amendment_date.isoformat() in annotated.amendment_note
    # The note carries the superseded prior text verbatim.
    assert amendment.superseded_text in annotated.amendment_note

    # ----- annotation is a non-mutating overlay of a single field ------------ #
    # The original finding is untouched (R5.7 returns a copy).
    assert finding.amendment_note is None
    # Only the amendment note changes; all other content is preserved.
    assert annotated.model_dump(exclude={"amendment_note"}) == finding.model_dump(
        exclude={"amendment_note"}
    )

    # No graph side effects: annotation is a pure transformation.
    assert graph.edge_count() == 0


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(finding=findings(), amendment=amendments())
def test_annotation_is_idempotent_in_shape(
    finding: Finding, amendment: AmendmentInfo
) -> None:
    """Re-annotating with the same amendment rebuilds (not appends) the note.

    R5.7 — the amendment note is always derived from the amendment, so annotating
    an already-annotated finding with the same amendment yields an identical note
    rather than accumulating duplicates. This keeps the note stable across
    re-runs of the temporal stage (supports reproducibility, R15.3).

    Feature: rdtii-aegis, Property 17
    **Validates: Requirements 5.7**
    """
    agent = TemporalAgent(InMemoryEvidenceGraph())

    once = agent.annotate_finding(finding, amendment)
    twice = agent.annotate_finding(once, amendment)

    assert once.amendment_note == twice.amendment_note
