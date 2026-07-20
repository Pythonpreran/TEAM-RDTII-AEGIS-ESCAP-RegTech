"""Property test for document status transitions.

Feature: rdtii-aegis, Property 16

Property 16: Document status transitions are consistent.
*For any* document: draft/proposed signals yield status NOT_YET_IN_FORCE; a
previously-draft document that gains an enacted amendment date becomes IN_FORCE;
and draft signals combined with missing or zero dates yield NOT_YET_IN_FORCE with
the missing-temporal flag set.

**Validates: Requirements 5.4, 5.5, 5.6**

The property is exercised against :class:`~aegis.agents.TemporalAgent`. Status
*classification* (``classify_status``) reads only the document's title signals and
its temporal dates, so the agent is wired to a driver-free
:class:`~aegis.graph.InMemoryEvidenceGraph` and proven without any live store.

The three Requirement-5 transitions partition cleanly on two observable inputs:
whether the title carries draft/proposed signals, and whether *both* the
enactment and amendment dates are missing or zero (``None`` or the
``date.min`` zero/sentinel some sources emit):

- **Draft + both dates missing/zero (R5.4, R5.6).** Status is
  ``NOT_YET_IN_FORCE`` with the missing-temporal flag set and a
  ``MISSING_TEMPORAL`` review flag raised for human confirmation.
- **Draft + at least one real enacting date (R5.5).** A previously-draft
  instrument that has gained an enacted date is now ``IN_FORCE`` with no flag.
- **No draft signals (scoping).** The recorded status and missing-temporal flag
  are preserved unchanged, so a ``SUPERSEDED``/``REPEALED`` act is never silently
  reclassified.

To keep the expected outcome unambiguous (rather than re-deriving draft detection
from the implementation under test), titles are drawn from two strictly disjoint
pools — one that always carries draft signals and one that never does — and each
test function asserts the outcome for one transition.
"""

from __future__ import annotations

from datetime import date

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from aegis.agents import ReviewFlagKind, TemporalAgent
from aegis.graph import InMemoryEvidenceGraph
from aegis.models import (
    DocFormat,
    DocStatus,
    StructuredDocument,
    TemporalMetadata,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Real dates a source might carry for an enacted/amended instrument.
_DATE_POOL = [
    date(1998, 4, 12),
    date(2005, 1, 1),
    date(2012, 10, 15),
    date(2020, 11, 2),
    date(2024, 2, 29),
]

# Title fragments that always carry draft/proposed signals (matched on word
# boundaries by the agent), combined with a neutral subject below.
_DRAFT_KEYWORDS = [
    "Draft",
    "Proposed",
    "Proposal for the",
    "Exposure Draft",
    "Consultation Draft",
]
_DRAFT_SUFFIX_KEYWORDS = ["Bill"]

# Neutral subjects that contain none of the draft/proposed keywords, so the
# only draft signal in a draft title comes from the injected keyword.
_SUBJECTS = [
    "Data Protection Act",
    "Electronic Transactions Act",
    "Personal Data Protection Regulation",
    "Cybersecurity Framework",
    "Digital Economy Code",
]

# Titles that never carry draft/proposed signals: enacted-instrument names with
# no draft/proposed/proposal/bill/exposure-draft/consultation-draft tokens.
_NON_DRAFT_TITLES = [
    "Data Protection Act 2012",
    "Electronic Transactions Act",
    "Personal Data Protection Regulation 2021",
    "Cybersecurity Act 2018",
    "Consumer Protection Code",
    "Digital Economy Framework Order",
]

# A real date from the pool.
_real_date = st.sampled_from(_DATE_POOL)
# A missing/zero date: absent (``None``) or the zero sentinel (``date.min``).
_missing_date = st.one_of(st.none(), st.just(date.min))
# Any date slot: real, missing, or zero.
_any_date = st.one_of(_real_date, _missing_date)

_doc_format = st.sampled_from(list(DocFormat))
_doc_status = st.sampled_from(list(DocStatus))


@st.composite
def draft_titles(draw: st.DrawFn) -> str:
    """A document title that always carries draft/proposed signals.

    Either a leading keyword ("Draft"/"Proposed"/...) before a neutral subject,
    or a neutral subject followed by "Bill", so exactly one unambiguous draft
    signal is present regardless of the subject wording.
    """
    subject = draw(st.sampled_from(_SUBJECTS))
    if draw(st.booleans()):
        keyword = draw(st.sampled_from(_DRAFT_KEYWORDS))
        return f"{keyword} {subject}"
    keyword = draw(st.sampled_from(_DRAFT_SUFFIX_KEYWORDS))
    return f"{subject} {keyword}"


def _make_doc(
    *,
    title: str,
    enactment_date: date | None,
    last_amended_date: date | None,
    status: DocStatus,
    missing_temporal_flag: bool = False,
    doc_format: DocFormat = DocFormat.HTML,
) -> StructuredDocument:
    """Build a minimal :class:`StructuredDocument` carrying the given temporal facts."""
    return StructuredDocument(
        document_id="doc-status-1",
        title=title,
        jurisdiction="SG",
        source_url="https://sso.agc.gov.sg/Act/example",
        sha256="a" * 64,
        doc_format=doc_format,
        normalized_text="normalized body text",
        temporal=TemporalMetadata(
            enactment_date=enactment_date,
            last_amended_date=last_amended_date,
            status=status,
            missing_temporal_flag=missing_temporal_flag,
        ),
    )


def _agent() -> TemporalAgent:
    """A Temporal Agent wired to the driver-free in-memory graph."""
    return TemporalAgent(InMemoryEvidenceGraph())


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    title=draft_titles(),
    enactment_date=_missing_date,
    last_amended_date=_missing_date,
    base_status=_doc_status,
    base_flag=st.booleans(),
    doc_format=_doc_format,
)
def test_draft_with_missing_dates_is_not_yet_in_force_and_flagged(
    title: str,
    enactment_date: date | None,
    last_amended_date: date | None,
    base_status: DocStatus,
    base_flag: bool,
    doc_format: DocFormat,
) -> None:
    """Draft signals + missing/zero dates ⇒ NOT_YET_IN_FORCE with the flag set.

    R5.4 — a document with draft/proposed signals is not yet in force.
    R5.6 — when such a document's enactment *and* amendment dates are both missing
    or zero, the status is ``NOT_YET_IN_FORCE``, the missing-temporal flag is set,
    and a ``MISSING_TEMPORAL`` review flag is raised for human confirmation. The
    outcome does not depend on the status already recorded on the document.

    Feature: rdtii-aegis, Property 16
    **Validates: Requirements 5.4, 5.6**
    """
    doc = _make_doc(
        title=title,
        enactment_date=enactment_date,
        last_amended_date=last_amended_date,
        status=base_status,
        missing_temporal_flag=base_flag,
        doc_format=doc_format,
    )

    result = _agent().classify_status(doc)

    assert result.is_draft is True
    assert result.status is DocStatus.NOT_YET_IN_FORCE
    assert result.missing_temporal_flag is True
    assert result.review_flag is not None
    assert result.review_flag.kind is ReviewFlagKind.MISSING_TEMPORAL
    assert result.review_flag.document_id == doc.document_id


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    title=draft_titles(),
    enactment_date=_any_date,
    last_amended_date=_any_date,
    base_status=_doc_status,
    base_flag=st.booleans(),
    doc_format=_doc_format,
)
def test_previously_draft_with_enacted_date_becomes_in_force(
    title: str,
    enactment_date: date | None,
    last_amended_date: date | None,
    base_status: DocStatus,
    base_flag: bool,
    doc_format: DocFormat,
) -> None:
    """A previously-draft instrument that has gained an enacted date is IN_FORCE.

    R5.5 — when a draft/proposed instrument carries at least one real enacting
    date (an enactment date or an amendment date that is neither ``None`` nor the
    zero sentinel), its status transitions to ``IN_FORCE`` with the
    missing-temporal flag cleared and no review flag, regardless of the status
    previously recorded on it.

    Feature: rdtii-aegis, Property 16
    **Validates: Requirements 5.5**
    """
    # Restrict to the R5.5 regime: at least one real enacting date is present.
    real = set(_DATE_POOL)
    assume(enactment_date in real or last_amended_date in real)

    doc = _make_doc(
        title=title,
        enactment_date=enactment_date,
        last_amended_date=last_amended_date,
        status=base_status,
        missing_temporal_flag=base_flag,
        doc_format=doc_format,
    )

    result = _agent().classify_status(doc)

    assert result.is_draft is True
    assert result.status is DocStatus.IN_FORCE
    assert result.missing_temporal_flag is False
    assert result.review_flag is None


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    title=st.sampled_from(_NON_DRAFT_TITLES),
    enactment_date=_any_date,
    last_amended_date=_any_date,
    base_status=_doc_status,
    base_flag=st.booleans(),
    doc_format=_doc_format,
)
def test_non_draft_document_preserves_recorded_status(
    title: str,
    enactment_date: date | None,
    last_amended_date: date | None,
    base_status: DocStatus,
    base_flag: bool,
    doc_format: DocFormat,
) -> None:
    """A document without draft signals keeps its recorded status and flag.

    The R5.4-R5.6 transitions are scoped to draft/proposed instruments: a
    document with no draft signals is never reclassified, so its recorded
    ``status`` and ``missing_temporal_flag`` pass through unchanged and no review
    flag is raised. This guards the transition boundary — an enacted, superseded,
    or repealed act is never silently driven to NOT_YET_IN_FORCE/IN_FORCE.

    Feature: rdtii-aegis, Property 16
    **Validates: Requirements 5.4, 5.5, 5.6**
    """
    doc = _make_doc(
        title=title,
        enactment_date=enactment_date,
        last_amended_date=last_amended_date,
        status=base_status,
        missing_temporal_flag=base_flag,
        doc_format=doc_format,
    )

    result = _agent().classify_status(doc)

    assert result.is_draft is False
    assert result.status is base_status
    assert result.missing_temporal_flag is base_flag
    assert result.review_flag is None


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    title=draft_titles(),
    enactment_date=_any_date,
    last_amended_date=_any_date,
    base_status=_doc_status,
    base_flag=st.booleans(),
    doc_format=_doc_format,
)
def test_apply_status_overlays_classification_and_preserves_dates(
    title: str,
    enactment_date: date | None,
    last_amended_date: date | None,
    base_status: DocStatus,
    base_flag: bool,
    doc_format: DocFormat,
) -> None:
    """``apply_status`` overlays the classified status while preserving dates.

    The convenience overlay must report exactly the status and missing-temporal
    flag that ``classify_status`` computes (R5.4-R5.6), while leaving the recorded
    enactment and amendment dates untouched — classification changes *status*, not
    the underlying temporal facts.

    Feature: rdtii-aegis, Property 16
    **Validates: Requirements 5.4, 5.5, 5.6**
    """
    doc = _make_doc(
        title=title,
        enactment_date=enactment_date,
        last_amended_date=last_amended_date,
        status=base_status,
        missing_temporal_flag=base_flag,
        doc_format=doc_format,
    )

    agent = _agent()
    classification = agent.classify_status(doc)
    applied = agent.apply_status(doc)

    # Status and flag mirror the classification result.
    assert applied.status is classification.status
    assert applied.missing_temporal_flag is classification.missing_temporal_flag
    # Recorded dates are preserved unchanged by classification.
    assert applied.enactment_date == doc.temporal.enactment_date
    assert applied.last_amended_date == doc.temporal.last_amended_date
