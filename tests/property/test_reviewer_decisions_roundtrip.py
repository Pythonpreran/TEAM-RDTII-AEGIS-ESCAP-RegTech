"""Property test for reviewer-decision round-trip persistence.

Feature: rdtii-aegis, Property 35

Property 35: Reviewer decisions persist round-trip.
*For any* reviewer action (approve, reject, flag, edit) on a Finding, persisting
then reading back returns the same decision bound to that Finding.

**Validates: Requirements 10.6**

A reviewer decision is recorded through the :class:`ReviewDecisionRepository`
that backs the ``POST /findings/{id}/review`` endpoint (design.md §7,
``review_decisions`` table) and then read back through the same repository's
``list_for_finding`` path. The decision verb, reviewer identifier, optional
``edited_fields`` payload, and -- crucially -- the bound ``finding_id`` must
survive the round trip unchanged. Reading back a finding's audit trail must
return exactly the decisions written for *that* finding, in insertion order, and
never a decision bound to a different finding.

The store is exercised with the :class:`InMemoryReviewDecisionRepository` the
existing API tests use, so the property runs without a live PostgreSQL backend.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

import pytest

from aegis.api import InMemoryReviewDecisionRepository, ReviewDecision

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# The four reviewer actions the Audit UI offers (R10.3) and the
# ``review_decisions.decision`` CHECK constraint enforces (design §7).
_DECISION_TYPES = ["APPROVE", "REJECT", "FLAG", "EDIT"]

# A small pool of finding ids so a single generated audit trail records several
# decisions across multiple findings -- this is what makes the "bound to that
# finding" half of the property meaningful (decisions must not leak between
# findings on read-back).
_FINDING_IDS = ["finding-A", "finding-B", "finding-C", "finding-D"]

# JSON-serializable scalar values for an ``EDIT`` payload; the Postgres path
# round-trips ``edited_fields`` through ``json``, so we keep generated payloads
# JSON-safe to mirror what a real reviewer edit could supply.
_json_scalars = st.none() | st.booleans() | st.integers() | st.text(max_size=20)
_edited_fields = st.dictionaries(
    keys=st.text(min_size=1, max_size=12),
    values=_json_scalars,
    max_size=4,
)


@st.composite
def review_decisions(draw: st.DrawFn) -> ReviewDecision:
    """Generate an arbitrary reviewer decision bound to a finding.

    Covers all four reviewer verbs; an ``EDIT`` always carries an
    ``edited_fields`` payload while the other verbs may carry one or none,
    matching what the review endpoint accepts.
    """
    decision = draw(st.sampled_from(_DECISION_TYPES))
    if decision == "EDIT":
        edited = draw(_edited_fields)
    else:
        edited = draw(st.none() | _edited_fields)
    return ReviewDecision(
        finding_id=draw(st.sampled_from(_FINDING_IDS)),
        reviewer_id=draw(st.text(min_size=1, max_size=24)),
        decision=decision,
        edited_fields=edited,
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(decisions=st.lists(review_decisions(), min_size=1, max_size=12))
def test_reviewer_decisions_persist_round_trip(
    decisions: list[ReviewDecision],
) -> None:
    """Persisting reviewer decisions and reading them back is lossless and bound.

    Feature: rdtii-aegis, Property 35
    **Validates: Requirements 10.6**
    """
    repository = InMemoryReviewDecisionRepository()

    # Persist every generated decision in order; each persist binds the decision
    # to its finding id and assigns a store id and timestamp.
    stored = [repository.add(decision) for decision in decisions]

    for original, persisted in zip(decisions, stored, strict=True):
        assert persisted.decision_id is not None
        assert persisted.decided_at is not None
        # The four reviewer-supplied fields are unchanged on persist.
        assert persisted.finding_id == original.finding_id
        assert persisted.decision == original.decision
        assert persisted.reviewer_id == original.reviewer_id
        assert persisted.edited_fields == original.edited_fields

    # For every finding touched, reading back returns exactly the decisions
    # written for it, in insertion order, each still bound to that finding and
    # identical to what was persisted.
    for finding_id in {decision.finding_id for decision in decisions}:
        expected = [row for row in stored if row.finding_id == finding_id]
        read_back = repository.list_for_finding(finding_id)

        assert len(read_back) == len(expected)
        for read_row, expected_row in zip(read_back, expected, strict=True):
            assert read_row.finding_id == finding_id  # bound to *this* finding
            assert read_row.decision == expected_row.decision
            assert read_row.reviewer_id == expected_row.reviewer_id
            assert read_row.edited_fields == expected_row.edited_fields
            assert read_row.decision_id == expected_row.decision_id
            assert read_row.decided_at == expected_row.decided_at
