"""Property test for current-version selection and supersession.

Feature: rdtii-aegis, Property 15

Property 15: Current-version selection and supersession.
*For any* set of versions of the same provision with enactment/amendment dates,
the version with the latest enacted amendment date is selected as current and
every other version is marked superseded by it.

**Validates: Requirements 5.2, 5.3**

The property is exercised against :class:`~aegis.agents.TemporalAgent` wired to
an :class:`~aegis.graph.InMemoryEvidenceGraph`, the driver-free backend, so it is
proven without a live Neo4j connection. ``resolve_versions`` both returns the
selection result and writes ``supersedes`` edges (newer ``->`` older) through the
injected graph, so a single call lets us assert R5.2 (selection) and R5.3
(supersession) together.

A version's *effective date* is its amendment date when amended, otherwise its
enactment date (``last_amended_date or enactment_date``); selection ranks by this
effective date. The generator deliberately mixes real dates, ``None`` (undated),
and ``date.min`` (the zero/sentinel date some sources emit) and draws from a
small date pool so that equal effective dates — and therefore the deterministic
``node_id`` tie-break — are exercised frequently.
"""

from __future__ import annotations

import string
from datetime import date

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.agents import ProvisionVersion, TemporalAgent
from aegis.graph import EdgeType, InMemoryEvidenceGraph

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# A small pool of candidate dates so that equal effective dates recur and the
# node_id tie-break (R5.2 determinism) is actually exercised.
_DATE_POOL = [
    date(1998, 4, 12),
    date(2005, 1, 1),
    date(2012, 10, 15),
    date(2018, 6, 30),
    date(2020, 11, 2),
    date(2023, 8, 11),
]


def _effective(version: ProvisionVersion) -> date | None:
    """The effective date used for selection: amendment date, else enactment date.

    Mirrors :pyattr:`ProvisionVersion.effective_date` — ``last_amended_date`` when
    present, otherwise ``enactment_date`` (``date.min`` is a real, truthy date and
    is therefore retained, not treated as missing).
    """
    return version.last_amended_date or version.enactment_date


# A date slot: a real date from the pool, ``None`` (undated), or the zero sentinel.
_optional_date = st.one_of(
    st.sampled_from(_DATE_POOL),
    st.none(),
    st.just(date.min),
)

# Node ids: short, unique identifiers (the node_id is the version's graph key and
# the deterministic tie-break, so distinct ids keep the reasoning unambiguous).
_node_id = st.text(
    alphabet=string.ascii_letters + string.digits, min_size=1, max_size=8
)


@st.composite
def provision_versions(draw: st.DrawFn) -> list[ProvisionVersion]:
    """Generate 1-6 versions of one provision, each with mixed temporal dates.

    Node ids are unique within the group; each version independently draws an
    enactment date and an amendment date from the optional-date strategy, so the
    space spans fully dated, partially dated, undated, and zero-date versions.
    """
    n = draw(st.integers(min_value=1, max_value=6))
    node_ids = draw(
        st.lists(_node_id, min_size=n, max_size=n, unique=True)
    )
    return [
        ProvisionVersion(
            node_id=nid,
            enactment_date=draw(_optional_date),
            last_amended_date=draw(_optional_date),
        )
        for nid in node_ids
    ]


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(versions=provision_versions())
def test_latest_version_is_current_and_earlier_versions_superseded(
    versions: list[ProvisionVersion],
) -> None:
    """Latest effective version is current; every other version is superseded.

    R5.2 — the selected current version has an effective date no earlier than any
    other version (undated versions never outrank dated ones), and the reported
    ``current_effective_date`` matches it.

    R5.3 — every non-current version is reported superseded and receives exactly
    one ``supersedes`` edge written from the current version (newer ``->`` older)
    to the injected graph.

    Feature: rdtii-aegis, Property 15
    **Validates: Requirements 5.2, 5.3**
    """
    graph = InMemoryEvidenceGraph()
    agent = TemporalAgent(graph)

    res = agent.resolve_versions(versions)

    by_id = {v.node_id: v for v in versions}
    current = by_id[res.current_version_id]

    # ----- R5.2: the current version is the latest effective version --------- #
    # The reported effective date is exactly the selected version's effective date.
    assert res.current_effective_date == _effective(current)

    dated = [v for v in versions if _effective(v) is not None]
    if dated:
        # When any version carries a date, a dated version must be selected and
        # its effective date dominates every other dated version (R5.2).
        current_eff = _effective(current)
        assert current_eff is not None
        assert all(_effective(v) <= current_eff for v in dated)
    else:
        # No version carries any date: selection still yields one current version
        # with no effective date.
        assert res.current_effective_date is None

    # ----- R5.3: every other version is superseded by the current version ---- #
    expected_superseded = {v.node_id for v in versions} - {current.node_id}
    assert set(res.superseded_version_ids) == expected_superseded

    # The graph holds exactly one newer->older supersedes edge per earlier version.
    edges = graph.edges()
    assert graph.edge_count() == len(expected_superseded)
    for earlier_id in expected_superseded:
        assert (current.node_id, earlier_id, EdgeType.SUPERSEDES) in edges
    # Every stored edge is a supersedes edge sourced at the current version.
    for src, _dst, edge_type in edges:
        assert edge_type is EdgeType.SUPERSEDES
        assert src == current.node_id
    # The returned edge list mirrors exactly what was written to the graph (R5.3).
    assert set(res.supersedes_edges) == {
        (current.node_id, earlier_id) for earlier_id in expected_superseded
    }

    # A single-version group resolves to itself with no supersession.
    if len(versions) == 1:
        assert res.superseded_version_ids == []
        assert res.supersedes_edges == []
        assert graph.edge_count() == 0


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(versions=provision_versions(), data=st.data())
def test_current_selection_is_independent_of_input_order(
    versions: list[ProvisionVersion], data: st.DataObject
) -> None:
    """Selection of the current version does not depend on input ordering (R5.2).

    Resolving the same set of versions in a permuted order yields the same current
    version and the same set of superseded versions, confirming the latest-version
    selection (with its ``node_id`` tie-break) is deterministic and order-stable —
    the precondition for reproducible, identical supersession across runs.

    Feature: rdtii-aegis, Property 15
    **Validates: Requirements 5.2, 5.3**
    """
    shuffled = data.draw(st.permutations(versions))

    # No edge writes needed here: compare the pure selection across orderings.
    base = TemporalAgent(InMemoryEvidenceGraph()).resolve_versions(
        versions, write_supersedes=False
    )
    permuted = TemporalAgent(InMemoryEvidenceGraph()).resolve_versions(
        list(shuffled), write_supersedes=False
    )

    assert base.current_version_id == permuted.current_version_id
    assert base.current_effective_date == permuted.current_effective_date
    assert set(base.superseded_version_ids) == set(permuted.superseded_version_ids)
