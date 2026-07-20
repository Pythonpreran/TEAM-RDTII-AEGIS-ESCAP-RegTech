"""Unit tests for the Cross-Reference Agent resolution / discovery-trigger branches
(task 11.3).

``tests/unit/test_cross_reference_agent.py`` (task 11.1) already covers the
primary present-in-graph (R4.2/R4.3), absent-triggers-discovery (R4.4), and
context-injection (R4.5) happy paths. This module fills the remaining branch
coverage of :meth:`CrossReferenceAgent._resolve_target` and
:meth:`CrossReferenceAgent._trigger_discovery` for the same requirements:

- **R4.2** — the resolver's unit-agnostic ``(act, identifier)`` fallback so a
  citation whose unit name differs from how the provision was stored still
  resolves *in the graph*.
- **R4.4** — discovery is *invoked* but the retrieval fails
  (``discover_single`` returns ``None``) → the reference stays ``UNRESOLVED`` and
  no edge is written; and the ``location.jurisdiction``-blank fallback to the
  caller-supplied jurisdiction.
- **R4.5** — when a provision is discovered and graphed but the graph node
  carries no stored ``context_text``, the freshly retrieved document text is
  still surfaced as the classifier context.

It also exercises a single clause citing two provisions with *different*
outcomes (one present, one absent→discovered) so the ``process`` loop is covered
end to end.

All collaborators are in-memory fakes — no Neo4j, browser, or spaCy required.
"""

from __future__ import annotations

from datetime import UTC, datetime

from aegis.agents.cross_reference import (
    CrossReferenceAgent,
    InMemoryProvisionResolver,
    ReferenceLocation,
    ReferenceTarget,
    ResolutionStatus,
    build_reference_context,
)
from aegis.discovery.storage import DocumentStorage, InMemoryDocumentRepository
from aegis.graph import EdgeType, InMemoryEvidenceGraph
from aegis.models.document import Clause, compute_sha256
from aegis.models.enums import AuthorityTier, DocFormat
from aegis.models.provenance import Provenance

# --------------------------------------------------------------------------- #
# Helpers / fakes
# --------------------------------------------------------------------------- #


def make_clause(text: str, *, document_id: str = "doc-citing") -> Clause:
    return Clause.create(
        document_id=document_id,
        path=["Act", "S.10"],
        text=text,
        char_offset_start=0,
        char_offset_end=len(text),
        language="en",
    )


class StaticLocator:
    """Fake ReferenceLocator returning a fixed location for any target."""

    def __init__(self, location: ReferenceLocation | None) -> None:
        self._location = location

    def locate(self, target: ReferenceTarget) -> ReferenceLocation | None:
        return self._location


class FailingDiscovery:
    """Fake DiscoverySession whose ``discover_single`` always fails (returns None).

    Records calls so a test can assert discovery *was* attempted (R4.4) even
    though retrieval produced nothing.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def discover_single(
        self,
        url: str,
        *,
        jurisdiction: str,
        dynamic: bool = False,
        title: str | None = None,
        doc_format: object | None = None,
    ):
        self.calls.append(
            {"url": url, "jurisdiction": jurisdiction, "dynamic": dynamic, "title": title}
        )
        return None


class GraphingDiscovery:
    """Fake DiscoverySession that stores text and graphs the provision (R4.4).

    On call it returns a real :class:`StoredDocument` for ``text`` and, when given
    a resolver, registers the provision so a subsequent re-resolution links it —
    mimicking discovery populating the Evidence Graph. ``register_context`` lets a
    test control whether the *graph node* carries stored context text, so the
    R4.5 fallback to the retrieved document text can be exercised.
    """

    def __init__(
        self,
        text: str,
        *,
        resolver: InMemoryProvisionResolver | None = None,
        register_as: tuple[str, str, str, str] | None = None,
        register_context: str = "",
    ) -> None:
        self._text = text
        self._resolver = resolver
        self._register_as = register_as
        self._register_context = register_context
        self.calls: list[dict[str, object]] = []
        self._storage = DocumentStorage(InMemoryDocumentRepository())

    def discover_single(
        self,
        url: str,
        *,
        jurisdiction: str,
        dynamic: bool = False,
        title: str | None = None,
        doc_format: object | None = None,
    ):
        self.calls.append({"url": url, "jurisdiction": jurisdiction})
        content = self._text.encode("utf-8")
        result = self._storage.store(
            content=content,
            provenance=Provenance(
                source_url=url,
                retrieval_timestamp=datetime.now(UTC),
                document_type=DocFormat.HTML,
                jurisdiction=jurisdiction,
                authority_tier=AuthorityTier.TIER_1,
                sha256=compute_sha256(content),
            ),
        )
        if self._resolver is not None and self._register_as is not None:
            act, unit, ident, node_id = self._register_as
            self._resolver.register(
                act_title=act,
                unit=unit,
                identifier=ident,
                node_id=node_id,
                context_text=self._register_context,
            )
        return result.document


# --------------------------------------------------------------------------- #
# R4.2 — present-in-graph resolution via the unit-agnostic fallback
# --------------------------------------------------------------------------- #


def test_present_provision_resolves_via_unit_agnostic_fallback() -> None:
    # The provision is stored in the graph under unit "section", but the clause
    # cites it as "article" of the same act. Canonical units differ, so the exact
    # key misses and the resolver falls back to matching on (act, identifier).
    # The reference must still resolve in the graph and create a single edge.
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title="Electronic Transactions Act",
        unit="section",
        identifier="6",
        node_id="node-eta-6",
        context_text="An electronic record is admissible as evidence.",
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = make_clause(
        "As provided in Article 6 of the Electronic Transactions Act, records apply."
    )

    refs = agent.process(clause)

    assert len(refs) == 1
    ref = refs[0]
    # Resolved in the graph despite the unit-name mismatch (R4.2).
    assert ref.status is ResolutionStatus.RESOLVED_IN_GRAPH
    assert ref.referenced_node_id == "node-eta-6"
    assert ref.edge_created is True
    assert graph.edges() == {
        (clause.clause_id, "node-eta-6", EdgeType.REFERENCES)
    }


# --------------------------------------------------------------------------- #
# R4.4 — discovery is attempted but retrieval fails
# --------------------------------------------------------------------------- #


def test_discovery_attempted_but_retrieval_fails_is_unresolved() -> None:
    # discovery + locator are configured and the locator yields a URL, so
    # discover_single IS called (R4.4) — but it returns None (retrieval failed).
    # The reference must end UNRESOLVED with no edge and no context.
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()  # empty -> absent
    discovery = FailingDiscovery()
    locator = StaticLocator(
        ReferenceLocation(
            url="https://sso.agc.gov.sg/Act/Missing", jurisdiction="Singapore"
        )
    )
    agent = CrossReferenceAgent(graph, resolver, discovery=discovery, locator=locator)
    clause = make_clause(
        "Per Section 9 of the Personal Data Protection Act 2012 this rule applies."
    )

    refs = agent.process(clause, jurisdiction="Singapore")

    # Discovery WAS attempted for the absent provision (R4.4).
    assert len(discovery.calls) == 1
    assert discovery.calls[0]["url"] == "https://sso.agc.gov.sg/Act/Missing"
    # Retrieval failed → unresolved, nothing linked or injected.
    ref = refs[0]
    assert ref.status is ResolutionStatus.UNRESOLVED
    assert ref.referenced_node_id is None
    assert ref.edge_created is False
    assert ref.context_text is None
    assert graph.edge_count() == 0


def test_discovery_uses_caller_jurisdiction_when_location_blank() -> None:
    # When the located reference carries no jurisdiction, discovery falls back to
    # the jurisdiction supplied to process() (R4.4).
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    discovery = FailingDiscovery()
    locator = StaticLocator(
        ReferenceLocation(url="https://example.gov/act", jurisdiction="")
    )
    agent = CrossReferenceAgent(graph, resolver, discovery=discovery, locator=locator)
    clause = make_clause("Per Section 2 of the Data Protection Act this applies.")

    agent.process(clause, jurisdiction="Kenya")

    assert discovery.calls[0]["jurisdiction"] == "Kenya"


# --------------------------------------------------------------------------- #
# R4.5 — context injection falls back to retrieved text when the graph node
#        carries no stored context_text
# --------------------------------------------------------------------------- #


def test_discovered_provision_context_falls_back_to_retrieved_text() -> None:
    # The provision is absent, discovery retrieves it and graphs it, but the
    # registered graph node has NO stored context_text. The CrossReference must
    # still surface the retrieved document text as the classifier context (R4.5),
    # while linking the now-present node (R4.4).
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()  # empty -> absent on first lookup
    retrieved = "Section 5 establishes the data breach notification duty."
    discovery = GraphingDiscovery(
        retrieved,
        resolver=resolver,
        register_as=("Data Protection Act", "section", "5", "node-dpa-5"),
        register_context="",  # graph node stores no context text
    )
    locator = StaticLocator(
        ReferenceLocation(url="https://example.gov/dpa", jurisdiction="Kenya")
    )
    agent = CrossReferenceAgent(graph, resolver, discovery=discovery, locator=locator)
    clause = make_clause("See Section 5 of the Data Protection Act for the duty.")

    refs = agent.process(clause, jurisdiction="Kenya")

    ref = refs[0]
    assert ref.status is ResolutionStatus.RESOLVED_VIA_DISCOVERY
    assert ref.referenced_node_id == "node-dpa-5"
    assert ref.edge_created is True
    # Graph node had no context_text, so the retrieved text is used (R4.5).
    assert ref.context_text == retrieved
    context = build_reference_context(refs)
    assert "data breach notification duty" in context
    assert (
        clause.clause_id,
        "node-dpa-5",
        EdgeType.REFERENCES,
    ) in graph.edges()


# --------------------------------------------------------------------------- #
# Mixed outcomes across one clause exercise the process() loop end to end
# --------------------------------------------------------------------------- #


def test_mixed_present_and_discovered_references_in_one_clause() -> None:
    # One citation is already in the graph (R4.2/R4.3); the other is absent and
    # retrieved via discovery (R4.4); both resolved provisions feed context (R4.5).
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title="Personal Data Protection Act 2012",
        unit="section",
        identifier="3",
        node_id="node-pdpa-3",
        context_text="“personal data” means data about an identifiable individual.",
    )
    discovery = GraphingDiscovery(
        "Section 6 of the Electronic Transactions Act recognises electronic records.",
        resolver=resolver,
        register_as=("Electronic Transactions Act", "section", "6", "node-eta-6"),
        register_context="Electronic records are legally recognised.",
    )
    locator = StaticLocator(
        ReferenceLocation(
            url="https://sso.agc.gov.sg/Act/ETA", jurisdiction="Singapore"
        )
    )
    agent = CrossReferenceAgent(graph, resolver, discovery=discovery, locator=locator)
    clause = make_clause(
        "Personal data per Section 3 of the Personal Data Protection Act 2012 and "
        "records per Section 6 of the Electronic Transactions Act both apply."
    )

    refs = agent.process(clause, jurisdiction="Singapore")

    by_status = {ref.status for ref in refs}
    assert by_status == {
        ResolutionStatus.RESOLVED_IN_GRAPH,
        ResolutionStatus.RESOLVED_VIA_DISCOVERY,
    }
    # Discovery was triggered exactly once — only for the absent provision (R4.4).
    assert len(discovery.calls) == 1
    assert discovery.calls[0]["url"] == "https://sso.agc.gov.sg/Act/ETA"
    # Both provisions are linked with a single references edge each (R4.3).
    assert graph.edges() == {
        (clause.clause_id, "node-pdpa-3", EdgeType.REFERENCES),
        (clause.clause_id, "node-eta-6", EdgeType.REFERENCES),
    }
    # Both resolved provisions contribute to the injected classifier context (R4.5).
    context = build_reference_context(refs)
    assert "identifiable individual" in context
    assert "legally recognised" in context
