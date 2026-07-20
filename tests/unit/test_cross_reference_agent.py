"""Unit tests for the Cross-Reference Agent (task 11.1).

Covers Requirement 4 end to end:

- Detect inter-law citations via regex (and an injectable dependency parser)
  (R4.1).
- Resolve a detected citation in the Evidence Graph and create a single
  ``references`` edge from the citing clause (R4.2, R4.3).
- Trigger ``discover_single`` when the referenced provision is absent (R4.4).
- Inject resolved provision text into the classifier context (R4.5).

All collaborators (graph, resolver, discovery, locator, dependency parser) are
in-memory fakes so the tests run without Neo4j, a browser, or spaCy.
"""

from __future__ import annotations

from datetime import UTC, datetime

from aegis.agents.cross_reference import (
    CrossReferenceAgent,
    DependencyParser,
    InMemoryProvisionResolver,
    ReferenceLocation,
    ReferenceTarget,
    RegexCitationDetector,
    ResolutionStatus,
    augment_passage,
    build_reference_context,
    detect_citations,
)
from aegis.discovery.storage import (
    DocumentStorage,
    InMemoryDocumentRepository,
)
from aegis.graph import EdgeType, InMemoryEvidenceGraph
from aegis.models.document import Clause, compute_sha256
from aegis.models.enums import AuthorityTier, DocFormat
from aegis.models.provenance import Provenance

# --------------------------------------------------------------------------- #
# Helpers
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


# --------------------------------------------------------------------------- #
# R4.1 — detection (regex + dependency parse union)
# --------------------------------------------------------------------------- #


def test_regex_detects_inter_law_citation() -> None:
    detector = RegexCitationDetector()
    targets = detector.detect(
        "The controller shall comply as defined in Section 3 of the "
        "Personal Data Protection Act 2012."
    )
    assert len(targets) == 1
    target = targets[0]
    assert target.unit == "Section"
    assert target.identifier == "3"
    assert target.act_title == "Personal Data Protection Act 2012"
    assert target.match_key == ("personal data protection act 2012", "section", "3")


def test_regex_detects_multiple_citations_and_subdivision() -> None:
    text = (
        "Subject to Article 12A(1) of the Electronic Transactions Act and "
        "regulation 5 of the Data Regulations 2020, the operator must register."
    )
    targets = detect_citations(text)
    keys = {t.match_key for t in targets}
    assert ("electronic transactions act", "article", "12a") in keys
    assert ("data regulations 2020", "regulation", "5") in keys
    # The subdivision on the first citation is captured.
    art = next(t for t in targets if t.identifier == "12A")
    assert art.subdivision == "(1)"


def test_internal_reference_without_act_is_not_detected() -> None:
    # "Section 5" with no "of <Act>" tail is an internal cross-reference, not an
    # inter-law citation, so it must not be reported (R4.1).
    assert detect_citations("as set out in Section 5 above") == []


def test_dependency_parser_results_are_unioned_and_deduplicated() -> None:
    # A fake dependency parser contributes a citation the regex also finds plus a
    # novel one; the duplicate is collapsed and the novel one retained (R4.1).
    class FakeParser:
        def detect(self, text: str) -> list[ReferenceTarget]:
            return [
                ReferenceTarget(
                    raw_text="Section 3 of the Personal Data Protection Act 2012",
                    unit="section",
                    identifier="3",
                    act_title="Personal Data Protection Act 2012",
                ),
                ReferenceTarget(
                    raw_text="Article 9 of the Privacy Code",
                    unit="article",
                    identifier="9",
                    act_title="Privacy Code",
                ),
            ]

    parser: DependencyParser = FakeParser()
    text = "Compliant per Section 3 of the Personal Data Protection Act 2012."
    targets = detect_citations(text, dependency_parser=parser)
    keys = [t.match_key for t in targets]
    # Regex + parser both find PDPA s.3 → reported once; parser-only Privacy Code
    # art.9 is added.
    assert keys.count(("personal data protection act 2012", "section", "3")) == 1
    assert ("privacy code", "article", "9") in keys


# --------------------------------------------------------------------------- #
# R4.2, R4.3 — resolution in graph + single references edge
# --------------------------------------------------------------------------- #


def test_present_provision_creates_single_references_edge() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title="Personal Data Protection Act 2012",
        unit="section",
        identifier="3",
        node_id="node-pdpa-s3",
        context_text="“personal data” means data about an identifiable individual.",
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = make_clause(
        "Personal data has the meaning given in Section 3 of the "
        "Personal Data Protection Act 2012."
    )

    refs = agent.process(clause)

    assert len(refs) == 1
    ref = refs[0]
    assert ref.status is ResolutionStatus.RESOLVED_IN_GRAPH
    assert ref.referenced_node_id == "node-pdpa-s3"
    assert ref.edge_created is True
    # Exactly one references edge: citing clause -> referenced provision (R4.3).
    assert graph.edges() == {
        (clause.clause_id, "node-pdpa-s3", EdgeType.REFERENCES)
    }


def test_repeated_processing_does_not_duplicate_edges() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title="Electronic Transactions Act",
        unit="section",
        identifier="6",
        node_id="node-eta-s6",
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = make_clause("See Section 6 of the Electronic Transactions Act here.")

    agent.process(clause)
    agent.process(clause)

    # Idempotent edge write: still a single edge after processing twice (R4.3).
    assert graph.edge_count() == 1


# --------------------------------------------------------------------------- #
# R4.4 — absent provision triggers discover_single
# --------------------------------------------------------------------------- #


def _store_provision_text(storage: DocumentStorage, text: str, url: str) -> None:
    content = text.encode("utf-8")
    storage.store(
        content=content,
        provenance=Provenance(
            source_url=url,
            retrieval_timestamp=datetime.now(UTC),
            document_type=DocFormat.HTML,
            jurisdiction="Singapore",
            authority_tier=AuthorityTier.TIER_1,
            sha256=compute_sha256(content),
        ),
    )


class RecordingDiscovery:
    """Fake DiscoverySession recording discover_single calls.

    On call it stores the provision text (so a StoredDocument is returned) and,
    when given a resolver + node id, registers the provision so re-resolution
    finds it — mimicking discovery populating the graph (R4.4).
    """

    def __init__(
        self,
        text: str,
        *,
        resolver: InMemoryProvisionResolver | None = None,
        register_as: tuple[str, str, str, str] | None = None,
    ) -> None:
        self._text = text
        self._resolver = resolver
        self._register_as = register_as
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
        self.calls.append(
            {"url": url, "jurisdiction": jurisdiction, "dynamic": dynamic}
        )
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
                context_text=self._text,
            )
        return result.document


class StaticLocator:
    """Fake ReferenceLocator returning a fixed location for any target."""

    def __init__(self, location: ReferenceLocation | None) -> None:
        self._location = location

    def locate(self, target: ReferenceTarget) -> ReferenceLocation | None:
        return self._location


def test_absent_provision_triggers_discovery_then_links() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()  # initially empty -> absent
    discovery = RecordingDiscovery(
        "Section 3 defines personal data for the purposes of this Act.",
        resolver=resolver,
        register_as=(
            "Personal Data Protection Act 2012",
            "section",
            "3",
            "node-discovered-s3",
        ),
    )
    locator = StaticLocator(
        ReferenceLocation(
            url="https://sso.agc.gov.sg/Act/PDPA2012", jurisdiction="Singapore"
        )
    )
    agent = CrossReferenceAgent(
        graph, resolver, discovery=discovery, locator=locator
    )
    clause = make_clause(
        "Defined in Section 3 of the Personal Data Protection Act 2012 herein."
    )

    refs = agent.process(clause, jurisdiction="Singapore")

    # Discovery was triggered for the absent provision (R4.4).
    assert len(discovery.calls) == 1
    assert discovery.calls[0]["url"] == "https://sso.agc.gov.sg/Act/PDPA2012"
    # After discovery + re-resolve, the provision is linked (R4.3, R4.4).
    ref = refs[0]
    assert ref.status is ResolutionStatus.RESOLVED_VIA_DISCOVERY
    assert ref.referenced_node_id == "node-discovered-s3"
    assert ref.edge_created is True
    assert (
        clause.clause_id,
        "node-discovered-s3",
        EdgeType.REFERENCES,
    ) in graph.edges()


def test_discovery_retrieves_text_even_when_not_graphed() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()  # stays empty: never graphed
    discovery = RecordingDiscovery("Retrieved provision text body.")
    locator = StaticLocator(
        ReferenceLocation(url="https://example.gov/act", jurisdiction="Kenya")
    )
    agent = CrossReferenceAgent(
        graph, resolver, discovery=discovery, locator=locator
    )
    clause = make_clause("Per Section 4 of the Data Protection Act this applies.")

    refs = agent.process(clause, jurisdiction="Kenya")

    ref = refs[0]
    assert ref.status is ResolutionStatus.RESOLVED_VIA_DISCOVERY
    # No graph node yet, so no edge — but text is still surfaced for context (R4.5).
    assert ref.edge_created is False
    assert ref.context_text == "Retrieved provision text body."
    assert graph.edge_count() == 0


def test_absent_provision_without_discovery_is_unresolved() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    agent = CrossReferenceAgent(graph, resolver)  # no discovery/locator
    clause = make_clause("Per Section 8 of the Unknown Act this section applies.")

    refs = agent.process(clause)

    assert refs[0].status is ResolutionStatus.UNRESOLVED
    assert refs[0].edge_created is False
    assert graph.edge_count() == 0


def test_discovery_not_triggered_when_locator_returns_none() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    discovery = RecordingDiscovery("text")
    agent = CrossReferenceAgent(
        graph, resolver, discovery=discovery, locator=StaticLocator(None)
    )
    clause = make_clause("Per Section 8 of the Unlocatable Act this applies.")

    refs = agent.process(clause)

    assert refs[0].status is ResolutionStatus.UNRESOLVED
    assert discovery.calls == []


# --------------------------------------------------------------------------- #
# R4.5 — resolved text injected into classifier context
# --------------------------------------------------------------------------- #


def test_resolved_text_injected_into_classifier_context() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title="Personal Data Protection Act 2012",
        unit="section",
        identifier="3",
        node_id="node-pdpa-s3",
        context_text="“personal data” means data about an identifiable individual.",
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = make_clause(
        "Personal data has the meaning in Section 3 of the "
        "Personal Data Protection Act 2012."
    )

    refs = agent.process(clause)
    context = build_reference_context(refs)
    augmented = augment_passage(clause, refs)

    # The referenced provision text is present in the injected context (R4.5).
    assert "identifiable individual" in context
    assert "section 3 of Personal Data Protection Act 2012" in context
    # The augmented passage keeps the original clause text intact (offsets safe).
    assert augmented.startswith(clause.text)
    assert "identifiable individual" in augmented


def test_resolved_context_convenience_matches_process() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title="Electronic Transactions Act",
        unit="section",
        identifier="6",
        node_id="node-eta-s6",
        context_text="An electronic record satisfies a legal writing requirement.",
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = make_clause("Governed by Section 6 of the Electronic Transactions Act.")

    context = agent.resolved_context(clause)
    assert "electronic record" in context


def test_no_citations_yields_empty_context() -> None:
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    agent = CrossReferenceAgent(graph, resolver)
    clause = make_clause("This clause contains no inter-law citation at all.")

    refs = agent.process(clause)
    assert refs == []
    assert build_reference_context(refs) == ""
    assert augment_passage(clause, refs) == clause.text
