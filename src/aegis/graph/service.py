"""Evidence Graph Service — finding upsert and typed-edge writes (R7.1, R7.2).

This module is the write surface of the Evidence Graph (design.md §"Evidence
Graph Service"). Task 8.1 implements exactly two operations:

- :meth:`EvidenceGraph.upsert_finding` — store an accepted :class:`Finding` as a
  typed ``Finding`` node, returning its stable :data:`NodeId` (R7.1). The write
  is an *upsert*: the node id is derived deterministically from the finding's
  identity (jurisdiction + indicator + cited document/offsets), so re-storing the
  same logical finding updates the existing node rather than duplicating it
  (supports the reproducibility guarantee, R15.3).
- :meth:`EvidenceGraph.link` — create a typed edge between two nodes, **strictly
  restricted to the five Requirement 7.2 edge types** ``{supports, contradicts,
  amends, references, supersedes}``. Any other edge type is rejected with
  :class:`InvalidEdgeTypeError`.

Design references
-----------------
- Service contract ............ design.md §"Evidence Graph Service"
- Typed-edge vocabulary (R7.2)  :data:`aegis.graph.schema.TYPED_EDGES`
- Node labels / properties .... :data:`aegis.graph.schema.NODE_LABELS`

Testability / injected driver
-----------------------------
Following the repository pattern used by the Discovery Agent's
:class:`~aegis.discovery.storage.DocumentStorage`, persistence is hidden behind
the :class:`EvidenceGraph` interface with two implementations:

- :class:`InMemoryEvidenceGraph` backs unit/property tests without a live
  database, and exposes small read accessors for assertions.
- :class:`Neo4jEvidenceGraph` runs Cypher against an *injected* session
  (any object satisfying :class:`~aegis.graph.schema.CypherRunner`); ``neo4j`` is
  imported lazily by the :func:`connect` factory only, so importing this module
  never requires the database driver.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from datetime import datetime
from enum import Enum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from aegis.graph.schema import TYPED_EDGES, CypherRunner
from aegis.models import AuthorityTier, Finding, FindingType

__all__ = [
    "NodeId",
    "EdgeType",
    "InvalidEdgeTypeError",
    "NodeNotFoundError",
    "coerce_edge_type",
    "make_finding_id",
    "ProvenanceChain",
    "NodeDetail",
    "JurisdictionFindings",
    "ComparativeResult",
    "EvidenceGraph",
    "InMemoryEvidenceGraph",
    "Neo4jEvidenceGraph",
    "connect",
]

#: A node identifier in the Evidence Graph. Findings use a content-addressed id
#: (see :func:`make_finding_id`); other node kinds key on their natural id
#: (clause_id, document_id, indicator id, jurisdiction name).
NodeId = str


class EdgeType(str, Enum):
    """The five typed relationships permitted between graph nodes (R7.2).

    Values are the lowercase names used throughout the requirements and design
    ("supports, contradicts, amends, references, supersedes"). The uppercase
    Neo4j relationship type is :pyattr:`EdgeType.name` (e.g. ``SUPPORTS``), which
    matches :data:`aegis.graph.schema.TYPED_EDGES` — the single source of truth
    for the deploy-time schema.
    """

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    AMENDS = "amends"
    REFERENCES = "references"
    SUPERSEDES = "supersedes"

    @property
    def relationship_type(self) -> str:
        """The uppercase Neo4j relationship type for this edge (e.g. ``SUPPORTS``)."""
        return self.name


# Consistency guard: the EdgeType enum and the schema's typed-edge set must never
# drift apart. This keeps R7.2 enforced from one definition.
assert {e.relationship_type for e in EdgeType} == set(TYPED_EDGES), (
    "EdgeType members must match schema.TYPED_EDGES exactly"
)


class InvalidEdgeTypeError(ValueError):
    """Raised when a graph link is attempted with a non-R7.2 edge type."""

    def __init__(self, edge: object) -> None:
        allowed = ", ".join(e.value for e in EdgeType)
        super().__init__(
            f"edge type {edge!r} is not permitted; "
            f"edges are restricted to {{{allowed}}} (R7.2)"
        )
        self.edge = edge


def coerce_edge_type(edge: EdgeType | str) -> EdgeType:
    """Coerce ``edge`` to an :class:`EdgeType`, rejecting anything outside R7.2.

    Accepts an :class:`EdgeType` directly, or a string naming one of the five
    permitted edges (case-insensitive, matching either the lowercase value such
    as ``"supports"`` or the uppercase relationship type such as ``"SUPPORTS"``).
    Any other value raises :class:`InvalidEdgeTypeError`.
    """
    if isinstance(edge, EdgeType):
        return edge
    if isinstance(edge, str):
        key = edge.strip().lower()
        for member in EdgeType:
            if key == member.value:
                return member
    raise InvalidEdgeTypeError(edge)


def make_finding_id(finding: Finding) -> NodeId:
    """Return a stable, content-addressed node id for ``finding`` (R7.1, R15.3).

    The id is a SHA-256 over the finding's identity — jurisdiction, indicator,
    finding type, and the exact cited source (document SHA-256 + character
    offsets). Identical logical findings therefore map to the same node id, which
    is what makes :meth:`EvidenceGraph.upsert_finding` idempotent and keeps
    findings stable across re-runs of the same corpus.
    """
    citation = finding.citation
    payload = "\x1f".join(
        [
            finding.jurisdiction,
            finding.indicator,
            finding.finding.value,
            citation.document_sha256,
            str(citation.char_offset_start),
            str(citation.char_offset_end),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _finding_node_props(finding: Finding, finding_id: NodeId) -> dict[str, object]:
    """Project a :class:`Finding` onto the ``Finding`` node property keys.

    Mirrors the property set declared for the ``Finding`` label in
    :data:`aegis.graph.schema.NODE_LABELS`. The dual-path verification outcome is
    flattened to the ``llm_found`` / ``keyword_found`` / ``paths_agree`` keys
    (R15.5), and the optional human sign-off to its three ``human_signoff_*``
    keys (``None`` when the finding has not been signed off).

    The citation/provenance fields (jurisdiction, document title + SHA-256,
    source URL, retrieval timestamp, article/section/paragraph, char offsets, and
    authority tier) are denormalized onto the node so that node detail and
    comparative queries are answerable **from the graph alone** — never by
    substituting a non-graph data source (R7.4) — and so that the complete
    provenance chain from indicator to source clause is reconstructible (R7.6,
    R15.2). Timestamps are stored as ISO-8601 strings (Neo4j-friendly scalars).
    """
    signoff = finding.human_signoff
    vpath = finding.verification_path
    citation = finding.citation
    return {
        "finding_id": finding_id,
        "jurisdiction": finding.jurisdiction,
        "indicator_id": finding.indicator,
        "finding_type": finding.finding.value,
        "confidence": finding.confidence,
        "verbatim_text": finding.verbatim_text,
        "temporal_status": finding.temporal_status,
        # --- citation / provenance (R7.6, R15.2) -------------------------- #
        "document_title": citation.document_title,
        "source_url": str(citation.source_url),
        "retrieval_timestamp": citation.retrieval_timestamp.isoformat(),
        "document_sha256": citation.document_sha256,
        "article": citation.article,
        "section": citation.section,
        "paragraph": citation.paragraph,
        "char_offset_start": citation.char_offset_start,
        "char_offset_end": citation.char_offset_end,
        "authority_tier": int(citation.authority_tier),
        # --- sign-off (R8.11/R8.12) --------------------------------------- #
        "human_signoff_reviewer": signoff.reviewer_id if signoff else None,
        "human_signoff_decision": signoff.decision if signoff else None,
        "human_signoff_ts": signoff.timestamp.isoformat() if signoff else None,
        # --- dual-path verification (R15.5) ------------------------------- #
        "llm_found": vpath.llm_found,
        "keyword_found": vpath.keyword_baseline_found,
        "paths_agree": vpath.paths_agree,
    }


class NodeNotFoundError(KeyError):
    """Raised by :meth:`EvidenceGraph.get_node` when no node has the given id."""

    def __init__(self, node_id: NodeId) -> None:
        super().__init__(node_id)
        self.node_id = node_id

    def __str__(self) -> str:  # KeyError repr would add quotes; keep it plain
        return f"no graph node with id {self.node_id!r}"


class ProvenanceChain(BaseModel):
    """Complete provenance chain from indicator to the exact source clause (R15.2).

    Every link a reviewer needs to trace a finding back to its origin: the RDTII
    indicator, the jurisdiction, the citing finding node, the source document
    (title + content SHA-256 + URL + retrieval time), and the precise location
    within that document (article/section/paragraph + character offsets).
    """

    finding_id: NodeId
    indicator: str
    jurisdiction: str
    document_title: str
    document_sha256: str
    source_url: str
    retrieval_timestamp: datetime
    article: str | None = None
    section: str | None = None
    paragraph: str | None = None
    char_offset_start: int
    char_offset_end: int


class NodeDetail(BaseModel):
    """Full detail returned when a graph node is queried (R7.6, R15.2).

    Carries the stored text content, source URL, article/section identifiers,
    confidence score, authority tier, and temporal metadata mandated by R7.6,
    plus the :class:`ProvenanceChain` that makes the finding fully traceable
    (R15.2). All values are read from the stored graph node — nothing is
    fabricated or fetched from outside the graph (R7.4).
    """

    node_id: NodeId
    finding_type: FindingType
    text: str
    source_url: str
    article: str | None = None
    section: str | None = None
    confidence: float
    authority_tier: AuthorityTier
    temporal_status: str
    provenance: ProvenanceChain


class JurisdictionFindings(BaseModel):
    """The matching findings for a single jurisdiction in a comparative query (R7.3)."""

    jurisdiction: str
    findings: list[NodeDetail] = Field(default_factory=list)


class ComparativeResult(BaseModel):
    """Result of :meth:`EvidenceGraph.compare` (R7.3, R7.4, R7.5, R7.7).

    On success, :attr:`results` holds one :class:`JurisdictionFindings` entry per
    *requested* jurisdiction that has at least one matching finding, in the order
    the jurisdictions were requested. When the query matches nothing, the list is
    empty — never padded with a fabricated substitute (R7.4). On a query
    execution error, :attr:`error` and :attr:`detail` are set instead (R7.5).
    """

    indicator: str
    jurisdictions: list[str] = Field(default_factory=list)
    results: list[JurisdictionFindings] = Field(default_factory=list)
    error: str | None = None
    detail: str | None = None

    @property
    def is_error(self) -> bool:
        """True iff this result represents a query execution failure (R7.5)."""
        return self.error is not None


def _node_detail_from_props(props: Mapping[str, object]) -> NodeDetail:
    """Reconstruct a :class:`NodeDetail` (with provenance) from stored node props.

    Used by both the in-memory and Neo4j implementations so node detail is built
    identically regardless of backing store — the data comes only from the graph
    node's own properties (R7.4).
    """
    chain = ProvenanceChain(
        finding_id=props["finding_id"],  # type: ignore[arg-type]
        indicator=props["indicator_id"],  # type: ignore[arg-type]
        jurisdiction=props["jurisdiction"],  # type: ignore[arg-type]
        document_title=props["document_title"],  # type: ignore[arg-type]
        document_sha256=props["document_sha256"],  # type: ignore[arg-type]
        source_url=props["source_url"],  # type: ignore[arg-type]
        retrieval_timestamp=props["retrieval_timestamp"],  # type: ignore[arg-type]
        article=props.get("article"),  # type: ignore[arg-type]
        section=props.get("section"),  # type: ignore[arg-type]
        paragraph=props.get("paragraph"),  # type: ignore[arg-type]
        char_offset_start=props["char_offset_start"],  # type: ignore[arg-type]
        char_offset_end=props["char_offset_end"],  # type: ignore[arg-type]
    )
    return NodeDetail(
        node_id=props["finding_id"],  # type: ignore[arg-type]
        finding_type=FindingType(props["finding_type"]),
        text=props["verbatim_text"],  # type: ignore[arg-type]
        source_url=props["source_url"],  # type: ignore[arg-type]
        article=props.get("article"),  # type: ignore[arg-type]
        section=props.get("section"),  # type: ignore[arg-type]
        confidence=props["confidence"],  # type: ignore[arg-type]
        authority_tier=AuthorityTier(props["authority_tier"]),
        temporal_status=props["temporal_status"],  # type: ignore[arg-type]
        provenance=chain,
    )


def _dedup_preserving_order(items: Iterable[str]) -> list[str]:
    """Return ``items`` with duplicates removed, preserving first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _record_props(record: object) -> Mapping[str, object]:
    """Extract the ``props`` map from a Neo4j result record.

    The query returns ``properties(f) AS props``; ``neo4j.Record`` supports
    ``record["props"]`` and tests can pass a plain ``{"props": {...}}`` mapping.
    """
    if isinstance(record, Mapping):
        return record["props"]  # type: ignore[return-value]
    return record["props"]  # type: ignore[index]


@runtime_checkable
class EvidenceGraph(Protocol):
    """Write surface of the Evidence Graph (task 8.1; design.md §Evidence Graph).

    Implementations persist findings as typed ``Finding`` nodes (R7.1) and create
    typed edges restricted to the five R7.2 relationship types (R7.2). Node
    detail (R7.6) and comparative cross-jurisdiction queries (R7.3-R7.5, R7.7)
    are served by :meth:`get_node` and :meth:`compare`.
    """

    def upsert_finding(self, finding: Finding) -> NodeId:  # pragma: no cover - protocol
        """Store/replace ``finding`` as a ``Finding`` node; return its node id."""
        ...

    def link(
        self, src: NodeId, dst: NodeId, edge: EdgeType | str
    ) -> None:  # pragma: no cover - protocol
        """Create a typed edge ``src -[edge]-> dst`` (edge restricted to R7.2)."""
        ...

    def get_node(self, node_id: NodeId) -> NodeDetail:  # pragma: no cover - protocol
        """Return full node detail + provenance chain for ``node_id`` (R7.6, R15.2).

        Raises :class:`NodeNotFoundError` if no node has that id.
        """
        ...

    def compare(
        self, indicator: str, jurisdictions: list[str]
    ) -> ComparativeResult:  # pragma: no cover - protocol
        """Return per-jurisdiction findings for ``indicator`` (R7.3, R7.4, R7.5)."""
        ...


class InMemoryEvidenceGraph:
    """In-memory :class:`EvidenceGraph` for tests and local development.

    Keeps findings keyed by their content-addressed node id (upserts replace in
    place, never duplicate) and stores edges as a de-duplicated set of
    ``(src, dst, edge)`` triples. Small read accessors are provided for test
    assertions; :meth:`get_node` and :meth:`compare` serve the R7.3-R7.7 query
    surface entirely from the stored node properties (never substituting
    non-graph data).
    """

    def __init__(self) -> None:
        self._findings: dict[NodeId, Finding] = {}
        self._node_props: dict[NodeId, dict[str, object]] = {}
        self._edges: set[tuple[NodeId, NodeId, EdgeType]] = set()

    def upsert_finding(self, finding: Finding) -> NodeId:
        finding_id = make_finding_id(finding)
        # Store a deep copy so later external mutation cannot corrupt the graph.
        self._findings[finding_id] = finding.model_copy(deep=True)
        self._node_props[finding_id] = _finding_node_props(finding, finding_id)
        return finding_id

    def link(self, src: NodeId, dst: NodeId, edge: EdgeType | str) -> None:
        edge_type = coerce_edge_type(edge)  # raises InvalidEdgeTypeError on bad input
        self._edges.add((src, dst, edge_type))

    # --- read queries (R7.3-R7.7, R15.2) ---------------------------------- #

    def get_node(self, node_id: NodeId) -> NodeDetail:
        """Return full node detail + provenance chain for ``node_id`` (R7.6, R15.2).

        Detail is reconstructed from the stored node properties only. Raises
        :class:`NodeNotFoundError` when the id is unknown.
        """
        props = self._node_props.get(node_id)
        if props is None:
            raise NodeNotFoundError(node_id)
        return _node_detail_from_props(props)

    def compare(self, indicator: str, jurisdictions: list[str]) -> ComparativeResult:
        """Return per-jurisdiction findings for ``indicator`` (R7.3, R7.4).

        For each requested jurisdiction (de-duplicated, original order preserved)
        every stored finding whose ``indicator_id`` matches is returned, grouped
        under that jurisdiction. Jurisdictions with no matching finding are
        omitted, so a query that matches nothing yields an empty ``results`` list
        — never a fabricated substitute (R7.4). The data is read only from stored
        graph nodes (R7.4); this in-memory backend cannot raise a query-execution
        error, so it never returns the R7.5 error shape.
        """
        requested = _dedup_preserving_order(jurisdictions)
        # Group matching findings by jurisdiction in a single pass over the graph.
        by_jurisdiction: dict[str, list[NodeDetail]] = {j: [] for j in requested}
        for props in self._node_props.values():
            if props.get("indicator_id") != indicator:
                continue
            juris = props.get("jurisdiction")
            if juris in by_jurisdiction:
                by_jurisdiction[juris].append(_node_detail_from_props(props))  # type: ignore[index]
        results = [
            JurisdictionFindings(jurisdiction=j, findings=by_jurisdiction[j])
            for j in requested
            if by_jurisdiction[j]
        ]
        return ComparativeResult(
            indicator=indicator, jurisdictions=requested, results=results
        )

    # --- read accessors (test/inspection convenience) --------------------- #

    def get_finding(self, node_id: NodeId) -> Finding | None:
        """Return the stored finding for ``node_id`` (deep copy), or ``None``."""
        stored = self._findings.get(node_id)
        return stored.model_copy(deep=True) if stored is not None else None

    def node_props(self, node_id: NodeId) -> dict[str, object] | None:
        """Return the stored ``Finding`` node properties for ``node_id``."""
        props = self._node_props.get(node_id)
        return dict(props) if props is not None else None

    def edges(self) -> set[tuple[NodeId, NodeId, EdgeType]]:
        """Return a copy of the stored typed edges."""
        return set(self._edges)

    def finding_count(self) -> int:
        """Number of distinct stored finding nodes."""
        return len(self._findings)

    def edge_count(self) -> int:
        """Number of distinct stored typed edges."""
        return len(self._edges)


class Neo4jEvidenceGraph:
    """Neo4j-backed :class:`EvidenceGraph` over an injected Cypher session.

    The ``session`` is any object satisfying :class:`~aegis.graph.schema.CypherRunner`
    (``neo4j.Session`` does); it is injected rather than constructed here, so this
    module imports cleanly without the ``neo4j`` driver installed. Use
    :func:`connect` for a production session that lazily imports ``neo4j``.

    Writes are idempotent: :meth:`upsert_finding` ``MERGE``\\s the ``Finding`` node
    on its ``finding_id`` and ``SET``\\s its properties; :meth:`link` ``MERGE``\\s the
    relationship. The relationship type is taken from the validated
    :class:`EdgeType` (a closed set), so interpolating it into the Cypher string
    is safe from injection.
    """

    _UPSERT_FINDING = (
        "MERGE (f:Finding {finding_id: $finding_id}) "
        "SET f += $props "
        "RETURN f.finding_id AS finding_id"
    )

    _GET_NODE = (
        "MATCH (f:Finding {finding_id: $node_id}) "
        "RETURN properties(f) AS props"
    )

    _COMPARE = (
        "MATCH (f:Finding) "
        "WHERE f.indicator_id = $indicator AND f.jurisdiction IN $jurisdictions "
        "RETURN properties(f) AS props"
    )

    def __init__(self, session: CypherRunner) -> None:
        self._session = session

    def upsert_finding(self, finding: Finding) -> NodeId:
        finding_id = make_finding_id(finding)
        props = _finding_node_props(finding, finding_id)
        self._session.run(self._UPSERT_FINDING, finding_id=finding_id, props=props)
        return finding_id

    def link(self, src: NodeId, dst: NodeId, edge: EdgeType | str) -> None:
        edge_type = coerce_edge_type(edge)  # raises InvalidEdgeTypeError on bad input
        # The relationship type cannot be parameterized in Cypher. It comes from a
        # closed enum (EdgeType), so string interpolation is safe here.
        query = (
            "MATCH (a {id: $src}), (b {id: $dst}) "
            f"MERGE (a)-[:{edge_type.relationship_type}]->(b)"
        )
        self._session.run(query, src=src, dst=dst)

    def get_node(self, node_id: NodeId) -> NodeDetail:
        """Return full node detail + provenance chain for ``node_id`` (R7.6, R15.2).

        Runs a single ``MATCH`` keyed on ``finding_id`` and rebuilds the detail
        from the node's stored properties. Raises :class:`NodeNotFoundError` if
        the node does not exist.
        """
        result = self._session.run(self._GET_NODE, node_id=node_id)
        props = next((_record_props(record) for record in result), None)
        if props is None:
            raise NodeNotFoundError(node_id)
        return _node_detail_from_props(props)

    def compare(self, indicator: str, jurisdictions: list[str]) -> ComparativeResult:
        """Return per-jurisdiction findings for ``indicator`` (R7.3, R7.4, R7.5).

        Findings are read **only** from the graph: a query that matches nothing
        yields an empty ``results`` list, never a fabricated substitute (R7.4).
        If the Cypher query (or result iteration) raises, the failure is caught
        and returned as a structured ``{error, detail}`` response rather than
        propagating the exception (R7.5).
        """
        requested = _dedup_preserving_order(jurisdictions)
        try:
            result = self._session.run(
                self._COMPARE, indicator=indicator, jurisdictions=requested
            )
            by_jurisdiction: dict[str, list[NodeDetail]] = {j: [] for j in requested}
            for record in result:
                props = _record_props(record)
                juris = props.get("jurisdiction")
                if juris in by_jurisdiction:
                    by_jurisdiction[juris].append(_node_detail_from_props(props))  # type: ignore[index]
        except Exception as exc:  # noqa: BLE001 - surface as structured error (R7.5)
            return ComparativeResult(
                indicator=indicator,
                jurisdictions=requested,
                error=type(exc).__name__,
                detail=str(exc),
            )
        results = [
            JurisdictionFindings(jurisdiction=j, findings=by_jurisdiction[j])
            for j in requested
            if by_jurisdiction[j]
        ]
        return ComparativeResult(
            indicator=indicator, jurisdictions=requested, results=results
        )


def connect(
    uri: str,
    *,
    user: str,
    password: str,
    database: str | None = None,
) -> Neo4jEvidenceGraph:
    """Open a Neo4j session and return a :class:`Neo4jEvidenceGraph`.

    ``neo4j`` is imported lazily inside this factory so that the rest of the
    module (and the in-memory implementation used by tests) never requires the
    driver to be installed.
    """
    import neo4j  # lazy: only needed for a live database connection

    driver = neo4j.GraphDatabase.driver(uri, auth=(user, password))
    session = driver.session(database=database) if database else driver.session()
    return Neo4jEvidenceGraph(session)
