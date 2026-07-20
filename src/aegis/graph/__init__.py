"""Evidence Graph Service.

Neo4j-backed system of record. Stores findings as typed nodes and typed edges
(supports, contradicts, amends, references, supersedes); serves node detail and
comparative cross-jurisdiction queries; never substitutes non-graph data; and
returns structured errors. (Requirements 7, 15.2)
"""

from aegis.graph.service import (
    ComparativeResult,
    EdgeType,
    EvidenceGraph,
    InMemoryEvidenceGraph,
    InvalidEdgeTypeError,
    JurisdictionFindings,
    Neo4jEvidenceGraph,
    NodeDetail,
    NodeId,
    NodeNotFoundError,
    ProvenanceChain,
    coerce_edge_type,
    connect,
    make_finding_id,
)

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
