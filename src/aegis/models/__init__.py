"""Shared Pydantic v2 data models for RDTII-AEGIS.

Structured documents, clauses, provenance, findings, citations, verification
paths, temporal metadata, and graph node/edge types live here. Runtime
validation of these models is itself part of the anti-hallucination guarantee:
invalid findings cannot be constructed.
"""

from aegis.models.document import (
    Clause,
    StoredDocument,
    StructuredDocument,
    StructuredNode,
    compute_sha256,
    make_clause_id,
)
from aegis.models.enums import (
    AuthorityTier,
    DocFormat,
    DocStatus,
    NodeKind,
)
from aegis.models.finding import (
    CandidateFinding,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)
from aegis.models.provenance import (
    Provenance,
    RetrievalEvent,
    TemporalMetadata,
)

__all__ = [
    # enums
    "DocFormat",
    "NodeKind",
    "AuthorityTier",
    "DocStatus",
    # structured document & clause
    "StructuredNode",
    "StructuredDocument",
    "StoredDocument",
    "Clause",
    "make_clause_id",
    "compute_sha256",
    # provenance & temporal
    "RetrievalEvent",
    "Provenance",
    "TemporalMetadata",
    # findings, citations & verification
    "FindingType",
    "VerificationPath",
    "Citation",
    "HumanSignoff",
    "CandidateFinding",
    "Finding",
]
