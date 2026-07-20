"""Autonomous agents beyond Discovery.

- Cross-Reference Agent: detects inter-law citations, resolves them in the
  graph, creates ``references`` edges, triggers Discovery for missing
  provisions, and injects resolved text as classifier context. (Requirement 4)
- Temporal Agent: records enactment/amendment dates and status, resolves the
  current effective version, marks superseded versions, and flags
  discrepancies. (Requirement 5)
- Negative Evidence Agent: proves absence of regulation with an exhaustive-search
  audit trail, guarded by coverage checks and an external cross-check.
  (Requirement 6)
"""

from aegis.agents.cross_reference import (
    CrossReference,
    CrossReferenceAgent,
    DependencyParser,
    DiscoverySession,
    InMemoryProvisionResolver,
    ProvisionResolver,
    ReferenceLocation,
    ReferenceLocator,
    ReferenceTarget,
    RegexCitationDetector,
    ResolutionStatus,
    ResolvedProvision,
    SpacyDependencyParser,
    augment_passage,
    build_reference_context,
    detect_citations,
)
from aegis.agents.discovery_tag import (
    DiscoveryTag,
    KnownProvision,
    KnownProvisionBaseline,
    classify_discovery,
    tag_findings,
)
from aegis.agents.negative_evidence import (
    AuditTrail,
    CrawlStats,
    ExternalLegislationReference,
    ExternalRefResult,
    InMemoryExternalReference,
    NegativeEvidenceAgent,
    NegativeEvidenceOutcome,
    NegativeEvidenceResult,
)
from aegis.agents.temporal import (
    AmendmentInfo,
    ProvisionVersion,
    ReviewFlag,
    ReviewFlagKind,
    StatusClassification,
    TemporalAgent,
    VersionResolution,
)

__all__ = [
    # Cross-Reference Agent (Requirement 4)
    "ReferenceTarget",
    "ResolvedProvision",
    "ResolutionStatus",
    "CrossReference",
    "ReferenceLocation",
    "ProvisionResolver",
    "InMemoryProvisionResolver",
    "DiscoverySession",
    "ReferenceLocator",
    "DependencyParser",
    "SpacyDependencyParser",
    "RegexCitationDetector",
    "CrossReferenceAgent",
    "build_reference_context",
    "augment_passage",
    "detect_citations",
    # Discovery-Tag agent (MASTER_PLAN 0.4 §5)
    "DiscoveryTag",
    "KnownProvision",
    "KnownProvisionBaseline",
    "classify_discovery",
    "tag_findings",
    # Negative Evidence Agent (Requirement 6)
    "CrawlStats",
    "NegativeEvidenceOutcome",
    "ExternalRefResult",
    "ExternalLegislationReference",
    "InMemoryExternalReference",
    "AuditTrail",
    "NegativeEvidenceResult",
    "NegativeEvidenceAgent",
    # Temporal Agent (Requirement 5)
    "ProvisionVersion",
    "VersionResolution",
    "ReviewFlagKind",
    "ReviewFlag",
    "StatusClassification",
    "AmendmentInfo",
    "TemporalAgent",
]
