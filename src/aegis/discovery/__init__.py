"""Discovery Agent.

Crawls registered government legal portals for a jurisdiction, identifies
candidate legislation via keyword + semantic signals, renders JS pages,
computes SHA-256, classifies authority tier, stores provenance atomically,
deduplicates, and continues past unreachable portals. (Requirement 1)
"""

from aegis.discovery.authority import classify_authority_tier
from aegis.discovery.candidates import (
    DEFAULT_SEMANTIC_THRESHOLD,
    CandidateAssessment,
    CandidatePage,
    CandidateSelector,
    IndicatorSeeds,
)
from aegis.discovery.crawler import (
    CrawlStats,
    DiscoveryAgent,
    DiscoveryResult,
    FetchedPage,
    InMemoryPortalFailureRepository,
    InMemoryPortalFetcher,
    PlaywrightPortalFetcher,
    PortalFailure,
    PortalFailureRepository,
    PortalFetcher,
    PortalUnreachableError,
    PostgresPortalFailureRepository,
)
from aegis.discovery.registry import (
    DEFAULT_PORTALS,
    InMemoryPortalRegistry,
    PortalConfig,
    PortalRegistry,
    default_portal_registry,
)
from aegis.discovery.storage import (
    DocumentRepository,
    DocumentStorage,
    IncompleteProvenanceError,
    InMemoryDocumentRepository,
    PostgresDocumentRepository,
    StoreResult,
    assert_complete_provenance,
    compute_sha256,
)

__all__ = [
    "compute_sha256",
    "classify_authority_tier",
    # storage
    "IncompleteProvenanceError",
    "assert_complete_provenance",
    "StoreResult",
    "DocumentRepository",
    "InMemoryDocumentRepository",
    "PostgresDocumentRepository",
    "DocumentStorage",
    # registry
    "PortalConfig",
    "PortalRegistry",
    "InMemoryPortalRegistry",
    "DEFAULT_PORTALS",
    "default_portal_registry",
    # candidate selection
    "IndicatorSeeds",
    "CandidatePage",
    "CandidateAssessment",
    "CandidateSelector",
    "DEFAULT_SEMANTIC_THRESHOLD",
    # crawler
    "CrawlStats",
    "FetchedPage",
    "PortalFailure",
    "PortalUnreachableError",
    "PortalFetcher",
    "InMemoryPortalFetcher",
    "PlaywrightPortalFetcher",
    "PortalFailureRepository",
    "InMemoryPortalFailureRepository",
    "PostgresPortalFailureRepository",
    "DiscoveryResult",
    "DiscoveryAgent",
]
