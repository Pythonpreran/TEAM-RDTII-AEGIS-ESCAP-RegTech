"""FastAPI REST layer.

Exposes endpoints over the services: analyses (start/status/resume),
documents/structure/portal-failures, findings (list/detail/cross-references/
temporal/review/sign-off), graph (node/compare), negative-evidence,
validation/compare, indicators (upload/list), and export. Bearer-token auth on
every route except the unauthenticated ``GET /health`` liveness probe.
(Requirements 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16)
"""

from aegis.api.app import create_app
from aegis.api.auth import require_bearer_token
from aegis.api.review import (
    InMemoryReviewDecisionRepository,
    PostgresReviewDecisionRepository,
    ReviewDecision,
    ReviewDecisionRepository,
)
from aegis.api.services import (
    AegisServices,
    AnalysisNotConfiguredError,
    AnalysisNotFoundError,
    FindingNotFoundError,
)

__all__ = [
    "create_app",
    "require_bearer_token",
    "AegisServices",
    "AnalysisNotConfiguredError",
    "AnalysisNotFoundError",
    "FindingNotFoundError",
    "ReviewDecision",
    "ReviewDecisionRepository",
    "InMemoryReviewDecisionRepository",
    "PostgresReviewDecisionRepository",
]
