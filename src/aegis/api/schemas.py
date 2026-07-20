"""Request/response models for the REST API layer.

These Pydantic models define the API's request bodies and the response envelopes
that are not already domain models. Domain models (``Finding``, ``NodeDetail``,
``ComparativeResult``, ``ValidationReport``, ``NegativeEvidenceResult`` …) are
returned directly by the routes, since they are themselves Pydantic v2 models.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from aegis.agents.negative_evidence import NegativeEvidenceResult
from aegis.models import AuthorityTier, DocFormat, Finding, HumanSignoff, StructuredNode

__all__ = [
    "HealthResponse",
    "AnalysisStatus",
    "StartAnalysisRequest",
    "AnalysisRecord",
    "DocumentRecord",
    "FindingEnvelope",
    "FindingCrossReferences",
    "FindingTemporal",
    "NegativeEvidenceRequest",
    "IndicatorSummary",
    "IndicatorUploadResponse",
    "ExportFormat",
    "ReviewAction",
    "ReviewRequest",
    "ReviewResponse",
    "SignoffRequest",
    "SignoffResponse",
]


class HealthResponse(BaseModel):
    """Liveness probe payload returned by the unauthenticated ``GET /health``."""

    status: str = "ok"
    service: str = "rdtii-aegis"


class AnalysisStatus(str, Enum):
    """Lifecycle status of an analysis run."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class StartAnalysisRequest(BaseModel):
    """Body for ``POST /api/v1/analyses`` — start a pipeline run (R1.1).

    ``indicators`` are the target RDTII indicator identifiers (e.g. ``"6.4"``);
    an empty list means "all loaded indicators". ``seed`` pins the deterministic
    decoding seed for reproducibility (R15.4).
    """

    jurisdiction: str = Field(min_length=1)
    indicators: list[str] = Field(default_factory=list)
    seed: int = 0


class AnalysisRecord(BaseModel):
    """Status record for an analysis run (``analyses`` start/status/resume)."""

    run_id: str
    jurisdiction: str
    target_indicators: list[str] = Field(default_factory=list)
    seed: int = 0
    status: AnalysisStatus = AnalysisStatus.PENDING
    docs_scanned: int = 0
    portals_crawled: int = 0
    finding_ids: list[str] = Field(default_factory=list)
    negative_evidence: list[NegativeEvidenceResult] = Field(default_factory=list)
    error_count: int = 0
    detail: str = ""
    created_at: datetime
    updated_at: datetime


class DocumentRecord(BaseModel):
    """Stored-document metadata exposed by the documents endpoints (R1.5, R2.5)."""

    document_id: str
    title: str
    jurisdiction: str
    source_url: str
    sha256: str
    doc_format: DocFormat
    authority_tier: AuthorityTier
    normalized_text: str = ""
    structure: list[StructuredNode] = Field(default_factory=list)


class FindingEnvelope(BaseModel):
    """A finding paired with its content-addressed graph node id (R7.1)."""

    finding_id: str
    finding: Finding


class FindingCrossReferences(BaseModel):
    """Cross-references detected for a finding (R4, R10.4)."""

    finding_id: str
    cross_references: list[str] = Field(default_factory=list)


class FindingTemporal(BaseModel):
    """Temporal history/status for a finding (R5, R10.5)."""

    finding_id: str
    temporal_status: str = ""
    amendment_note: str | None = None


class NegativeEvidenceRequest(BaseModel):
    """Body for ``POST /api/v1/negative-evidence`` (R6).

    Carries the search-coverage counts and the corpus-scan result the Negative
    Evidence Agent evaluates: a determination is only initiated when
    ``relevant_clause_count`` is zero (R6.1) and coverage is adequate (R6.2).
    """

    jurisdiction: str = Field(min_length=1)
    indicator: str = Field(min_length=1)
    docs_scanned: int = Field(ge=0)
    portals_crawled: int = Field(ge=0)
    relevant_clause_count: int = Field(default=0, ge=0)


class IndicatorSummary(BaseModel):
    """A loaded indicator's identity, returned by ``GET /api/v1/indicators`` (R9.1)."""

    framework: str
    pillar: int
    indicator_id: str
    name: str


class IndicatorUploadResponse(BaseModel):
    """Result of uploading an indicator YAML definition (R9.1)."""

    framework: str
    pillar: int
    indicator_count: int
    indicators: list[IndicatorSummary] = Field(default_factory=list)


class ExportFormat(str, Enum):
    """Supported export serializations (R11.1, R11.2)."""

    JSON = "json"
    CSV = "csv"
    XLSX = "xlsx"


class ReviewAction(str, Enum):
    """The four reviewer actions the Audit UI offers on a finding (R10.3).

    Accepts the design's lowercase verbs (``approve``/``reject``/``flag``/
    ``edit``) on the wire; the persisted decision is normalized to the uppercase
    form recorded in the ``review_decisions`` table.
    """

    APPROVE = "approve"
    REJECT = "reject"
    FLAG = "flag"
    EDIT = "edit"

    @property
    def stored_value(self) -> str:
        """The uppercase decision verb persisted in ``review_decisions``."""
        return self.value.upper()


class ReviewRequest(BaseModel):
    """Body for ``POST /api/v1/findings/{id}/review`` (R10.3, R10.6).

    ``decision`` is the reviewer action. ``edits`` carries the changed fields of
    an ``edit`` action; when it includes an ``indicator`` (the corrected label),
    the change additionally feeds the Active Learning Module as a correction
    (R13.1). ``reviewer_id`` identifies the authenticated reviewer recorded on
    the decision (design "reviewer identity is recorded on every decision").
    """

    decision: ReviewAction
    reviewer_id: str = Field(min_length=1)
    edits: dict[str, Any] | None = None

    @field_validator("edits")
    @classmethod
    def _empty_edits_to_none(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        return value or None


class ReviewResponse(BaseModel):
    """Result of recording a reviewer decision (R10.6, R13.1)."""

    finding_id: str
    decision: str
    reviewer_id: str
    decision_id: int | None = None
    decided_at: datetime | None = None
    edited_fields: dict[str, Any] | None = None
    #: True when an EDIT of the indicator label was fed to Active Learning (R13.1).
    correction_recorded: bool = False


class SignoffRequest(BaseModel):
    """Body for ``POST /api/v1/findings/{id}/signoff`` (R8.11, R10.8).

    Records the mandatory human sign-off that is the single gate to export
    eligibility. ``decision`` defaults to ``APPROVE`` (the sign-off verb) and is
    constrained to the :class:`~aegis.models.HumanSignoff` decision set.
    """

    reviewer_id: str = Field(min_length=1)
    decision: str = "APPROVE"


class SignoffResponse(BaseModel):
    """Result of recording a human sign-off on a finding (R8.11, R10.8)."""

    finding_id: str
    human_signoff: HumanSignoff
    #: True once sign-off is recorded — the finding is now exportable (R8.12, R11.4).
    is_exportable: bool
