"""REST API routes mounted under ``/api/v1`` (task 17.1).

Every route in this router is protected by the bearer-token dependency
(:func:`aegis.api.auth.require_bearer_token`); the only unauthenticated route is
the ``GET /health`` liveness probe, which lives on the app directly (see
:mod:`aegis.api.app`).

The handlers are thin: they read the :class:`~aegis.api.services.AegisServices`
container off ``request.app.state.services`` and translate domain errors into
HTTP status codes. Endpoints implemented here (Requirement coverage in
parentheses):

- analyses: start / status / resume (R1.1, R1.9, R15.3)
- documents / structure / portal-failures (R1.5, R1.9, R2.5, R2.6)
- findings: list / detail / cross-references / temporal (R3.1, R4.1, R5.1)
- findings: review / sign-off (R10.3, R10.6, R8.11, R10.8, R13.1)
- graph: node / compare (R7.3, R7.5, R7.6, R15.2)
- negative-evidence (R6.1, R6.3)
- validation / compare (R16.1)
- indicators: upload (422 on missing field) / list (R9.1, R9.6)
- export (R11.1)
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response

from aegis.api.auth import require_bearer_token
from aegis.api.schemas import (
    AnalysisRecord,
    DocumentRecord,
    ExportFormat,
    FindingCrossReferences,
    FindingEnvelope,
    FindingTemporal,
    IndicatorSummary,
    IndicatorUploadResponse,
    NegativeEvidenceRequest,
    ReviewRequest,
    ReviewResponse,
    SignoffRequest,
    SignoffResponse,
    StartAnalysisRequest,
)
from aegis.api.services import (
    AegisServices,
    AnalysisNotConfiguredError,
    AnalysisNotFoundError,
    FindingNotFoundError,
)
from aegis.graph import ComparativeResult, NodeDetail, NodeNotFoundError
from aegis.indicators.models import IndicatorSchemaError, MissingFieldError
from aegis.validation import ProfileNotFoundError, ValidationReport

__all__ = ["router"]

# All routes require a valid bearer token (R: SECURITY — no unauthenticated
# routes except the health probe, which is registered on the app itself).
router = APIRouter(
    prefix="/api/v1",
    dependencies=[Depends(require_bearer_token)],
)


def _services(request: Request) -> AegisServices:
    """Read the service container off app state."""
    return request.app.state.services


# --------------------------------------------------------------------------- #
# Analyses (R1.1, R1.9, R15.3)
# --------------------------------------------------------------------------- #


@router.post(
    "/analyses",
    response_model=AnalysisRecord,
    status_code=status.HTTP_201_CREATED,
    tags=["analyses"],
)
def start_analysis(request: Request, body: StartAnalysisRequest) -> AnalysisRecord:
    """Start a pipeline analysis run (R1.1)."""
    services = _services(request)
    try:
        return services.start_analysis(
            jurisdiction=body.jurisdiction,
            indicators=body.indicators,
            seed=body.seed,
        )
    except AnalysisNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.get(
    "/analyses/{run_id}",
    response_model=AnalysisRecord,
    tags=["analyses"],
)
def get_analysis(request: Request, run_id: str) -> AnalysisRecord:
    """Return the status of an analysis run."""
    try:
        return _services(request).get_analysis(run_id)
    except AnalysisNotFoundError as exc:
        raise _not_found(f"analysis run {run_id!r} not found") from exc


@router.post(
    "/analyses/{run_id}/resume",
    response_model=AnalysisRecord,
    tags=["analyses"],
)
def resume_analysis(request: Request, run_id: str) -> AnalysisRecord:
    """Resume a checkpointed analysis run from its latest checkpoint (R15.3)."""
    services = _services(request)
    try:
        return services.resume_analysis(run_id)
    except AnalysisNotFoundError as exc:
        raise _not_found(f"analysis run {run_id!r} not found") from exc
    except AnalysisNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


# --------------------------------------------------------------------------- #
# Documents (R1.5, R1.9, R2.5)
# --------------------------------------------------------------------------- #


@router.get(
    "/analyses/{run_id}/documents",
    response_model=list[DocumentRecord],
    tags=["documents"],
)
def list_documents(request: Request, run_id: str) -> list[DocumentRecord]:
    """List the stored documents for a run with provenance metadata (R1.5)."""
    try:
        return _services(request).list_documents(run_id)
    except AnalysisNotFoundError as exc:
        raise _not_found(f"analysis run {run_id!r} not found") from exc


@router.get(
    "/analyses/{run_id}/portal-failures",
    tags=["documents"],
)
def list_portal_failures(request: Request, run_id: str) -> list[dict]:
    """List portals that failed during the run (URL + timestamp) (R1.9)."""
    try:
        failures = _services(request).list_portal_failures(run_id)
    except AnalysisNotFoundError as exc:
        raise _not_found(f"analysis run {run_id!r} not found") from exc
    return [f.model_dump(mode="json") for f in failures]


@router.get(
    "/documents/{document_id}/structure",
    response_model=DocumentRecord,
    tags=["documents"],
)
def get_document_structure(request: Request, document_id: str) -> DocumentRecord:
    """Return a document's hierarchy-preserving structure + offsets (R2.5, R2.6)."""
    try:
        return _services(request).get_document_structure(document_id)
    except KeyError as exc:
        raise _not_found(f"document {document_id!r} not found") from exc


# --------------------------------------------------------------------------- #
# Findings (R3.1, R4.1, R5.1)
# --------------------------------------------------------------------------- #


@router.get(
    "/findings",
    response_model=list[FindingEnvelope],
    tags=["findings"],
)
def list_findings(
    request: Request,
    jurisdiction: Annotated[str | None, Query()] = None,
    indicator: Annotated[str | None, Query()] = None,
    run_id: Annotated[str | None, Query()] = None,
) -> list[FindingEnvelope]:
    """List stored findings, optionally filtered (R3.1)."""
    services = _services(request)
    try:
        return services.list_findings(
            jurisdiction=jurisdiction, indicator=indicator, run_id=run_id
        )
    except AnalysisNotFoundError as exc:
        raise _not_found(f"analysis run {run_id!r} not found") from exc


@router.get(
    "/findings/{finding_id}",
    response_model=FindingEnvelope,
    tags=["findings"],
)
def get_finding(request: Request, finding_id: str) -> FindingEnvelope:
    """Return a single finding by node id."""
    try:
        return _services(request).get_finding(finding_id)
    except KeyError as exc:
        raise _not_found(f"finding {finding_id!r} not found") from exc


@router.get(
    "/findings/{finding_id}/cross-references",
    response_model=FindingCrossReferences,
    tags=["findings"],
)
def get_finding_cross_references(
    request: Request, finding_id: str
) -> FindingCrossReferences:
    """Return the cross-references detected for a finding (R4.1, R10.4)."""
    try:
        envelope = _services(request).get_finding(finding_id)
    except KeyError as exc:
        raise _not_found(f"finding {finding_id!r} not found") from exc
    return FindingCrossReferences(
        finding_id=finding_id,
        cross_references=list(envelope.finding.cross_references),
    )


@router.get(
    "/findings/{finding_id}/temporal",
    response_model=FindingTemporal,
    tags=["findings"],
)
def get_finding_temporal(request: Request, finding_id: str) -> FindingTemporal:
    """Return the temporal status/history for a finding (R5.1, R10.5)."""
    try:
        envelope = _services(request).get_finding(finding_id)
    except KeyError as exc:
        raise _not_found(f"finding {finding_id!r} not found") from exc
    return FindingTemporal(
        finding_id=finding_id,
        temporal_status=envelope.finding.temporal_status,
        amendment_note=envelope.finding.amendment_note,
    )


# --------------------------------------------------------------------------- #
# Audit actions: review & sign-off (R10.3, R10.6, R8.11, R10.8, R13.1)
# --------------------------------------------------------------------------- #


@router.post(
    "/findings/{finding_id}/review",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["findings"],
)
def review_finding(
    request: Request, finding_id: str, body: ReviewRequest
) -> ReviewResponse:
    """Persist an approve/reject/flag/edit decision bound to a finding (R10.3, R10.6).

    The reviewer decision is recorded in the ``review_decisions`` store keyed by
    the finding id (R10.6). When the action is an ``edit`` that changes the
    indicator label, the correction additionally feeds the Active Learning Module
    so it becomes a few-shot example for subsequent classifications (R13.1).
    Returns ``404`` when the finding is unknown so a decision can never bind to a
    non-existent finding.
    """
    services = _services(request)
    try:
        decision, correction_recorded = services.record_review(
            finding_id,
            decision=body.decision.stored_value,
            reviewer_id=body.reviewer_id,
            edits=body.edits,
        )
    except FindingNotFoundError as exc:
        raise _not_found(f"finding {finding_id!r} not found") from exc

    return ReviewResponse(
        finding_id=decision.finding_id,
        decision=decision.decision,
        reviewer_id=decision.reviewer_id,
        decision_id=decision.decision_id,
        decided_at=decision.decided_at,
        edited_fields=decision.edited_fields,
        correction_recorded=correction_recorded,
    )


@router.post(
    "/findings/{finding_id}/signoff",
    response_model=SignoffResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["findings"],
)
def signoff_finding(
    request: Request, finding_id: str, body: SignoffRequest
) -> SignoffResponse:
    """Record the mandatory human sign-off on a finding (R8.11, R10.8).

    Sign-off is the single chokepoint that makes a finding exportable: once
    recorded, ``is_exportable`` is true (R8.12, R11.4). Returns ``404`` when the
    finding is unknown.
    """
    services = _services(request)
    try:
        signed = services.sign_off(
            finding_id, reviewer_id=body.reviewer_id, decision=body.decision
        )
    except FindingNotFoundError as exc:
        raise _not_found(f"finding {finding_id!r} not found") from exc

    assert signed.human_signoff is not None  # set by sign_off
    return SignoffResponse(
        finding_id=finding_id,
        human_signoff=signed.human_signoff,
        is_exportable=signed.is_exportable,
    )


# --------------------------------------------------------------------------- #
# Graph (R7.3-R7.7, R15.2)
# --------------------------------------------------------------------------- #


@router.get(
    "/graph/nodes/{node_id}",
    response_model=NodeDetail,
    tags=["graph"],
)
def get_graph_node(request: Request, node_id: str) -> NodeDetail:
    """Return full node detail + provenance chain for a node (R7.6, R15.2)."""
    try:
        return _services(request).get_node(node_id)
    except NodeNotFoundError as exc:
        raise _not_found(f"graph node {node_id!r} not found") from exc


@router.get(
    "/graph/compare",
    response_model=ComparativeResult,
    tags=["graph"],
)
def compare_graph(
    request: Request,
    indicator: Annotated[str, Query(min_length=1)],
    jurisdictions: Annotated[list[str] | None, Query()] = None,
) -> ComparativeResult:
    """Comparative cross-jurisdiction query for an indicator (R7.3-R7.5).

    On a graph query-execution error the Evidence Graph returns a structured
    ``{error, detail}`` result; this is surfaced as ``502 Bad Gateway`` so the
    failure detail reaches the client without masking it as success (R7.5).
    """
    result = _services(request).compare(indicator, list(jurisdictions or []))
    if result.is_error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": result.error, "detail": result.detail},
        )
    return result


# --------------------------------------------------------------------------- #
# Negative evidence (R6)
# --------------------------------------------------------------------------- #


@router.post(
    "/negative-evidence",
    tags=["negative-evidence"],
)
def evaluate_negative_evidence(
    request: Request, body: NegativeEvidenceRequest
) -> dict:
    """Evaluate the absence of regulation for an indicator with an audit trail (R6)."""
    result = _services(request).evaluate_negative_evidence(
        jurisdiction=body.jurisdiction,
        indicator=body.indicator,
        docs_scanned=body.docs_scanned,
        portals_crawled=body.portals_crawled,
        relevant_clause_count=body.relevant_clause_count,
    )
    return result.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Validation (R16)
# --------------------------------------------------------------------------- #


@router.get(
    "/validation/{jurisdiction}",
    response_model=ValidationReport,
    tags=["validation"],
)
def validate_jurisdiction(request: Request, jurisdiction: str) -> ValidationReport:
    """Compare stored findings to the ESCAP published profile (R16.1).

    Returns ``404`` when no published profile exists for the jurisdiction (the
    precondition of R16.1 "where a published profile exists" is not met).
    """
    try:
        return _services(request).validate_jurisdiction(jurisdiction)
    except ProfileNotFoundError as exc:
        raise _not_found(str(exc)) from exc
    except ValueError as exc:
        # No registry configured.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


# --------------------------------------------------------------------------- #
# Indicators (R9.1, R9.6)
# --------------------------------------------------------------------------- #


@router.get(
    "/indicators",
    response_model=list[IndicatorSummary],
    tags=["indicators"],
)
def list_indicators(request: Request) -> list[IndicatorSummary]:
    """List the loaded indicator definitions (R9.1)."""
    return _services(request).list_indicators()


@router.post(
    "/indicators",
    response_model=IndicatorUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["indicators"],
)
async def upload_indicator(request: Request) -> IndicatorUploadResponse:
    """Upload + compile an indicator YAML definition (R9.1, R9.6).

    The YAML is sent as the raw request body (``Content-Type: application/x-yaml``
    or ``text/plain``). A definition missing a required field is rejected with
    ``422 Unprocessable Entity`` naming the missing field
    (:class:`MissingFieldError`), per R9.6. Any other schema violation is likewise
    reported as ``422``.
    """
    raw = await request.body()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="indicator file must be UTF-8 encoded YAML",
        ) from exc

    services = _services(request)
    try:
        definition = services.load_indicator_yaml(text)
    except MissingFieldError as exc:
        # R9.6: reject and name the missing field.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "missing_field", "field": exc.field_name, "message": str(exc)},
        ) from exc
    except IndicatorSchemaError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "invalid_indicator", "message": str(exc)},
        ) from exc

    summaries = [
        IndicatorSummary(
            framework=definition.framework,
            pillar=definition.pillar,
            indicator_id=ind.id,
            name=ind.name,
        )
        for ind in definition.indicators
    ]
    return IndicatorUploadResponse(
        framework=definition.framework,
        pillar=definition.pillar,
        indicator_count=len(summaries),
        indicators=summaries,
    )


# --------------------------------------------------------------------------- #
# Export (R11)
# --------------------------------------------------------------------------- #


@router.get(
    "/export",
    tags=["export"],
)
def export_findings(
    request: Request,
    fmt: Annotated[ExportFormat, Query(alias="format")] = ExportFormat.JSON,
    jurisdiction: Annotated[str | None, Query()] = None,
    run_id: Annotated[str | None, Query()] = None,
) -> Response:
    """Export signed-off findings as JSON/CSV/XLSX (R11.1, R11.2, R11.4).

    Only findings with recorded human sign-off are included (the Export Engine
    enforces the sign-off gate, R11.4).
    """
    services = _services(request)
    try:
        payload, media_type, filename = services.export_findings(
            jurisdiction=jurisdiction, run_id=run_id, fmt=fmt.value
        )
    except AnalysisNotFoundError as exc:
        raise _not_found(f"analysis run {run_id!r} not found") from exc
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _not_found(detail: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
