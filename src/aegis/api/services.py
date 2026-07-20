"""Service container wiring the REST API over the domain services.

:class:`AegisServices` is the API's composition root. It owns the long-lived
domain collaborators — the Evidence Graph, Export Engine, Validation Service,
Negative Evidence Agent, and Indicator Engine — and the in-memory registries the
read endpoints serve from (analyses, documents, structures, portal failures,
findings, loaded indicators).

Analyses are executed through the LangGraph :class:`~aegis.orchestration.Orchestrator`
(the design's pipeline spine). The discovery and classification collaborators are
*injected*: production wires the real Discovery Agent and Two-Pass Classifier,
while tests inject lightweight fakes. When neither is configured the analysis
endpoints report ``503`` rather than pretending to run, so the read-only graph,
validation, negative-evidence, indicator, and export endpoints remain usable on
their own.

The container holds no FastAPI types, so it is unit-testable in isolation and the
route handlers stay thin.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from aegis.agents.cross_reference import (
    CrossReferenceAgent,
    InMemoryProvisionResolver,
    ProvisionResolver,
)
from aegis.agents.negative_evidence import (
    CrawlStats,
    InMemoryExternalReference,
    NegativeEvidenceAgent,
    NegativeEvidenceResult,
)
from aegis.agents.temporal import TemporalAgent
from aegis.api.review import (
    InMemoryReviewDecisionRepository,
    ReviewDecision,
    ReviewDecisionRepository,
)
from aegis.api.schemas import (
    AnalysisRecord,
    AnalysisStatus,
    DocumentRecord,
    FindingEnvelope,
    IndicatorSummary,
)
from aegis.classifier.pass2 import Pass2Classifier
from aegis.discovery.crawler import DiscoveryResult, PortalFailure
from aegis.export import ExportEngine
from aegis.graph import (
    ComparativeResult,
    EvidenceGraph,
    InMemoryEvidenceGraph,
    NodeDetail,
    NodeNotFoundError,
    make_finding_id,
)
from aegis.indicators.compiler import CompiledIndicator, IndicatorEngine
from aegis.indicators.loader import parse_indicator_definition
from aegis.indicators.models import IndicatorDefinition
from aegis.learning import (
    ActiveLearningModule,
    Correction,
    InMemoryCorrectionRepository,
)
from aegis.models import Finding, HumanSignoff, StructuredDocument
from aegis.orchestration import (
    ActiveLearningStage,
    AnalysisRequest,
    ClassificationStage,
    CrossReferenceStage,
    DiscoveryStage,
    ExtractionStage,
    InMemoryPipelineCheckpointer,
    NegativeEvidenceStage,
    Orchestrator,
    PipelineCheckpointer,
    StructuredExtraction,
    TemporalStage,
    default_extractor,
)
from aegis.orchestration.state import PipelineState
from aegis.validation import (
    GroundTruthValidator,
    ProfileNotFoundError,
    ProfileRegistry,
    ValidationReport,
)

__all__ = [
    "AnalysisNotConfiguredError",
    "AnalysisNotFoundError",
    "FindingNotFoundError",
    "AegisServices",
]

#: Type of the injected discovery callable (jurisdiction, indicator_ids) -> result.
DiscoverFn = Callable[[str, list[str]], DiscoveryResult]
#: Type of the injected extraction callable used during analysis.
ExtractFn = Callable[..., StructuredExtraction]


class AnalysisNotConfiguredError(RuntimeError):
    """Raised when an analysis is requested but no discovery/classifier is wired."""


class AnalysisNotFoundError(KeyError):
    """Raised when a run id is not known to the service."""

    def __init__(self, run_id: str) -> None:
        super().__init__(run_id)
        self.run_id = run_id


class FindingNotFoundError(KeyError):
    """Raised when a finding id is not known to the service."""

    def __init__(self, finding_id: str) -> None:
        super().__init__(finding_id)
        self.finding_id = finding_id


def _utcnow() -> datetime:
    return datetime.now(UTC)


class _HashingEmbedder:
    """Deterministic, dependency-free fallback embedder for the API default ALM.

    Maps text to a small fixed-width vector using a stable token hash so the
    in-memory correction store can rank by cosine similarity without a live
    Ollama/BGE-M3 backbone. Production wires a real
    :class:`~aegis.learning.BackboneEmbedder`; this only backs the default
    container so the review endpoint's Active-Learning feed works out of the box.
    """

    _DIM = 64

    def embed(self, text: str) -> list[float]:
        import hashlib

        vector = [0.0] * self._DIM
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = digest[0] % self._DIM
            vector[index] += 1.0
        return vector


@dataclass
class _RunArtifacts:
    """Everything captured from one analysis run for the read endpoints."""

    record: AnalysisRecord
    orchestrator: Orchestrator
    documents: list[DocumentRecord] = field(default_factory=list)
    structures: dict[str, StructuredDocument] = field(default_factory=dict)
    failures: list[PortalFailure] = field(default_factory=list)
    finding_ids: list[str] = field(default_factory=list)


class AegisServices:
    """Composition root wiring the REST API over the domain services.

    Parameters
    ----------
    graph:
        Evidence Graph backing node/compare queries and finding storage (R7).
    export_engine:
        Renders signed-off findings to JSON/CSV/XLSX (R11).
    validator:
        RDTII ground-truth comparison service (R16).
    negative_evidence_agent:
        Determines the absence of regulation with an audit trail (R6).
    indicator_engine:
        Compiles uploaded indicator definitions (R9).
    indicators:
        Indicators already loaded at startup (compiled).
    review_repository:
        Persists reviewer decisions bound to a finding (R10.6). Defaults to an
        in-memory repository.
    active_learning:
        The Active Learning Module fed by indicator-label edits (R13.1) and
        wired into the analysis pipeline as the classification node's per-clause
        few-shot provider (R13.3). Defaults to an in-memory correction store with
        a dependency-free embedder.
    cross_reference_agent / provision_resolver:
        The Cross-Reference Agent (R4) wired into the pipeline's cross-reference
        node, and the resolver it looks provisions up in. Default to an agent over
        the service graph with an in-memory resolver.
    temporal_agent:
        The Temporal Agent (R5) wired into the pipeline's temporal node. Defaults
        to an agent over the service graph.
    discover / classifier:
        Injected discovery callable and Two-Pass Classifier used to run analyses.
        When omitted, the analysis endpoints raise
        :class:`AnalysisNotConfiguredError` (surfaced as ``503``).
    extractor:
        Extraction callable used during analysis (defaults to the dependency-light
        :func:`~aegis.orchestration.default_extractor`).
    checkpointer_factory:
        Builds a fresh checkpointer per run so runs resume independently.
    """

    def __init__(
        self,
        *,
        graph: EvidenceGraph | None = None,
        export_engine: ExportEngine | None = None,
        validator: GroundTruthValidator | None = None,
        negative_evidence_agent: NegativeEvidenceAgent | None = None,
        indicator_engine: IndicatorEngine | None = None,
        indicators: Sequence[CompiledIndicator] = (),
        review_repository: ReviewDecisionRepository | None = None,
        active_learning: ActiveLearningModule | None = None,
        cross_reference_agent: CrossReferenceAgent | None = None,
        provision_resolver: ProvisionResolver | None = None,
        temporal_agent: TemporalAgent | None = None,
        discover: DiscoverFn | None = None,
        classifier: Pass2Classifier | None = None,
        extractor: ExtractFn = default_extractor,
        checkpointer_factory: Callable[[], PipelineCheckpointer] = (
            InMemoryPipelineCheckpointer
        ),
    ) -> None:
        self.graph: EvidenceGraph = graph or InMemoryEvidenceGraph()
        self.export_engine = export_engine or ExportEngine()
        self.validator = validator or GroundTruthValidator()
        self.negative_evidence_agent = (
            negative_evidence_agent
            or NegativeEvidenceAgent(InMemoryExternalReference())
        )
        self.indicator_engine = indicator_engine or IndicatorEngine()
        self.review_repository: ReviewDecisionRepository = (
            review_repository or InMemoryReviewDecisionRepository()
        )
        self.active_learning = active_learning or ActiveLearningModule(
            InMemoryCorrectionRepository(), _HashingEmbedder()
        )
        # Cross-Reference Agent (R4): resolve referenced provisions against the
        # Evidence Graph. Defaults to an in-memory resolver so the agent runs
        # without Neo4j; provisions become resolvable as they are graphed.
        self.cross_reference_agent = cross_reference_agent or CrossReferenceAgent(
            self.graph, provision_resolver or InMemoryProvisionResolver()
        )
        # Temporal Agent (R5): classify document status and annotate findings.
        self.temporal_agent = temporal_agent or TemporalAgent(self.graph)

        self._discover = discover
        self._classifier = classifier
        self._extractor = extractor
        self._checkpointer_factory = checkpointer_factory

        self._indicators: list[CompiledIndicator] = list(indicators)
        self._runs: dict[str, _RunArtifacts] = {}
        self._findings: dict[str, Finding] = {}
        self._documents: dict[str, DocumentRecord] = {}
        self._structures: dict[str, StructuredDocument] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Indicators (R9)
    # ------------------------------------------------------------------ #

    @property
    def analyses_enabled(self) -> bool:
        """True iff discovery and classification are wired (analyses can run)."""
        return self._discover is not None and self._classifier is not None

    def load_indicator_yaml(self, yaml_text: str) -> IndicatorDefinition:
        """Parse + compile an uploaded indicator YAML definition (R9.1, R9.6).

        Parsing raises :class:`~aegis.indicators.models.MissingFieldError` (a
        subclass of :class:`~aegis.indicators.models.IndicatorSchemaError`) naming
        the missing field; the route maps that to ``422``. On success the compiled
        indicators are registered so subsequent analyses can target them.
        """
        import yaml

        data = yaml.safe_load(yaml_text)
        definition = parse_indicator_definition(data)
        compiled = self.indicator_engine.compile_definition(definition)
        with self._lock:
            existing = {ci.indicator_id for ci in self._indicators}
            for ci in compiled:
                if ci.indicator_id not in existing:
                    self._indicators.append(ci)
                    existing.add(ci.indicator_id)
        return definition

    def list_indicators(self) -> list[IndicatorSummary]:
        """Return a summary of every loaded indicator (R9.1)."""
        return [
            IndicatorSummary(
                framework=ci.framework,
                pillar=ci.pillar,
                indicator_id=ci.indicator_id,
                name=ci.indicator.name,
            )
            for ci in self._indicators
        ]

    def _indicators_for(self, requested: Sequence[str]) -> list[CompiledIndicator]:
        """Resolve requested indicator ids to compiled indicators (all if empty)."""
        if not requested:
            return list(self._indicators)
        wanted = set(requested)
        return [ci for ci in self._indicators if ci.indicator_id in wanted]

    # ------------------------------------------------------------------ #
    # Analyses (R1.1, R1.9, R15.3)
    # ------------------------------------------------------------------ #

    def start_analysis(
        self, *, jurisdiction: str, indicators: Sequence[str], seed: int
    ) -> AnalysisRecord:
        """Start (and synchronously run) a pipeline analysis (R1.1, R15.4).

        Builds an :class:`AnalysisRequest`, runs the orchestrator's core loop,
        and records the documents, portal failures, and accepted findings for the
        read endpoints. Raises :class:`AnalysisNotConfiguredError` when no
        discovery/classifier is wired.
        """
        if not self.analyses_enabled:
            raise AnalysisNotConfiguredError(
                "analysis pipeline is not configured (no discovery/classifier wired)"
            )

        compiled = self._indicators_for(indicators)
        request = AnalysisRequest(
            jurisdiction=jurisdiction, indicators=compiled, seed=seed
        )
        run_id = request.run_id or _new_run_id()
        request = AnalysisRequest(
            jurisdiction=jurisdiction,
            indicators=compiled,
            seed=seed,
            run_id=run_id,
        )

        now = _utcnow()
        record = AnalysisRecord(
            run_id=run_id,
            jurisdiction=jurisdiction,
            target_indicators=[ci.indicator_id for ci in compiled],
            seed=seed,
            status=AnalysisStatus.RUNNING,
            created_at=now,
            updated_at=now,
        )
        artifacts = _RunArtifacts(record=record, orchestrator=self._build_orchestrator(compiled))
        with self._lock:
            self._runs[run_id] = artifacts

        return self._execute(artifacts, lambda orch: orch.run(request))

    def resume_analysis(self, run_id: str) -> AnalysisRecord:
        """Resume a checkpointed analysis run (R15.3)."""
        artifacts = self._get_run(run_id)
        return self._execute(artifacts, lambda orch: orch.resume(run_id))

    def get_analysis(self, run_id: str) -> AnalysisRecord:
        """Return the status record for a run (raises if unknown)."""
        return self._get_run(run_id).record

    def list_documents(self, run_id: str) -> list[DocumentRecord]:
        """Return the stored-document metadata for a run (R1.5, R2.5)."""
        artifacts = self._get_run(run_id)
        return list(artifacts.documents)

    def list_portal_failures(self, run_id: str) -> list[PortalFailure]:
        """Return the portal failures recorded during a run (R1.9)."""
        artifacts = self._get_run(run_id)
        return list(artifacts.failures)

    def get_document_structure(self, document_id: str) -> DocumentRecord:
        """Return a document's hierarchy-preserving structure (R2.5).

        Raises :class:`KeyError` when the document is unknown.
        """
        structured = self._structures.get(document_id)
        base = self._documents.get(document_id)
        if structured is None or base is None:
            raise KeyError(document_id)
        return base.model_copy(
            update={
                "normalized_text": structured.normalized_text,
                "structure": list(structured.structure),
            }
        )

    # ------------------------------------------------------------------ #
    # Findings (R7.1, R4, R5)
    # ------------------------------------------------------------------ #

    def list_findings(
        self,
        *,
        jurisdiction: str | None = None,
        indicator: str | None = None,
        run_id: str | None = None,
    ) -> list[FindingEnvelope]:
        """List stored findings, optionally filtered by jurisdiction/indicator/run."""
        if run_id is not None:
            ids = self._get_run(run_id).finding_ids
            items = [(fid, self._findings[fid]) for fid in ids if fid in self._findings]
        else:
            items = list(self._findings.items())

        out: list[FindingEnvelope] = []
        for fid, finding in items:
            if jurisdiction and finding.jurisdiction.casefold() != jurisdiction.casefold():
                continue
            if indicator and finding.indicator != indicator:
                continue
            out.append(FindingEnvelope(finding_id=fid, finding=finding))
        return out

    def get_finding(self, finding_id: str) -> FindingEnvelope:
        """Return a single finding by its node id (raises :class:`KeyError`)."""
        finding = self._findings.get(finding_id)
        if finding is None:
            raise KeyError(finding_id)
        return FindingEnvelope(finding_id=finding_id, finding=finding)

    def findings_for_jurisdiction(self, jurisdiction: str) -> list[Finding]:
        """Return every stored finding for ``jurisdiction`` (validation/export)."""
        return [
            f
            for f in self._findings.values()
            if f.jurisdiction.casefold() == jurisdiction.casefold()
        ]

    # ------------------------------------------------------------------ #
    # Review & sign-off (R10.3, R10.6, R8.11, R10.8, R13.1)
    # ------------------------------------------------------------------ #

    def record_review(
        self,
        finding_id: str,
        *,
        decision: str,
        reviewer_id: str,
        edits: dict[str, object] | None = None,
    ) -> tuple[ReviewDecision, bool]:
        """Persist a reviewer decision bound to a finding (R10.3, R10.6).

        ``decision`` is one of ``APPROVE``/``REJECT``/``FLAG``/``EDIT``. The
        decision is recorded in the ``review_decisions`` store keyed by
        ``finding_id`` so it is associated with the finding (R10.6). When the
        decision is an ``EDIT`` that changes the indicator label, the correction
        (clause text, original label, corrected label, jurisdiction, reviewer) is
        additionally fed to the Active Learning Module (R13.1).

        Returns ``(stored_decision, correction_recorded)``. Raises
        :class:`FindingNotFoundError` when the finding is unknown so the decision
        can never bind to a non-existent finding.
        """
        finding = self._findings.get(finding_id)
        if finding is None:
            raise FindingNotFoundError(finding_id)

        normalized = decision.upper()
        record = ReviewDecision(
            finding_id=finding_id,
            reviewer_id=reviewer_id,
            decision=normalized,  # type: ignore[arg-type]
            edited_fields=edits or None,
        )
        stored = self.review_repository.add(record)

        correction_recorded = False
        if normalized == "EDIT" and edits:
            corrected_label = edits.get("indicator")
            if isinstance(corrected_label, str) and corrected_label != finding.indicator:
                # A label edit is a reviewer-verified correction; feed it to the
                # Active Learning Module as a future few-shot example (R13.1).
                self.active_learning.record_correction(
                    Correction(
                        clause_text=finding.verbatim_text,
                        original_label=finding.indicator,
                        corrected_label=corrected_label,
                        jurisdiction=finding.jurisdiction,
                        reviewer_id=reviewer_id,
                    )
                )
                correction_recorded = True

        return stored, correction_recorded

    def sign_off(
        self, finding_id: str, *, reviewer_id: str, decision: str = "APPROVE"
    ) -> Finding:
        """Record the mandatory human sign-off on a finding (R8.11, R10.8).

        Attaches a :class:`~aegis.models.HumanSignoff` to the finding so it
        becomes exportable (``is_exportable`` ⇔ sign-off recorded, R8.12/R11.4)
        and re-upserts it into the Evidence Graph so the graph node reflects the
        sign-off. Returns the signed-off finding. Raises
        :class:`FindingNotFoundError` when the finding is unknown.
        """
        finding = self._findings.get(finding_id)
        if finding is None:
            raise FindingNotFoundError(finding_id)

        signoff = HumanSignoff(
            reviewer_id=reviewer_id,
            decision=decision,  # type: ignore[arg-type]
            timestamp=_utcnow(),
        )
        signed = finding.model_copy(update={"human_signoff": signoff})
        with self._lock:
            self._findings[finding_id] = signed
        # Keep the graph node in sync so export/compare see the sign-off.
        self.graph.upsert_finding(signed)
        return signed

    # ------------------------------------------------------------------ #
    # Graph (R7.3-R7.7)
    # ------------------------------------------------------------------ #

    def get_node(self, node_id: str) -> NodeDetail:
        """Return full node detail + provenance for ``node_id`` (R7.6, R15.2).

        Raises :class:`NodeNotFoundError` when the node is unknown.
        """
        return self.graph.get_node(node_id)

    def compare(self, indicator: str, jurisdictions: list[str]) -> ComparativeResult:
        """Comparative cross-jurisdiction query for ``indicator`` (R7.3-R7.5)."""
        return self.graph.compare(indicator, jurisdictions)

    # ------------------------------------------------------------------ #
    # Negative evidence (R6)
    # ------------------------------------------------------------------ #

    def evaluate_negative_evidence(
        self,
        *,
        jurisdiction: str,
        indicator: str,
        docs_scanned: int,
        portals_crawled: int,
        relevant_clause_count: int,
    ) -> NegativeEvidenceResult:
        """Evaluate the absence of regulation for an indicator (R6)."""
        stats = CrawlStats(docs_scanned=docs_scanned, portals_crawled=portals_crawled)
        return self.negative_evidence_agent.evaluate(
            jurisdiction, indicator, stats, relevant_clause_count=relevant_clause_count
        )

    # ------------------------------------------------------------------ #
    # Validation (R16)
    # ------------------------------------------------------------------ #

    def validate_jurisdiction(self, jurisdiction: str) -> ValidationReport:
        """Compare stored findings to the ESCAP profile for ``jurisdiction`` (R16.1).

        Raises :class:`~aegis.validation.ProfileNotFoundError` when no published
        profile exists (precondition of R16.1 "where a published profile exists").
        """
        findings = self.findings_for_jurisdiction(jurisdiction)
        return self.validator.validate(jurisdiction, findings)

    # ------------------------------------------------------------------ #
    # Export (R11)
    # ------------------------------------------------------------------ #

    def export_findings(
        self, *, jurisdiction: str | None, run_id: str | None, fmt: str
    ) -> tuple[bytes, str, str]:
        """Render signed-off findings to bytes in the requested format (R11).

        Returns ``(payload, media_type, filename)``. ``fmt`` is ``json``/``csv``/
        ``xlsx``. Findings are filtered to the requested run/jurisdiction; the
        Export Engine itself drops any finding without recorded sign-off (R11.4).
        """
        findings = self._export_scope(jurisdiction=jurisdiction, run_id=run_id)
        if fmt == "json":
            return (
                self.export_engine.export_json_bytes(findings),
                "application/json",
                "findings.json",
            )
        if fmt == "csv":
            return (
                self.export_engine.export_csv(findings),
                "text/csv; charset=utf-8",
                "findings.csv",
            )
        return (
            self.export_engine.export_xlsx(findings),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "findings.xlsx",
        )

    def _export_scope(
        self, *, jurisdiction: str | None, run_id: str | None
    ) -> list[Finding]:
        if run_id is not None:
            ids = self._get_run(run_id).finding_ids
            findings = [self._findings[i] for i in ids if i in self._findings]
        else:
            findings = list(self._findings.values())
        if jurisdiction:
            findings = [
                f
                for f in findings
                if f.jurisdiction.casefold() == jurisdiction.casefold()
            ]
        return findings

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _get_run(self, run_id: str) -> _RunArtifacts:
        artifacts = self._runs.get(run_id)
        if artifacts is None:
            raise AnalysisNotFoundError(run_id)
        return artifacts

    def _build_orchestrator(self, indicators: list[CompiledIndicator]) -> Orchestrator:
        """Build a per-run orchestrator wrapping discovery/extraction for capture."""
        capture = _Capture()

        assert self._discover is not None  # guarded by analyses_enabled
        base_discover = self._discover

        def capturing_discover(jurisdiction: str, indicator_ids: list[str]) -> DiscoveryResult:
            result = base_discover(jurisdiction, indicator_ids)
            capture.failures = list(getattr(result, "failures", []) or [])
            return result

        base_extract = self._extractor

        def capturing_extract(doc: object) -> StructuredExtraction:
            extraction = base_extract(doc)
            capture.structures[doc.document_id] = extraction.structured  # type: ignore[attr-defined]
            return extraction

        orchestrator = Orchestrator(
            discovery=DiscoveryStage(capturing_discover),
            classification=ClassificationStage(self._classifier),  # type: ignore[arg-type]
            indicators=indicators,
            extraction=ExtractionStage(capturing_extract),
            graph=self.graph,
            checkpointer=self._checkpointer_factory(),
            cross_reference=CrossReferenceStage(self.cross_reference_agent),
            temporal=TemporalStage(self.temporal_agent),
            negative_evidence=NegativeEvidenceStage(self.negative_evidence_agent),
            active_learning=ActiveLearningStage(self.active_learning),
        )
        # Stash the capture on the orchestrator so _execute can read it back.
        orchestrator._api_capture = capture  # type: ignore[attr-defined]
        return orchestrator

    def _execute(
        self,
        artifacts: _RunArtifacts,
        runner: Callable[[Orchestrator], PipelineState],
    ) -> AnalysisRecord:
        """Run/resume the orchestrator and record its outputs onto the artifacts."""
        orchestrator = artifacts.orchestrator
        capture: _Capture = getattr(orchestrator, "_api_capture", _Capture())
        try:
            state = runner(orchestrator)
        except Exception as exc:  # noqa: BLE001 - surface as a FAILED record
            record = artifacts.record
            artifacts.record = record.model_copy(
                update={
                    "status": AnalysisStatus.FAILED,
                    "detail": f"{type(exc).__name__}: {exc}",
                    "updated_at": _utcnow(),
                }
            )
            return artifacts.record

        self._record_outputs(artifacts, state, capture)
        return artifacts.record

    def _record_outputs(
        self, artifacts: _RunArtifacts, state: PipelineState, capture: _Capture
    ) -> None:
        """Project a finished :class:`PipelineState` onto the read registries."""
        # Documents + structures.
        titles = state["document_titles"]
        documents: list[DocumentRecord] = []
        for doc in state["documents"]:
            structured = capture.structures.get(doc.document_id)
            prov = doc.provenance
            record = DocumentRecord(
                document_id=doc.document_id,
                title=titles.get(doc.document_id, doc.document_id),
                jurisdiction=prov.jurisdiction,
                source_url=str(prov.source_url),
                sha256=doc.sha256,
                doc_format=prov.document_type,
                authority_tier=prov.authority_tier,
            )
            documents.append(record)
            with self._lock:
                self._documents[doc.document_id] = record
                if structured is not None:
                    self._structures[doc.document_id] = structured

        # Accepted findings -> graph node ids + finding registry.
        finding_ids: list[str] = []
        for finding in state["accepted_findings"]:
            fid = make_finding_id(finding)
            finding_ids.append(fid)
            with self._lock:
                self._findings[fid] = finding

        artifacts.documents = documents
        artifacts.structures = dict(capture.structures)
        artifacts.failures = list(capture.failures)
        artifacts.finding_ids = finding_ids
        artifacts.record = artifacts.record.model_copy(
            update={
                "status": AnalysisStatus.COMPLETED,
                "docs_scanned": state["crawl_stats"].docs_scanned,
                "portals_crawled": state["crawl_stats"].portals_crawled,
                "finding_ids": finding_ids,
                "negative_evidence": list(state["negative_evidence"]),
                "error_count": len(state["errors"]),
                "updated_at": _utcnow(),
            }
        )


@dataclass
class _Capture:
    """Mutable per-run capture for portal failures and document structures."""

    failures: list[PortalFailure] = field(default_factory=list)
    structures: dict[str, StructuredDocument] = field(default_factory=dict)


def _new_run_id() -> str:
    import uuid

    return uuid.uuid4().hex


# Re-export for route handlers translating these to HTTP errors.
__all__ += ["NodeNotFoundError", "ProfileNotFoundError", "ProfileRegistry"]
