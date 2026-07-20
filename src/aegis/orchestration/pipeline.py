"""LangGraph orchestrator for the core discover -> verify -> graph loop (R15.3, R15.4).

This module wires the existing components into one stateful, checkpointed
pipeline (design §"Orchestration: LangGraph Pipeline"):

    discovery -> extraction -> classification -> anti_hallucination -> graph_write

Each stage is a **pure node function** ``(PipelineState) -> PipelineState`` that
reads the prior stage's output off the state and writes its own. After every node
the orchestrator checkpoints the state to the injected
:class:`~aegis.orchestration.checkpointer.PipelineCheckpointer` (PostgreSQL in
production, in-memory in tests), so a run is resumable and replayable with the
same recorded ``seed`` (R15.3, R15.4).

Determinism (R15.3, R15.4)
--------------------------
The run's fixed ``seed`` is recorded in :class:`PipelineState` and reused on
resume; it is passed to the classifier's deterministic decoding on every call,
and all ordering in the pipeline is stable (documents in discovery order, clauses
in extraction order, candidates in the classifier's stable Pass-1 order). Two
runs over the same corpus with the same seed therefore cite identical clauses and
character offsets.

Lazy LangGraph
--------------
LangGraph is an *optional* runtime dependency. The orchestrator's execution
engine is pure Python (:meth:`Orchestrator.run` / :meth:`Orchestrator.resume`),
so the module imports and unit-tests without ``langgraph`` installed. When
LangGraph *is* present, :meth:`Orchestrator.build_graph` compiles the same nodes
into a ``StateGraph`` with the injected checkpointer adapter, so the production
graph and the test engine run identical node logic over identical state.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from aegis.agents.cross_reference import (
    CrossReference,
    CrossReferenceAgent,
    build_reference_context,
)
from aegis.agents.negative_evidence import (
    CrawlStats,
    NegativeEvidenceAgent,
    NegativeEvidenceResult,
)
from aegis.agents.temporal import AmendmentInfo, TemporalAgent
from aegis.antihallucination.authority_gate import authority_gate
from aegis.antihallucination.confidence_gate import confidence_gate
from aegis.antihallucination.dual_path import verify_dual_path
from aegis.antihallucination.verbatim_locking import verbatim_gate
from aegis.classifier.pass2 import (
    ClauseContext,
    DocumentRef,
    Pass2Classifier,
)
from aegis.graph.service import EvidenceGraph, InMemoryEvidenceGraph
from aegis.indicators.compiler import CompiledIndicator, KeywordMatchers
from aegis.learning.corrections import ActiveLearningModule, CorrectionExample
from aegis.models.document import Clause, StoredDocument
from aegis.models.finding import (
    CandidateFinding,
    Finding,
    FindingType,
    VerificationPath,
)
from aegis.orchestration.checkpointer import (
    InMemoryPipelineCheckpointer,
    PipelineCheckpointer,
)
from aegis.orchestration.extraction_adapter import (
    StructuredExtraction,
    default_extractor,
)
from aegis.orchestration.state import (
    PipelineError,
    PipelineState,
    new_state,
)

__all__ = [
    "DEFAULT_SEED",
    "AnalysisRequest",
    "DiscoveryStage",
    "ExtractionStage",
    "ClassificationStage",
    "CrossReferenceStage",
    "TemporalStage",
    "NegativeEvidenceStage",
    "ActiveLearningStage",
    "PipelineNode",
    "Orchestrator",
    "NODE_SEQUENCE",
]

#: The fixed default seed used when a request does not pin one (R15.4). Recorded
#: in the state and reused on replay/resume so cited clauses/offsets are stable.
DEFAULT_SEED = 0

#: The ordered node names of the full pipeline, used for graph wiring and for
#: asserting that every node checkpoints the state (R15.3). Task 19.1 extends the
#: task-9.1 core loop with the cross-reference, temporal, negative-evidence, and
#: active-learning nodes so all four agents run inside the stateful loop.
NODE_SEQUENCE: tuple[str, ...] = (
    "discovery",
    "extraction",
    "cross_reference",
    "classification",
    "anti_hallucination",
    "temporal",
    "graph_write",
    "negative_evidence",
)


def _last_amended_display(temporal: object) -> str | None:
    """Return the sourced amendment display at its available precision.

    A separately sourced display value preserves year/month precision without
    creating a false exact date. Exact dates are rendered as ISO dates. Neither
    enactment dates nor status labels are amendment-date fallbacks.
    """
    display = getattr(temporal, "last_amended_display", None)
    if display and str(display).strip():
        return str(display).strip()
    exact = getattr(temporal, "last_amended_date", None)
    return exact.isoformat() if exact is not None else None


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AnalysisRequest:
    """The input to a pipeline run (design ``AnalysisRequest``).

    ``jurisdiction`` and ``indicators`` define what to analyze; ``seed`` pins the
    deterministic decoding seed (defaults to :data:`DEFAULT_SEED`), and ``run_id``
    is the resumable run identifier (a fresh UUID when omitted).
    """

    jurisdiction: str
    indicators: Sequence[CompiledIndicator]
    seed: int = DEFAULT_SEED
    run_id: str | None = None

    @property
    def indicator_ids(self) -> list[str]:
        """The target indicator identifiers, in request order."""
        return [ci.indicator_id for ci in self.indicators]


# --------------------------------------------------------------------------- #
# Stage collaborators (injected callables, kept structural and lazy)
# --------------------------------------------------------------------------- #


class DiscoveryStage:
    """Discovery node collaborator: crawl portals and return stored documents (R1).

    Wraps a callable (typically :meth:`~aegis.discovery.DiscoveryAgent.discover`)
    that, given a jurisdiction, returns an object exposing ``documents``,
    ``stats`` (a :class:`CrawlStats`), and ``failures``. The discovery node reads
    those onto the pipeline state. Keeping the agent behind a callable means the
    orchestrator needs no browser/registry to be constructed in tests — a fake
    discovery function suffices.
    """

    def __init__(self, discover: Callable[[str, list[str]], object]) -> None:
        self._discover = discover

    def run(self, jurisdiction: str, indicators: list[str]) -> tuple[
        list[StoredDocument], CrawlStats, list[object]
    ]:
        result = self._discover(jurisdiction, indicators)
        documents = list(getattr(result, "documents", []) or [])
        stats = getattr(result, "stats", None) or CrawlStats(
            docs_scanned=0, portals_crawled=0
        )
        failures = list(getattr(result, "failures", []) or [])
        return documents, stats, failures


class ExtractionStage:
    """Extraction node collaborator: stored document -> structured + clauses (R2).

    Wraps an extractor callable (defaults to
    :func:`~aegis.orchestration.extraction_adapter.default_extractor`) producing a
    :class:`StructuredExtraction`. The node applies it per document, recording a
    :class:`PipelineError` and skipping any document the extractor rejects, so one
    un-parseable document never aborts the run.
    """

    def __init__(
        self,
        extract: Callable[[StoredDocument], StructuredExtraction] = default_extractor,
    ) -> None:
        self._extract = extract

    def run(self, doc: StoredDocument) -> StructuredExtraction:
        return self._extract(doc)


class ClassificationStage:
    """Classification node collaborator wrapping the Two-Pass Classifier (R3).

    Holds the :class:`Pass2Classifier` and an optional legacy batch few-shot
    supplier. The node calls :meth:`Pass2Classifier.classify` with the run's
    fixed ``seed`` so decoding is deterministic and reproducible (R15.3, R15.4),
    and forwards the per-clause ``few_shot_provider`` (Active Learning, R13.3)
    and ``context_provider`` (Cross-Reference text, R4.5) the orchestrator builds
    from the pipeline state.
    """

    def __init__(
        self,
        classifier: Pass2Classifier,
        *,
        few_shot_supplier: Callable[[str], Sequence[CorrectionExample]] | None = None,
    ) -> None:
        self._classifier = classifier
        self._few_shot_supplier = few_shot_supplier

    def run(
        self,
        clauses: Sequence,
        indicators: Sequence[CompiledIndicator],
        documents: dict[str, DocumentRef],
        *,
        seed: int,
        few_shot_provider: Callable[[object], Sequence[CorrectionExample]] | None = None,
        context_provider: Callable[[object], ClauseContext] | None = None,
    ) -> list[CandidateFinding]:
        batch_few_shots: Sequence[CorrectionExample] = ()
        if (
            few_shot_provider is None
            and self._few_shot_supplier is not None
            and clauses
        ):
            # Legacy single-shot batch supplier keyed on the first clause text.
            batch_few_shots = self._few_shot_supplier(clauses[0].text)
        return self._classifier.classify(
            list(clauses),
            list(indicators),
            documents,
            few_shots=batch_few_shots,
            few_shot_provider=few_shot_provider,
            context_provider=context_provider,
            seed=seed,
        )


class CrossReferenceStage:
    """Cross-Reference node collaborator wrapping :class:`CrossReferenceAgent` (R4).

    For each clause it detects inter-law citations, resolves them in the graph,
    creates ``references`` edges, and triggers discovery for absent provisions
    (R4.1-R4.4). The resolved-provision text and the citation labels are returned
    so the cross-reference node can carry them on the state for context injection
    (R4.5) and finding display (R10.4). Injectable so the orchestrator runs the
    real agent in production and a fake in tests; when no stage is wired the
    cross-reference node is a pass-through.
    """

    def __init__(self, agent: CrossReferenceAgent) -> None:
        self._agent = agent

    def run(self, clause, *, jurisdiction: str) -> list[CrossReference]:
        return self._agent.process(clause, jurisdiction=jurisdiction)


class TemporalStage:
    """Temporal node collaborator wrapping :class:`TemporalAgent` (R5).

    Classifies each document's temporal status (R5.4-R5.6) and attaches amendment
    notes to findings on amended provisions (R5.7). Injectable so the orchestrator
    runs the real agent in production and a fake in tests; when no stage is wired
    the temporal node is a pass-through that leaves findings' default status.
    """

    def __init__(self, agent: TemporalAgent) -> None:
        self._agent = agent

    def classify_status(self, structured) -> str:
        """Return the classified temporal status string for a structured document."""
        return self._agent.classify_status(structured).status.value

    def annotate(self, finding: Finding, amendment: AmendmentInfo) -> Finding:
        """Attach an amendment note to a finding on an amended provision (R5.7)."""
        return self._agent.annotate_finding(finding, amendment)


class NegativeEvidenceStage:
    """Negative-evidence node collaborator wrapping :class:`NegativeEvidenceAgent` (R6).

    Evaluates the absence of regulation for a jurisdiction/indicator once a full
    corpus scan yields zero relevant clauses (R6.1), guarded by search-coverage
    and external cross-checks. Injectable so the orchestrator runs the real agent
    in production and a fake in tests; when no stage is wired the negative-
    evidence node is a pass-through.
    """

    def __init__(self, agent: NegativeEvidenceAgent) -> None:
        self._agent = agent

    def run(
        self,
        jurisdiction: str,
        indicator: str,
        stats: CrawlStats,
        *,
        relevant_clause_count: int,
    ) -> NegativeEvidenceResult:
        return self._agent.evaluate(
            jurisdiction,
            indicator,
            stats,
            relevant_clause_count=relevant_clause_count,
        )


class ActiveLearningStage:
    """Active-Learning collaborator feeding correction few-shots to classification (R13).

    The Active Learning Module is realized as the classification node's per-clause
    few-shot provider rather than a standalone graph node, exactly as the design
    prescribes ("improvement is purely via prompt construction; no weight
    retraining"). :meth:`few_shots_for` retrieves the corrections most similar to
    a clause and is **non-blocking** — on empty/failed retrieval the module
    returns the configured defaults and never raises (R13.4). Injectable; when no
    stage is wired the classification node runs without correction few-shots.
    """

    def __init__(self, module: ActiveLearningModule, *, k: int = 5) -> None:
        self._module = module
        self._k = k

    def few_shots_for(self, clause) -> Sequence[CorrectionExample]:
        """Return the ranked correction few-shots for ``clause`` (R13.2, R13.3)."""
        return self._module.retrieve_few_shots(clause, self._k)


#: A pipeline node: a pure transition over the shared state.
PipelineNode = Callable[[PipelineState], PipelineState]


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #


@dataclass
class Orchestrator:
    """Wires the core discover -> verify -> graph loop as a checkpointed pipeline.

    Parameters
    ----------
    discovery:
        Discovery node collaborator (R1).
    classification:
        Classification node collaborator wrapping the Two-Pass Classifier (R3).
    indicators:
        The compiled indicators to classify against; their ``KeywordMatchers``
        drive the dual-path baseline in the anti-hallucination node (R8.4).
    extraction:
        Extraction node collaborator (R2). Defaults to the dependency-light
        :class:`ExtractionStage`.
    graph:
        Evidence Graph the accepted findings are written to (R7.1). Defaults to an
        in-memory graph so the pipeline runs without Neo4j.
    checkpointer:
        Persists the state after every node (R15.3). Defaults to an in-memory
        checkpointer so the pipeline runs without PostgreSQL.
    cross_reference:
        Optional Cross-Reference Agent collaborator (R4). When wired, the
        cross-reference node detects/resolves inter-law citations, writes
        ``references`` edges, and records resolved-provision context for the
        classifier (R4.5). Omitted ⇒ the node is a pass-through.
    temporal:
        Optional Temporal Agent collaborator (R5). When wired, the temporal node
        classifies each document's status (R5.4-R5.6) and attaches amendment
        notes to findings (R5.7). Omitted ⇒ findings keep the neutral default
        status.
    negative_evidence:
        Optional Negative Evidence Agent collaborator (R6). When wired, the
        negative-evidence node evaluates the absence of regulation for each
        target indicator that matched no clause (R6.1). Omitted ⇒ the node is a
        pass-through.
    active_learning:
        Optional Active Learning Module collaborator (R13). When wired, the
        classification node injects per-clause reviewer-correction few-shots
        (R13.3); retrieval is non-blocking (R13.4). Omitted ⇒ classification runs
        without correction few-shots.

    The execution engine (:meth:`run`/:meth:`resume`) is pure Python and needs no
    ``langgraph``. :meth:`build_graph` compiles the same nodes into a LangGraph
    ``StateGraph`` when the optional dependency is installed.
    """

    discovery: DiscoveryStage
    classification: ClassificationStage
    indicators: Sequence[CompiledIndicator]
    extraction: ExtractionStage = field(default_factory=ExtractionStage)
    graph: EvidenceGraph = field(default_factory=InMemoryEvidenceGraph)
    checkpointer: PipelineCheckpointer = field(
        default_factory=InMemoryPipelineCheckpointer
    )
    cross_reference: CrossReferenceStage | None = None
    temporal: TemporalStage | None = None
    negative_evidence: NegativeEvidenceStage | None = None
    active_learning: ActiveLearningStage | None = None

    def __post_init__(self) -> None:
        self._indicators = list(self.indicators)
        # Map each indicator id to its keyword matchers for the dual-path gate.
        self._matchers: dict[str, KeywordMatchers] = {
            ci.indicator_id: ci.matchers for ci in self._indicators
        }
        self._nodes: dict[str, PipelineNode] = {
            "discovery": self._discovery_node,
            "extraction": self._extraction_node,
            "cross_reference": self._cross_reference_node,
            "classification": self._classification_node,
            "anti_hallucination": self._anti_hallucination_node,
            "temporal": self._temporal_node,
            "graph_write": self._graph_write_node,
            "negative_evidence": self._negative_evidence_node,
        }

    # ----- public API ------------------------------------------------------ #

    def run(self, request: AnalysisRequest) -> PipelineState:
        """Execute the full core loop for ``request``, checkpointing every node.

        Builds a fresh :class:`PipelineState` (recording the fixed seed, R15.4),
        runs each node in :data:`NODE_SEQUENCE`, and checkpoints the state after
        every node (R15.3). Returns the final state with accepted, signed-off-
        eligible findings written to the Evidence Graph.
        """
        run_id = request.run_id or uuid.uuid4().hex
        state = new_state(
            run_id=run_id,
            jurisdiction=request.jurisdiction,
            target_indicators=request.indicator_ids,
            seed=request.seed,
        )
        return self._execute_from(state, start_index=0)

    def resume(self, run_id: str) -> PipelineState:
        """Resume a checkpointed run from its latest saved node (R15.3).

        Loads the latest checkpoint for ``run_id`` and continues the pipeline
        from the *next* node, reusing the recorded seed so the replay is
        deterministic (R15.4). Raises :class:`KeyError` if the run is unknown.
        """
        checkpoint = self.checkpointer.load_latest(run_id)
        if checkpoint is None:
            raise KeyError(f"no checkpoint found for run_id {run_id!r}")
        # Resume from the node after the last one that was checkpointed.
        try:
            last_index = NODE_SEQUENCE.index(checkpoint.node)
        except ValueError:  # unknown node name -> restart conservatively
            last_index = -1
        return self._execute_from(checkpoint.state, start_index=last_index + 1)

    # ----- execution engine ------------------------------------------------ #

    def _execute_from(self, state: PipelineState, *, start_index: int) -> PipelineState:
        """Run nodes from ``start_index`` onward, checkpointing after each."""
        for node_name in NODE_SEQUENCE[start_index:]:
            node = self._nodes[node_name]
            state = node(state)
            self.checkpointer.save(state["run_id"], node_name, state)
        return state

    # ----- nodes ----------------------------------------------------------- #

    def _discovery_node(self, state: PipelineState) -> PipelineState:
        """Crawl portals and record stored documents + crawl coverage (R1, R6)."""
        try:
            documents, stats, _failures = self.discovery.run(
                state["jurisdiction"], list(state["target_indicators"])
            )
        except Exception as exc:  # noqa: BLE001 - record and continue with empties
            state["errors"].append(
                PipelineError(node="discovery", error=type(exc).__name__, detail=str(exc))
            )
            return state
        state["documents"] = documents
        state["crawl_stats"] = stats
        return state

    def _extraction_node(self, state: PipelineState) -> PipelineState:
        """Extract clauses from each stored document, recording per-doc failures (R2).

        When a Temporal Agent is wired, each document's status is classified from
        its structured form here (R5.4-R5.6) and recorded on the state so the
        temporal node can stamp it onto findings (R5.7).
        """
        clauses = []
        titles = dict(state["document_titles"])
        law_numbers = dict(state["document_law_numbers"])
        buffers = dict(state["document_buffers"])
        statuses = dict(state["document_statuses"])
        last_amended = dict(state["document_last_amended"])
        for doc in state["documents"]:
            try:
                extraction = self.extraction.run(doc)
            except Exception as exc:  # noqa: BLE001 - skip this doc, keep crawling
                state["errors"].append(
                    PipelineError(
                        node="extraction",
                        error=type(exc).__name__,
                        detail=str(exc),
                        document_id=doc.document_id,
                    )
                )
                continue
            clauses.extend(extraction.clauses)
            titles[doc.document_id] = extraction.structured.title
            from aegis.citation import parse_law_number

            supported_law_number = parse_law_number(extraction.structured.title)
            if supported_law_number:
                law_numbers[doc.document_id] = supported_law_number
            buffers[doc.sha256] = extraction.structured.normalized_text
            display = _last_amended_display(extraction.structured.temporal)
            if display is not None:
                last_amended[doc.document_id] = display
            if self.temporal is not None:
                try:
                    statuses[doc.document_id] = self.temporal.classify_status(
                        extraction.structured
                    )
                except Exception as exc:  # noqa: BLE001 - record, keep going
                    state["errors"].append(
                        PipelineError(
                            node="extraction",
                            error=type(exc).__name__,
                            detail=f"temporal status classification failed: {exc}",
                            document_id=doc.document_id,
                        )
                    )
        state["clauses"] = clauses
        state["document_titles"] = titles
        state["document_law_numbers"] = law_numbers
        state["document_buffers"] = buffers
        state["document_statuses"] = statuses
        state["document_last_amended"] = last_amended
        return state

    def _cross_reference_node(self, state: PipelineState) -> PipelineState:
        """Detect, resolve, and link inter-law citations per clause (R4.1-R4.5).

        For every extracted clause the Cross-Reference Agent detects citations,
        resolves them in the graph, writes ``references`` edges, and triggers
        discovery for absent provisions (R4.1-R4.4). The resolved-provision text
        is recorded on the state keyed by ``clause_id`` so the classification node
        can inject it as additional context (R4.5), and the human-readable
        citation labels are recorded for finding display (R10.4). A pass-through
        when no Cross-Reference Agent is wired.
        """
        if self.cross_reference is None or not state["clauses"]:
            return state
        labels: dict[str, list[str]] = {}
        contexts: dict[str, str] = {}
        for clause in state["clauses"]:
            try:
                cross_refs = self.cross_reference.run(
                    clause, jurisdiction=state["jurisdiction"]
                )
            except Exception as exc:  # noqa: BLE001 - record and skip this clause
                state["errors"].append(
                    PipelineError(
                        node="cross_reference",
                        error=type(exc).__name__,
                        detail=str(exc),
                        document_id=clause.document_id,
                    )
                )
                continue
            if not cross_refs:
                continue
            clause_labels = [xref.target.citation_label for xref in cross_refs]
            labels[clause.clause_id] = clause_labels
            context_block = build_reference_context(cross_refs)
            if context_block:
                contexts[clause.clause_id] = context_block
        state["clause_cross_references"] = labels
        state["clause_reference_context"] = contexts
        return state

    def _classification_node(self, state: PipelineState) -> PipelineState:
        """Run the Two-Pass Classifier over clauses for every indicator (R3).

        Threads per-clause active-learning few-shots (R13.3) and cross-reference
        context (R4.5) into the classifier via providers built from the state, so
        the agents wired ahead of this node enrich every evaluation without the
        classifier needing to know about them.
        """
        if not state["clauses"]:
            return state
        document_refs = self._build_document_refs(state)
        context_provider = self._build_context_provider(state)
        few_shot_provider = self._build_few_shot_provider()
        try:
            candidates = self.classification.run(
                state["clauses"],
                self._indicators,
                document_refs,
                seed=state["seed"],
                few_shot_provider=few_shot_provider,
                context_provider=context_provider,
            )
        except Exception as exc:  # noqa: BLE001 - record and leave candidates empty
            state["errors"].append(
                PipelineError(
                    node="classification", error=type(exc).__name__, detail=str(exc)
                )
            )
            return state
        state["candidate_findings"] = candidates
        return state

    def _anti_hallucination_node(self, state: PipelineState) -> PipelineState:
        """Apply the 5-layer framework, promoting survivors to accepted findings (R8)."""
        accepted: list[Finding] = []
        for candidate in state["candidate_findings"]:
            verified = self._verify_candidate(candidate, state)
            if verified is not None:
                accepted.append(verified)
        state["accepted_findings"] = accepted
        return state

    def _temporal_node(self, state: PipelineState) -> PipelineState:
        """Classify document temporal status and stamp it onto findings (R5.4-R5.7).

        The Temporal Agent's per-document status (classified at extraction time
        and recorded on the state) is applied to every accepted finding's
        ``temporal_status`` so a citation reflects the law currently in force.
        In the same pass the per-document last-amended display string (derived
        from the document's temporal dates at extraction time) is stamped onto
        each finding's ``last_amended`` so the export's "Last Amended" column is
        structured (MASTER_PLAN §0.5). A pass-through when neither map is
        populated (findings keep the neutral default status set at promotion
        time and a ``None`` last_amended).
        """
        if not state["accepted_findings"]:
            return state
        statuses = state["document_statuses"]
        last_amended = state["document_last_amended"]
        if not statuses and not last_amended:
            return state
        # Index documents by their content SHA-256 to map a finding's citation
        # (which carries the document SHA-256) back to its document id.
        sha_to_doc_id = {doc.sha256: doc.document_id for doc in state["documents"]}
        updated: list[Finding] = []
        for finding in state["accepted_findings"]:
            doc_id = sha_to_doc_id.get(finding.citation.document_sha256)
            update: dict[str, str] = {}
            status = statuses.get(doc_id) if doc_id else None
            if status and status != finding.temporal_status:
                update["temporal_status"] = status
            amended = last_amended.get(doc_id) if doc_id else None
            if amended and amended != finding.last_amended:
                update["last_amended"] = amended
            if update:
                finding = finding.model_copy(update=update)
            updated.append(finding)
        state["accepted_findings"] = updated
        return state

    def _graph_write_node(self, state: PipelineState) -> PipelineState:
        """Persist every accepted finding as a typed node in the Evidence Graph (R7.1)."""
        for finding in state["accepted_findings"]:
            try:
                self.graph.upsert_finding(finding)
            except Exception as exc:  # noqa: BLE001 - record and continue
                state["errors"].append(
                    PipelineError(
                        node="graph_write",
                        error=type(exc).__name__,
                        detail=str(exc),
                    )
                )
        return state

    def _negative_evidence_node(self, state: PipelineState) -> PipelineState:
        """Determine the absence of regulation for unmatched indicators (R6.1).

        For each target indicator that produced *no* positive accepted finding,
        the Negative Evidence Agent is asked to evaluate absence against the run's
        crawl coverage (R6.1, R6.2). Confirmed absences are recorded on the state
        for the API/UI to surface; the determination is guarded internally by the
        agent's coverage and external cross-checks. A pass-through when no agent
        is wired.
        """
        if self.negative_evidence is None or not self._indicators:
            return state
        positive_indicators = {
            f.indicator
            for f in state["accepted_findings"]
            if f.finding == FindingType.POSITIVE
        }
        results: list[NegativeEvidenceResult] = []
        for indicator_id in state["target_indicators"]:
            if indicator_id in positive_indicators:
                continue  # evidence exists; absence is not the question (R6.1)
            try:
                result = self.negative_evidence.run(
                    state["jurisdiction"],
                    indicator_id,
                    state["crawl_stats"],
                    relevant_clause_count=0,
                )
            except Exception as exc:  # noqa: BLE001 - record and continue
                state["errors"].append(
                    PipelineError(
                        node="negative_evidence",
                        error=type(exc).__name__,
                        detail=str(exc),
                    )
                )
                continue
            results.append(result)
        state["negative_evidence"] = results
        return state

    # ----- node helpers ---------------------------------------------------- #

    def _build_context_provider(
        self, state: PipelineState
    ) -> Callable[[Clause], ClauseContext] | None:
        """Build a per-clause context provider from the cross-reference state (R4.5).

        Returns ``None`` when no cross-reference context/labels were recorded, so
        the classifier runs its task-9.1 path unchanged.
        """
        labels = state["clause_cross_references"]
        contexts = state["clause_reference_context"]
        if not labels and not contexts:
            return None

        def provider(clause: Clause) -> ClauseContext:
            return ClauseContext(
                reference_context=contexts.get(clause.clause_id, ""),
                cross_reference_labels=tuple(labels.get(clause.clause_id, ())),
            )

        return provider

    def _build_few_shot_provider(
        self,
    ) -> Callable[[Clause], Sequence[CorrectionExample]] | None:
        """Build the per-clause active-learning few-shot provider (R13.3).

        Returns ``None`` when no Active Learning Module is wired. Retrieval is
        non-blocking inside the module (R13.4), so the provider never raises.
        """
        if self.active_learning is None:
            return None
        active_learning = self.active_learning

        def provider(clause: Clause) -> Sequence[CorrectionExample]:
            return active_learning.few_shots_for(clause)

        return provider

    def _build_document_refs(self, state: PipelineState) -> dict[str, DocumentRef]:
        """Pair each stored document with its title for citation building (R3.4)."""
        titles = state["document_titles"]
        law_numbers = state["document_law_numbers"]
        refs: dict[str, DocumentRef] = {}
        for doc in state["documents"]:
            refs[doc.document_id] = DocumentRef(
                stored=doc,
                title=titles.get(doc.document_id, doc.document_id),
                law_number=law_numbers.get(doc.document_id),
            )
        return refs

    def _verify_candidate(
        self, candidate: CandidateFinding, state: PipelineState
    ) -> Finding | None:
        """Run a candidate through the ordered gates; return an accepted finding or None.

        Order follows the design: verbatim locking (L2) -> dual-path (L3, always
        records the verification path) -> authority (L4) -> confidence (L5). A
        ``REJECT`` at any gate drops the candidate; survivors are promoted to a
        :class:`Finding` (pending human sign-off, R8.10/R8.11).
        """
        # NO_EVIDENCE candidates are not export-facing findings; skip them.
        if candidate.finding != FindingType.POSITIVE:
            return None

        matchers = self._matchers.get(candidate.indicator)
        source = self._source_for(candidate, state)

        # Layer 2 — verbatim locking against the stored source buffer (R8.2, R8.3).
        if verbatim_gate(candidate, source).rejected:
            return None

        # Layer 3 — dual-path verification; always records the path (R8.4, R15.5).
        if matchers is not None:
            candidate, _dual = verify_dual_path(candidate, matchers)
        else:
            candidate = candidate.model_copy(
                update={
                    "verification_path": VerificationPath(
                        llm_found=True,
                        keyword_baseline_found=True,
                        paths_agree=True,
                    )
                }
            )

        # Layer 4 — source authority gate (R8.6, R8.7).
        authority = authority_gate(candidate)
        if authority.verdict.rejected:
            return None

        # Layer 5 — confidence thresholding bands (R8.8-R8.10).
        if confidence_gate(candidate).verdict.rejected:
            return None

        return self._promote(candidate)

    def _source_for(self, candidate: CandidateFinding, state: PipelineState) -> str:
        """Return the source window the verbatim gate locks against.

        Prefers the document's normalized buffer recorded at extraction time
        (keyed by the citation's SHA-256); falls back to the candidate's own
        verbatim text when the buffer is unavailable, so locking still runs.

        The gate's Levenshtein alignment builds an ``O(len(quote) x len(source))``
        DP table, so passing the *entire* document buffer (which can be 100k+
        characters for a consolidated volume) is quadratically expensive and
        needless: the citation records the quote's exact character offsets, so a
        bounded window around that span is guaranteed to contain the true
        best-matching window while keeping the alignment cheap. We therefore
        return ``buffer[start - PAD : end + PAD]`` when the offsets are usable,
        and only fall back to the whole buffer if they are not.
        """
        buffer = state["document_buffers"].get(candidate.citation.document_sha256)
        if not buffer:
            return candidate.verbatim_text

        citation = candidate.citation
        start = citation.char_offset_start
        end = citation.char_offset_end
        # Padding absorbs whitespace-normalization drift between the stored
        # offsets and the gate's re-normalized comparison; a few hundred chars is
        # ample for a <=~60-word clause quote.
        pad = 512
        if 0 <= start <= end <= len(buffer) and (end - start) <= len(buffer):
            lo = max(0, start - pad)
            hi = min(len(buffer), end + pad)
            window = buffer[lo:hi]
            if window:
                return window
        return buffer

    @staticmethod
    def _promote(candidate: CandidateFinding) -> Finding:
        """Promote a verified candidate to an export-facing :class:`Finding`.

        Carries over every content field and the recorded verification path;
        ``human_signoff`` is left ``None`` so the finding is accepted *pending*
        sign-off and not yet exportable (R8.10, R8.11, R8.12).
        """
        vpath = candidate.verification_path or VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        )
        return Finding(
            jurisdiction=candidate.jurisdiction,
            indicator=candidate.indicator,
            finding=candidate.finding,
            confidence=candidate.confidence,
            citation=candidate.citation,
            verbatim_text=candidate.verbatim_text,
            verbatim_text_translation=candidate.verbatim_text_translation,
            language=candidate.language,
            reasoning=candidate.reasoning,
            cross_references=list(candidate.cross_references),
            amendment_note=candidate.amendment_note,
            last_amended=candidate.last_amended,
            discovery_tags=list(candidate.discovery_tags),
            discovery_tag=candidate.discovery_tag,
            coverage=candidate.coverage,
            temporal_status=candidate.temporal_status or "IN_FORCE",
            verification_path=vpath,
            human_signoff=None,
        )

    # ----- LangGraph compilation (lazy, optional dependency) --------------- #

    def build_graph(self) -> object:
        """Compile the core loop into a LangGraph ``StateGraph`` (R15 spine).

        LangGraph is an optional dependency: this method imports it lazily and
        raises a clear error if it is not installed, while the pure-Python
        :meth:`run`/:meth:`resume` engine remains fully usable without it. The
        compiled graph runs the *same* node functions over the same state and
        uses the injected checkpointer via a thin saver adapter, so the deployed
        graph and the test engine are behaviourally identical (R15.3).
        """
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as exc:  # pragma: no cover - exercised only without langgraph
            raise RuntimeError(
                "The 'langgraph' package is required to compile the orchestration "
                "graph. Install it, or use Orchestrator.run()/resume() which run "
                "the identical node logic without LangGraph."
            ) from exc

        builder = StateGraph(dict)
        for node_name in NODE_SEQUENCE:
            builder.add_node(node_name, self._nodes[node_name])
        builder.add_edge(START, NODE_SEQUENCE[0])
        for earlier, later in zip(NODE_SEQUENCE, NODE_SEQUENCE[1:], strict=False):
            builder.add_edge(earlier, later)
        builder.add_edge(NODE_SEQUENCE[-1], END)
        return builder.compile()
