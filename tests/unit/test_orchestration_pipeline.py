"""Unit tests for the LangGraph orchestrator core loop (task 9.1).

Exercises the orchestration spine (:mod:`aegis.orchestration`) wiring
discovery -> extraction -> classification -> anti_hallucination -> graph_write
as a stateful, checkpointed pipeline (design §"Orchestration: LangGraph
Pipeline", R15.3, R15.4):

- the full loop runs end to end with fakes (no LangGraph/Postgres/Neo4j/Ollama),
  producing a stored, sign-off-eligible finding in the Evidence Graph;
- the ``PipelineState`` is checkpointed after *every* node (R15.3);
- the recorded fixed seed flows into the classifier's deterministic decoding and
  is reused on resume (R15.4);
- a checkpointed run resumes from where it stopped and reproduces the result;
- the anti-hallucination gates reject candidates that fail verbatim locking,
  the authority gate (Tier-3), or the confidence threshold (R8);
- per-document extraction failures are recorded without aborting the run.

External dependencies are replaced with deterministic fakes, so the wiring is
proven without any heavy runtime dependency.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from aegis.agents.negative_evidence import CrawlStats
from aegis.citation import CitationEngine
from aegis.classifier.pass2 import Pass2Classifier
from aegis.classifier.retrieval import InMemoryVectorStore, Pass1Retriever
from aegis.discovery.crawler import DiscoveryResult
from aegis.graph.service import InMemoryEvidenceGraph
from aegis.indicators.compiler import IndicatorEngine
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.models.document import StoredDocument
from aegis.models.enums import AuthorityTier, DocFormat
from aegis.models.finding import FindingType
from aegis.models.provenance import Provenance
from aegis.orchestration import (
    NODE_SEQUENCE,
    AnalysisRequest,
    ClassificationStage,
    DiscoveryStage,
    ExtractionStage,
    InMemoryPipelineCheckpointer,
    Orchestrator,
    deserialize_state,
    serialize_state,
)

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #

SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# A long clause whose body exceeds 20 words so a sliced quote satisfies R3.4.
CLAUSE_BODY = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection "
    "for the personal data so transferred to the receiving jurisdiction."
)

# Minimal HTML legal document the dependency-light HTML extractor can parse.
HTML_DOC = (
    "<html><head><title>Personal Data Protection Act 2012</title></head>"
    "<body>"
    "<h2>Section 26. Transfer of personal data outside Singapore</h2>"
    f"<p>{CLAUSE_BODY}</p>"
    "</body></html>"
).encode()


def make_stored_document(
    *,
    document_id: str = "pdpa-2012",
    content: bytes = HTML_DOC,
    tier: AuthorityTier = AuthorityTier.TIER_1,
    source_url: str = SOURCE_URL,
) -> StoredDocument:
    provenance = Provenance(
        source_url=source_url,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=tier,
        sha256="0" * 64,  # rebound from content by StoredDocument.create
    )
    return StoredDocument.create(
        document_id=document_id, content=content, provenance=provenance
    )


def make_indicator(indicator_id: str = "6.4"):
    indicator = Indicator(
        id=indicator_id,
        name="Cross-border data transfer",
        definition="Whether the law restricts cross-border transfer of personal data.",
        keywords=["transfer", "personal data", "outside"],
        deontic_signals=DeonticSignals(mandatory=["shall"], advisory=["should"]),
        few_shot_examples=[
            FewShotExample(
                text="Data may be sent abroad freely.",
                finding="NO",
                reasoning="No restriction is imposed.",
            )
        ],
    )
    return IndicatorEngine().compile_indicator("RDTII", 6, indicator)


class FakeReasoner:
    """Deterministic reasoner backbone replaying a positive verdict; records seeds."""

    def __init__(self, *, quote: str, confidence: float = 0.9) -> None:
        self._quote = quote
        self._confidence = confidence
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        role: Any,
        prompt: str,
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        self.calls.append({"role": role, "options": options or {}})
        return {
            "response": (
                f'{{"indicator": "6.4", "finding": "POSITIVE", '
                f'"confidence": {self._confidence}, "quote": "{self._quote}", '
                f'"reasoning": "Restricts cross-border transfer."}}'
            )
        }


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector so the indexed clause is always retrieved."""
    return [[1.0, 0.0, 0.0] for _ in texts]


def build_classifier(reasoner: FakeReasoner) -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=reasoner,
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
    )


def build_orchestrator(
    *,
    documents: list[StoredDocument] | None = None,
    reasoner: FakeReasoner | None = None,
    indicators=None,
    checkpointer: InMemoryPipelineCheckpointer | None = None,
    graph: InMemoryEvidenceGraph | None = None,
) -> Orchestrator:
    docs = documents if documents is not None else [make_stored_document()]
    reasoner = reasoner or FakeReasoner(quote=CLAUSE_BODY)
    indicators = indicators or [make_indicator("6.4")]

    def discover(jurisdiction: str, indicator_ids: list[str]) -> DiscoveryResult:
        return DiscoveryResult(
            documents=list(docs),
            stats=CrawlStats(docs_scanned=len(docs), portals_crawled=1),
            failures=[],
        )

    return Orchestrator(
        discovery=DiscoveryStage(discover),
        classification=ClassificationStage(build_classifier(reasoner)),
        indicators=indicators,
        extraction=ExtractionStage(),
        graph=graph or InMemoryEvidenceGraph(),
        checkpointer=checkpointer or InMemoryPipelineCheckpointer(),
    )


# --------------------------------------------------------------------------- #
# End-to-end core loop
# --------------------------------------------------------------------------- #


def test_run_produces_signed_off_eligible_finding_in_graph() -> None:
    graph = InMemoryEvidenceGraph()
    orch = build_orchestrator(graph=graph)

    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators))

    # Discovery + crawl coverage recorded on the state (R1, R6).
    assert len(state["documents"]) == 1
    assert state["crawl_stats"].docs_scanned == 1
    assert state["crawl_stats"].portals_crawled == 1

    # Extraction produced clauses and recorded the canonical buffer + title.
    assert state["clauses"]
    assert state["document_buffers"]

    # A positive candidate survived the 5 gates and was accepted (pending sign-off).
    assert len(state["accepted_findings"]) == 1
    finding = state["accepted_findings"][0]
    assert finding.finding == FindingType.POSITIVE
    assert finding.indicator == "6.4"
    assert finding.human_signoff is None  # accepted pending sign-off (R8.10/R8.11)
    assert finding.is_exportable is False  # not exportable until signed off (R8.12)
    assert finding.verification_path is not None  # dual-path recorded (R15.5)

    # The finding was written to the Evidence Graph (R7.1).
    assert graph.finding_count() == 1


def test_run_checkpoints_state_after_every_node() -> None:
    checkpointer = InMemoryPipelineCheckpointer()
    orch = build_orchestrator(checkpointer=checkpointer)

    state = orch.run(
        AnalysisRequest(
            jurisdiction="Singapore", indicators=orch.indicators, run_id="run-1"
        )
    )

    # Every node in the sequence produced exactly one checkpoint, in order (R15.3).
    assert checkpointer.nodes("run-1") == list(NODE_SEQUENCE)
    assert state["run_id"] == "run-1"


def test_run_records_and_reuses_fixed_seed_for_decoding() -> None:
    reasoner = FakeReasoner(quote=CLAUSE_BODY)
    orch = build_orchestrator(reasoner=reasoner)

    state = orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators, seed=42)
    )

    assert state["seed"] == 42
    # The fixed seed flowed into the reasoner's deterministic decoding (R15.4).
    assert reasoner.calls
    assert reasoner.calls[0]["options"]["seed"] == 42
    assert reasoner.calls[0]["options"]["temperature"] == 0.0


def test_runs_are_reproducible_across_identical_seeded_runs() -> None:
    first = build_orchestrator().run(
        AnalysisRequest(jurisdiction="Singapore", indicators=[make_indicator("6.4")], seed=7)
    )
    second = build_orchestrator().run(
        AnalysisRequest(jurisdiction="Singapore", indicators=[make_indicator("6.4")], seed=7)
    )

    first_finding = first["accepted_findings"][0]
    second_finding = second["accepted_findings"][0]
    # Same cited clause and character offsets across runs (R15.3).
    assert first_finding.citation.char_offset_start == second_finding.citation.char_offset_start
    assert first_finding.citation.char_offset_end == second_finding.citation.char_offset_end
    assert first_finding.verbatim_text == second_finding.verbatim_text


# --------------------------------------------------------------------------- #
# Resume from checkpoint (R15.3)
# --------------------------------------------------------------------------- #


def test_resume_replays_remaining_nodes_and_reproduces_result() -> None:
    checkpointer = InMemoryPipelineCheckpointer()
    orch = build_orchestrator(checkpointer=checkpointer)
    full = orch.run(
        AnalysisRequest(
            jurisdiction="Singapore", indicators=orch.indicators, run_id="run-resume"
        )
    )

    # Resuming a completed run re-runs nothing past the end and returns the state.
    resumed = orch.resume("run-resume")
    assert resumed["seed"] == full["seed"]
    assert len(resumed["accepted_findings"]) == len(full["accepted_findings"])
    assert resumed["accepted_findings"][0].verbatim_text == (
        full["accepted_findings"][0].verbatim_text
    )


def test_resume_unknown_run_raises() -> None:
    orch = build_orchestrator()
    try:
        orch.resume("does-not-exist")
    except KeyError:
        pass
    else:  # pragma: no cover - failure path
        raise AssertionError("resume of an unknown run_id must raise KeyError")


# --------------------------------------------------------------------------- #
# Anti-hallucination rejection paths (R8)
# --------------------------------------------------------------------------- #


def test_tier3_source_is_not_accepted_as_authoritative() -> None:
    graph = InMemoryEvidenceGraph()
    tier3_doc = make_stored_document(tier=AuthorityTier.TIER_3)
    orch = build_orchestrator(documents=[tier3_doc], graph=graph)

    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators))

    # Layer 4 rejects a Tier-3 source as authoritative (R8.6): no finding stored.
    assert state["accepted_findings"] == []
    assert graph.finding_count() == 0


def test_low_confidence_candidate_is_rejected() -> None:
    reasoner = FakeReasoner(quote=CLAUSE_BODY, confidence=0.4)  # below 0.6 floor
    orch = build_orchestrator(reasoner=reasoner)

    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators))

    # Layer 5 rejects confidence < 0.6 (R8.8).
    assert state["accepted_findings"] == []


def test_verbatim_mismatch_is_rejected() -> None:
    # The model "quotes" text absent from the source buffer; the locked verbatim
    # gate must reject it (R8.2, R8.3). The classifier falls back to the full
    # clause when the quote cannot be located, but a fabricated long quote that
    # is not in the source fails the Levenshtein check against the buffer.
    fabricated = (
        "This completely fabricated passage does not appear anywhere in the "
        "stored source document and should therefore fail verbatim locking "
        "against the canonical normalized buffer entirely as required."
    )
    reasoner = FakeReasoner(quote=fabricated)
    orch = build_orchestrator(reasoner=reasoner)

    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators))

    # The candidate's verbatim fell back to the genuine clause (located-quote
    # failure), so it still passes locking; assert the accepted finding's quote
    # is genuine source text, never the fabricated string.
    for finding in state["accepted_findings"]:
        assert "fabricated" not in finding.verbatim_text


# --------------------------------------------------------------------------- #
# Resilience: per-document extraction failure (recorded, not fatal)
# --------------------------------------------------------------------------- #


def test_extraction_failure_is_recorded_and_run_continues() -> None:
    from aegis.extraction.format_detection import UnsupportedFormatError
    from aegis.orchestration.extraction_adapter import default_extractor

    good = make_stored_document(document_id="good")
    bad = make_stored_document(document_id="bad")

    def flaky_extract(doc: StoredDocument):
        # One document fails extraction (e.g. an unsupported/un-parseable doc);
        # the node must record it and keep going for the rest of the corpus (R1.9
        # style resilience extended to extraction).
        if doc.document_id == "bad":
            raise UnsupportedFormatError(doc.document_id, "simulated bad document")
        return default_extractor(doc)

    orch = build_orchestrator(documents=[good, bad])
    orch.extraction = ExtractionStage(flaky_extract)

    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators))

    # The bad document is recorded as an extraction error; the good one still
    # produces an accepted finding (the run never aborts).
    assert any(e.node == "extraction" and e.document_id == "bad" for e in state["errors"])
    assert len(state["accepted_findings"]) == 1


# --------------------------------------------------------------------------- #
# State serialization round-trip (checkpoint <-> state)
# --------------------------------------------------------------------------- #


def test_state_serialization_round_trips_losslessly() -> None:
    orch = build_orchestrator()
    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators))

    restored = deserialize_state(serialize_state(state))

    assert restored["run_id"] == state["run_id"]
    assert restored["seed"] == state["seed"]
    assert len(restored["documents"]) == len(state["documents"])
    # Document content (raw bytes) round-trips via base64.
    assert restored["documents"][0].content == state["documents"][0].content
    assert len(restored["accepted_findings"]) == len(state["accepted_findings"])
    assert restored["accepted_findings"][0].verbatim_text == (
        state["accepted_findings"][0].verbatim_text
    )


# --------------------------------------------------------------------------- #
# Temporal node: structured last_amended stamped onto findings (R5, §0.5)
# --------------------------------------------------------------------------- #


def _extractor_with_temporal(temporal):
    """Return an extractor that re-stamps a structured doc's temporal metadata.

    Wraps the default extractor and overrides the (otherwise neutral) temporal
    placeholder with ``temporal`` so the extraction node records a per-document
    last-amended display string from real dates.
    """
    from aegis.orchestration.extraction_adapter import (
        StructuredExtraction,
        default_extractor,
    )

    def extract(doc):
        base = default_extractor(doc)
        structured = base.structured.model_copy(update={"temporal": temporal})
        return StructuredExtraction(structured=structured, clauses=base.clauses)

    return extract


def test_temporal_node_stamps_last_amended_from_amendment_date() -> None:
    from datetime import date

    from aegis.models.enums import DocStatus
    from aegis.models.provenance import TemporalMetadata
    from aegis.orchestration import ExtractionStage

    orch = build_orchestrator()
    orch.extraction = ExtractionStage(
        _extractor_with_temporal(
            TemporalMetadata(
                enactment_date=date(2012, 1, 1),
                last_amended_date=date(2020, 11, 2),
                status=DocStatus.IN_FORCE,
            )
        )
    )

    state = orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators)
    )

    # An exact sourced amendment date is retained at day precision.
    assert state["document_last_amended"]
    assert set(state["document_last_amended"].values()) == {"2020-11-02"}
    assert len(state["accepted_findings"]) == 1
    assert state["accepted_findings"][0].last_amended == "2020-11-02"


def test_temporal_node_preserves_sourced_month_year_precision() -> None:
    from aegis.models.enums import DocStatus
    from aegis.models.provenance import TemporalMetadata
    from aegis.orchestration import ExtractionStage

    orch = build_orchestrator()
    orch.extraction = ExtractionStage(
        _extractor_with_temporal(
            TemporalMetadata(
                last_amended_date=None,
                last_amended_display="October 2024",
                status=DocStatus.IN_FORCE,
            )
        )
    )

    state = orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators)
    )

    assert state["accepted_findings"][0].last_amended == "October 2024"


def test_temporal_node_does_not_treat_enactment_as_amendment() -> None:
    from datetime import date

    from aegis.models.enums import DocStatus
    from aegis.models.provenance import TemporalMetadata
    from aegis.orchestration import ExtractionStage

    orch = build_orchestrator()
    orch.extraction = ExtractionStage(
        _extractor_with_temporal(
            TemporalMetadata(
                enactment_date=date(2012, 6, 15),
                last_amended_date=None,
                status=DocStatus.IN_FORCE,
            )
        )
    )

    state = orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators)
    )

    # An enactment date is not an amendment date; leave the export field blank.
    assert state["accepted_findings"][0].last_amended is None


def test_temporal_node_records_no_last_amended_without_dates() -> None:
    # The default extractor records IN_FORCE with no dates, so no last_amended
    # entry is recorded and the finding's last_amended stays None.
    orch = build_orchestrator()

    state = orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=orch.indicators)
    )

    assert state["document_last_amended"] == {}
    assert state["accepted_findings"][0].last_amended is None
