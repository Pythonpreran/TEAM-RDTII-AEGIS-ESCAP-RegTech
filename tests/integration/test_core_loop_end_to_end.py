"""Integration test for the end-to-end core discover->verify->graph loop (task 9.3).

**Validates: Requirements 15.3**

R15.3 requires that processing a corpus produces evidence-grounded findings that
cite the same source clauses and character offsets across runs. This test drives
a **single document** through the full core loop wired by the LangGraph
orchestrator (:mod:`aegis.orchestration`) —

    discovery -> extraction -> classification -> anti-hallucination -> graph_write

— with the *external* dependencies replaced by deterministic in-memory doubles,
and asserts the loop yields a **stored, sign-off-eligible finding**.

Unlike the orchestrator unit tests (which probe individual nodes and rejection
paths), this test exercises the production components wired together end to end:
the real format-detecting extractor, the real Two-Pass Classifier (Pass-1
retriever + Pass-2 reasoner), the real Citation Engine, the real 5-layer
Anti-Hallucination Framework, and the real in-memory Evidence Graph. Only the
two genuinely external boundaries are mocked:

- the **LLM reasoner** (Qwen via the Ollama backbone in production) is a
  deterministic fake replaying one chain-of-thought verdict, and
- the **discovery crawl** (the portal network/browser) is a fake returning one
  pre-stored document,

so the wiring is proven without a GPU, network, browser, or any database.

"Sign-off-eligible" means the finding survived all five anti-hallucination gates
and is accepted **pending** human sign-off: it carries no sign-off yet (so it is
not exportable), but recording a :class:`~aegis.models.finding.HumanSignoff`
makes it exportable — the export chokepoint (R8.11, R8.12, R11.4). The test
asserts both halves of that contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest

from aegis.agents.negative_evidence import CrawlStats
from aegis.citation import CitationEngine
from aegis.classifier.pass2 import Pass2Classifier
from aegis.classifier.retrieval import InMemoryVectorStore, Pass1Retriever
from aegis.graph.service import InMemoryEvidenceGraph, make_finding_id
from aegis.indicators.compiler import IndicatorEngine
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.models.document import StoredDocument
from aegis.models.enums import AuthorityTier, DocFormat
from aegis.models.finding import FindingType, HumanSignoff
from aegis.models.provenance import Provenance
from aegis.orchestration import (
    NODE_SEQUENCE,
    AnalysisRequest,
    ClassificationStage,
    DiscoveryStage,
    ExtractionStage,
    InMemoryPipelineCheckpointer,
    Orchestrator,
)

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Recorded single-document fixture
# --------------------------------------------------------------------------- #

SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# A clause body longer than 20 words so a verbatim slice satisfies R3.4.
CLAUSE_BODY = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection "
    "for the personal data so transferred to the receiving jurisdiction."
)

# A minimal HTML legal document the dependency-light HTML extractor parses with
# only the standard library (no Docling/Surya needed for this integration run).
HTML_DOC = (
    "<html><head><title>Personal Data Protection Act 2012</title></head>"
    "<body>"
    "<h2>Section 26. Transfer of personal data outside Singapore</h2>"
    f"<p>{CLAUSE_BODY}</p>"
    "</body></html>"
).encode()


def make_stored_document() -> StoredDocument:
    """A single Tier-1 HTML document, content-addressed by the model on create."""
    provenance = Provenance(
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,  # rebound from content by StoredDocument.create
    )
    return StoredDocument.create(
        document_id="pdpa-2012", content=HTML_DOC, provenance=provenance
    )


def make_indicator(indicator_id: str = "6.4"):
    """Compile one RDTII indicator (6.4: cross-border data transfer)."""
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


# --------------------------------------------------------------------------- #
# Mocked external boundaries (LLM reasoner + discovery crawl)
# --------------------------------------------------------------------------- #


class FakeReasoner:
    """Deterministic stand-in for the Qwen reasoner backbone (mocked LLM).

    Replays a single positive chain-of-thought verdict in the strict JSON shape
    the Pass-2 parser expects, and records the decoding ``options`` of every call
    so the test can confirm the fixed seed reached the LLM boundary (R15.4).
    """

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


@dataclass(frozen=True)
class FakeDiscoveryResult:
    """The minimal shape the discovery node reads (documents/stats/failures)."""

    documents: list[StoredDocument]
    stats: CrawlStats
    failures: list[object] = field(default_factory=list)


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Deterministic stand-in for BGE-M3: every text maps to the same vector.

    This guarantees the indexed clause is always retrieved by Pass-1 so the
    integration run is fully deterministic without the real embedding model.
    """
    return [[1.0, 0.0, 0.0] for _ in texts]


def build_orchestrator(
    *,
    reasoner: FakeReasoner,
    indicators,
    graph: InMemoryEvidenceGraph,
    checkpointer: InMemoryPipelineCheckpointer,
) -> Orchestrator:
    """Wire the real components with only the LLM and the crawl mocked."""
    docs = [make_stored_document()]

    def discover(jurisdiction: str, indicator_ids: list[str]) -> FakeDiscoveryResult:
        return FakeDiscoveryResult(
            documents=list(docs),
            stats=CrawlStats(docs_scanned=len(docs), portals_crawled=1),
        )

    classifier = Pass2Classifier(
        reasoner=reasoner,
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
    )

    return Orchestrator(
        discovery=DiscoveryStage(discover),
        classification=ClassificationStage(classifier),
        indicators=indicators,
        extraction=ExtractionStage(),  # real format-detecting extractor
        graph=graph,
        checkpointer=checkpointer,
    )


# --------------------------------------------------------------------------- #
# End-to-end core loop
# --------------------------------------------------------------------------- #


def test_core_loop_yields_stored_signoff_eligible_finding() -> None:
    """One document run through discover->verify->graph yields a stored finding.

    The finding is accepted pending sign-off (sign-off-eligible) and is written
    to the Evidence Graph fully traceable to its source clause (R15.3, R7.1).
    """
    graph = InMemoryEvidenceGraph()
    checkpointer = InMemoryPipelineCheckpointer()
    reasoner = FakeReasoner(quote=CLAUSE_BODY)
    indicators = [make_indicator("6.4")]

    orch = build_orchestrator(
        reasoner=reasoner,
        indicators=indicators,
        graph=graph,
        checkpointer=checkpointer,
    )

    state = orch.run(
        AnalysisRequest(
            jurisdiction="Singapore",
            indicators=indicators,
            seed=42,
            run_id="core-loop-e2e",
        )
    )

    # --- discovery + extraction wired through the loop --------------------- #
    assert len(state["documents"]) == 1
    assert state["crawl_stats"].docs_scanned == 1
    assert state["clauses"], "extraction produced no clauses"
    assert state["document_buffers"], "canonical buffer not recorded for verbatim lock"
    assert state["errors"] == []

    # --- exactly one positive finding survived the 5 gates ----------------- #
    assert len(state["accepted_findings"]) == 1
    finding = state["accepted_findings"][0]
    assert finding.finding == FindingType.POSITIVE
    assert finding.indicator == "6.4"
    assert finding.jurisdiction == "Singapore"

    # The verbatim quote is an exact slice of the source (>=20 words, R3.4) and
    # the citation offsets bound that slice (R15.1).
    assert finding.verbatim_text in CLAUSE_BODY
    assert len(finding.verbatim_text.split()) >= 20
    assert finding.confidence >= 0.6  # cleared the Layer-5 floor (R8.8)

    # Dual-path verification recorded for the finding (R15.5).
    assert finding.verification_path is not None

    # --- the finding is SIGN-OFF-ELIGIBLE, not yet exportable -------------- #
    assert finding.human_signoff is None      # accepted pending sign-off (R8.10)
    assert finding.is_exportable is False      # blocked from export until sign-off (R8.12)

    # --- the finding is stored in the Evidence Graph, fully traceable ------ #
    assert graph.finding_count() == 1
    node_id = make_finding_id(finding)
    detail = graph.get_node(node_id)
    assert detail.finding_type == FindingType.POSITIVE
    assert detail.source_url == SOURCE_URL
    assert detail.provenance.indicator == "6.4"
    assert detail.provenance.jurisdiction == "Singapore"
    assert detail.provenance.source_url == SOURCE_URL

    # --- state checkpointed after every node (R15.3) ----------------------- #
    assert checkpointer.nodes("core-loop-e2e") == list(NODE_SEQUENCE)

    # --- the fixed seed reached the LLM decoding boundary (R15.4) ---------- #
    assert reasoner.calls
    assert reasoner.calls[0]["options"]["seed"] == 42
    assert reasoner.calls[0]["options"]["temperature"] == 0.0


def test_recording_signoff_makes_the_stored_finding_exportable() -> None:
    """Signing off the eligible finding flips it to exportable (R8.11, R8.12, R11.4).

    This confirms the finding produced by the core loop is genuinely *eligible*
    for sign-off: applying a :class:`HumanSignoff` is the single chokepoint that
    makes it exportable, and the change is reflected in the re-upserted graph node.
    """
    graph = InMemoryEvidenceGraph()
    reasoner = FakeReasoner(quote=CLAUSE_BODY)
    indicators = [make_indicator("6.4")]

    orch = build_orchestrator(
        reasoner=reasoner,
        indicators=indicators,
        graph=graph,
        checkpointer=InMemoryPipelineCheckpointer(),
    )
    state = orch.run(AnalysisRequest(jurisdiction="Singapore", indicators=indicators))

    finding = state["accepted_findings"][0]
    assert finding.is_exportable is False  # eligible, but not yet signed off

    # A reviewer signs off — the export chokepoint (R8.11/R8.12).
    signed = finding.model_copy(
        update={
            "human_signoff": HumanSignoff(
                reviewer_id="reviewer-1",
                decision="APPROVE",
                timestamp=datetime(2026, 6, 16, 9, 0, tzinfo=UTC),
            )
        }
    )
    assert signed.is_exportable is True

    # Re-upserting the signed-off finding reflects the sign-off on the graph node.
    node_id = graph.upsert_finding(signed)
    props = graph.node_props(node_id)
    assert props is not None
    assert props["human_signoff_reviewer"] == "reviewer-1"
    assert props["human_signoff_decision"] == "APPROVE"
