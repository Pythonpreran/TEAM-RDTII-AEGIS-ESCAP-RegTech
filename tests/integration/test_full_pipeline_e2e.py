"""End-to-end integration test for the full RDTII-AEGIS pipeline (task 19.2).

**Validates: Requirements 7.3, 11.1**

This test drives the *whole* wired pipeline — the task-19.1 orchestrator with
every agent connected (Discovery → Extraction → Cross-Reference → Classification
→ Anti-Hallucination → Temporal → Graph-write → Negative-Evidence, with Active
Learning feeding per-clause few-shots into classification) — for **two
jurisdictions, Singapore and India**, and then exercises the human sign-off and
export steps that complete the ``discover → … → sign-off → export`` loop.

Every heavy external dependency is replaced by a deterministic in-memory double,
exactly as the design prescribes ("external dependencies … are mocked in
property tests and exercised in integration tests"):

- **Discovery** is a fake crawl returning a recorded :class:`StoredDocument` per
  jurisdiction (no Playwright/registry/network).
- **The reasoning backbone** is a scripted reasoner that returns a deterministic
  strict-JSON verdict — ``POSITIVE`` for the cross-border-transfer indicator and
  ``NO_EVIDENCE`` otherwise — so no Ollama/Qwen model is needed.
- **BGE-M3 embeddings** are a constant fake embedder so every clause is retrieved
  for every indicator (no GPU/Qdrant).
- **The Evidence Graph** is the in-memory implementation (no Neo4j), **shared**
  across both jurisdiction runs so the comparative cross-country query (R7.3) has
  both economies' findings to compare.
- **The external known-legislation reference** (Negative-Evidence cross-check)
  and the **correction store** (Active Learning) are their in-memory doubles.

The test asserts the two end-to-end guarantees the task calls out:

- **R11.1 — exportable findings are produced.** Each jurisdiction yields an
  accepted, signed-off-*eligible* finding that is *not* exportable until a human
  signs off (the R8.12/R11.4 gate), and once signed off the Export Engine emits
  per-indicator JSON / CSV carrying the verbatim quote and exact citation for
  both economies.
- **R7.3 — comparative query.** The shared Evidence Graph answers a single-
  indicator, multi-jurisdiction comparative query with the matching finding for
  *each* of Singapore and India.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from aegis.agents import (
    CrossReferenceAgent,
    InMemoryExternalReference,
    InMemoryProvisionResolver,
    NegativeEvidenceAgent,
    NegativeEvidenceOutcome,
    TemporalAgent,
)
from aegis.citation import CitationEngine
from aegis.classifier.pass2 import Pass2Classifier
from aegis.classifier.retrieval import InMemoryVectorStore, Pass1Retriever
from aegis.discovery.crawler import DiscoveryResult
from aegis.export import ExportEngine
from aegis.graph.service import EdgeType, InMemoryEvidenceGraph
from aegis.indicators.compiler import CompiledIndicator, IndicatorEngine
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.learning import ActiveLearningModule, InMemoryCorrectionRepository
from aegis.models import (
    AuthorityTier,
    DocFormat,
    FindingType,
    HumanSignoff,
    Provenance,
    StoredDocument,
)
from aegis.orchestration import (
    ActiveLearningStage,
    AnalysisRequest,
    ClassificationStage,
    CrossReferenceStage,
    DiscoveryStage,
    ExtractionStage,
    NegativeEvidenceStage,
    Orchestrator,
    TemporalStage,
)

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Indicators under analysis
# --------------------------------------------------------------------------- #

# 6.4 is the indicator the documents carry evidence for (cross-border transfer);
# 6.2 (data localisation) has no supporting clause in either corpus, so it drives
# the Negative-Evidence Agent. Both run the identical two-pass path (R3.9).
POSITIVE_INDICATOR = "6.4"
ABSENT_INDICATOR = "6.2"

# A shared inter-law citation both clauses make, registered in the resolver so
# the Cross-Reference Agent resolves it, links a `references` edge (R4.3), and
# injects the resolved text into the classifier context (R4.5).
REFERENCED_ACT = "Personal Data Protection Act"
REFERENCED_SECTION = "3"
REFERENCED_LABEL = "section 3 of Personal Data Protection Act"


def _make_indicator(
    indicator_id: str, name: str, definition: str, keywords: list[str]
) -> CompiledIndicator:
    indicator = Indicator(
        id=indicator_id,
        name=name,
        definition=definition,
        keywords=keywords,
        deontic_signals=DeonticSignals(mandatory=["shall"], advisory=["may"]),
        few_shot_examples=[
            FewShotExample(
                text="Data may be sent abroad without restriction.",
                finding="NO",
                reasoning="No restriction is imposed.",
            )
        ],
    )
    return IndicatorEngine().compile_indicator("RDTII", 6, indicator)


def build_indicators() -> list[CompiledIndicator]:
    """The two compiled indicators every jurisdiction run is analysed against."""
    return [
        _make_indicator(
            POSITIVE_INDICATOR,
            "Cross-border data transfer",
            "Whether the law restricts cross-border transfer of personal data.",
            ["transfer", "personal data", "outside", "country"],
        ),
        _make_indicator(
            ABSENT_INDICATOR,
            "Data localisation",
            "Whether the law mandates that personal data be stored within the country.",
            ["data localisation", "stored within", "localisation"],
        ),
    ]


# --------------------------------------------------------------------------- #
# Recorded per-jurisdiction document fixtures (mocked discovery)
# --------------------------------------------------------------------------- #

# Each body is a single >=20-word legal clause whose verbatim quote can pass the
# Layer-2 20-word/Levenshtein gate, and each embeds the shared inter-law citation
# so the Cross-Reference Agent has real work to do.
SINGAPORE_BODY = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    f"prescribed under Section {REFERENCED_SECTION} of the {REFERENCED_ACT} to "
    "ensure a comparable standard of protection for the transferred personal data."
)

INDIA_BODY = (
    "A Data Fiduciary may transfer personal data to a country or territory "
    "outside the territory of India only in accordance with the conditions "
    f"specified under Section {REFERENCED_SECTION} of the {REFERENCED_ACT} for "
    "ensuring an adequate standard of protection for such transferred personal data."
)


def _html(title: str, heading: str, body: str) -> bytes:
    return (
        f"<html><head><title>{title}</title></head>"
        "<body>"
        f"<h2>{heading}</h2>"
        f"<p>{body}</p>"
        "</body></html>"
    ).encode("utf-8")


def _stored_document(
    *,
    document_id: str,
    jurisdiction: str,
    source_url: str,
    content: bytes,
    tier: AuthorityTier = AuthorityTier.TIER_1,
) -> StoredDocument:
    provenance = Provenance(
        source_url=source_url,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction=jurisdiction,
        authority_tier=tier,
        sha256="0" * 64,  # rebound from content by StoredDocument.create
    )
    return StoredDocument.create(
        document_id=document_id, content=content, provenance=provenance
    )


def documents_by_jurisdiction() -> dict[str, list[StoredDocument]]:
    """One recorded Tier-1 statute per jurisdiction (Singapore + India)."""
    return {
        "Singapore": [
            _stored_document(
                document_id="sg-pdpa-2012",
                jurisdiction="Singapore",
                source_url="https://sso.agc.gov.sg/Act/PDPA2012",
                content=_html(
                    "Personal Data Protection Act 2012",
                    "Section 26. Transfer of personal data outside Singapore",
                    SINGAPORE_BODY,
                ),
            )
        ],
        "India": [
            _stored_document(
                document_id="in-dpdpa-2023",
                jurisdiction="India",
                source_url="https://www.meity.gov.in/Act/DPDPA2023",
                content=_html(
                    "Digital Personal Data Protection Act 2023",
                    "Section 16. Transfer of personal data outside India",
                    INDIA_BODY,
                ),
            )
        ],
    }


# --------------------------------------------------------------------------- #
# Deterministic doubles for the heavy dependencies
# --------------------------------------------------------------------------- #


def _const_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Constant BGE-M3 stand-in: every text maps to the same vector.

    With identical vectors every indexed clause is retrieved for every indicator
    query (cosine == 1.0), so Pass-1 never hides a clause from Pass-2.
    """
    return [[1.0, 0.0, 0.0] for _ in texts]


class _ObjectEmbedder:
    """Single-vector embedder satisfying the Active Learning ``Embedder`` protocol."""

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


# The reasoner sees the rendered classification prompt; these locate the
# indicator under evaluation and the passage inside it deterministically.
_INDICATOR_RE = re.compile(r"against indicator (.+?)\.\nPASSAGE:")


def _indicator_from_prompt(prompt: str) -> str:
    match = _INDICATOR_RE.search(prompt)
    assert match is not None, "prompt did not carry the indicator under evaluation"
    return match.group(1)


def _passage_from_prompt(prompt: str) -> str:
    after = prompt.split("PASSAGE:\n", 1)[1]
    passage = after.split("\n\nRespond with strict JSON", 1)[0]
    # The classifier may append resolved cross-reference context after a blank
    # line (R4.5); the original clause body is the part before it.
    return passage.split("\n\n", 1)[0].strip()


class ScriptedReasoner:
    """Deterministic reasoning backbone replacing Qwen via Ollama.

    Returns a ``POSITIVE`` strict-JSON verdict for :data:`POSITIVE_INDICATOR`,
    quoting the passage verbatim (so Layer-2 verbatim locking passes), and a
    ``NO_EVIDENCE`` verdict for every other indicator. Records the decoding
    options it was called with so determinism (fixed seed/temperature) is
    observable.
    """

    def __init__(self, *, confidence: float = 0.95) -> None:
        self._confidence = confidence
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        role: object,
        prompt: str,
        *,
        options: dict[str, object] | None = None,
        **_: object,
    ) -> dict[str, str]:
        self.calls.append({"role": role, "options": options or {}})
        indicator = _indicator_from_prompt(prompt)
        passage = _passage_from_prompt(prompt)
        if indicator == POSITIVE_INDICATOR and passage:
            verdict = {
                "indicator": indicator,
                "finding": "POSITIVE",
                "confidence": self._confidence,
                "quote": passage,
                "reasoning": "The provision restricts cross-border transfer of personal data.",
            }
        else:
            verdict = {
                "indicator": indicator,
                "finding": "NO_EVIDENCE",
                "confidence": 0.0,
            }
        return {"response": json.dumps(verdict)}


# --------------------------------------------------------------------------- #
# Full-pipeline wiring (all agents connected) — one run per jurisdiction
# --------------------------------------------------------------------------- #


def _build_classifier(reasoner: ScriptedReasoner) -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=reasoner,
        retriever=Pass1Retriever(embedder=_const_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
    )


def _build_full_orchestrator(
    *,
    docs_by_juris: dict[str, list[StoredDocument]],
    indicators: list[CompiledIndicator],
    reasoner: ScriptedReasoner,
    graph: InMemoryEvidenceGraph,
    external_reference: InMemoryExternalReference,
    resolver: InMemoryProvisionResolver,
    active_learning: ActiveLearningModule,
) -> Orchestrator:
    """Wire the task-19.1 full pipeline (every agent connected) for one analysis run.

    A fresh classifier/retriever is built per run so the two jurisdictions never
    cross-contaminate Pass-1's clause index, while the Evidence Graph, external
    reference, resolver, and correction store are shared infrastructure (mirroring
    independent analyses writing into one persistent graph).
    """

    def discover(jurisdiction: str, _indicator_ids: list[str]) -> DiscoveryResult:
        docs = list(docs_by_juris.get(jurisdiction, []))
        from aegis.agents import CrawlStats  # local import keeps the header lean

        return DiscoveryResult(
            documents=docs,
            stats=CrawlStats(docs_scanned=len(docs), portals_crawled=1),
            failures=[],
        )

    return Orchestrator(
        discovery=DiscoveryStage(discover),
        classification=ClassificationStage(_build_classifier(reasoner)),
        indicators=indicators,
        extraction=ExtractionStage(),
        graph=graph,
        cross_reference=CrossReferenceStage(CrossReferenceAgent(graph, resolver)),
        temporal=TemporalStage(TemporalAgent(graph)),
        negative_evidence=NegativeEvidenceStage(NegativeEvidenceAgent(external_reference)),
        active_learning=ActiveLearningStage(active_learning),
    )


def _run_two_jurisdictions():
    """Run Singapore + India through the full loop, returning the shared artifacts.

    Returns ``(graph, states, external_reference, reasoner)`` where ``states`` maps
    each jurisdiction to its final :class:`PipelineState`.
    """
    indicators = build_indicators()
    reasoner = ScriptedReasoner()
    graph = InMemoryEvidenceGraph()
    external_reference = InMemoryExternalReference()  # confirms absence for any pair
    docs = documents_by_jurisdiction()

    # Register the shared referenced provision so cross-references resolve (R4.2).
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title=REFERENCED_ACT,
        unit="section",
        identifier=REFERENCED_SECTION,
        node_id="ext-pdpa-s3",
        context_text="Personal data means data about an identifiable individual.",
    )

    active_learning = ActiveLearningModule(
        InMemoryCorrectionRepository(), _ObjectEmbedder()
    )

    states = {}
    for jurisdiction in ("Singapore", "India"):
        orch = _build_full_orchestrator(
            docs_by_juris=docs,
            indicators=indicators,
            reasoner=reasoner,
            graph=graph,
            external_reference=external_reference,
            resolver=resolver,
            active_learning=active_learning,
        )
        states[jurisdiction] = orch.run(
            AnalysisRequest(jurisdiction=jurisdiction, indicators=indicators, seed=7)
        )
    return graph, states, external_reference, reasoner


def _sign_off(finding, *, reviewer_id: str = "reviewer-1"):
    """Attach a recorded human sign-off, the gate that makes a finding exportable."""
    return finding.model_copy(
        update={
            "human_signoff": HumanSignoff(
                reviewer_id=reviewer_id,
                decision="APPROVE",
                timestamp=datetime(2026, 6, 16, 9, 0, tzinfo=UTC),
            )
        }
    )


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_full_pipeline_two_jurisdictions_produces_signed_off_exportable_findings() -> None:
    """Both jurisdictions run end to end and yield signed-off, exportable findings (R11.1)."""
    graph, states, _external, reasoner = _run_two_jurisdictions()

    accepted = []
    for jurisdiction in ("Singapore", "India"):
        state = states[jurisdiction]

        # Discovery + crawl coverage recorded (R1, R6) and extraction produced
        # the canonical buffer the verbatim gate locks against (R2).
        assert state["crawl_stats"].docs_scanned == 1
        assert state["crawl_stats"].portals_crawled == 1
        assert state["clauses"]
        assert state["document_buffers"]

        # The Cross-Reference Agent resolved the inter-law citation, recorded its
        # label for display (R4.3), and made resolved text available (R4.5).
        labels = {
            label
            for clause_labels in state["clause_cross_references"].values()
            for label in clause_labels
        }
        assert REFERENCED_LABEL in labels

        # Exactly one positive finding survived the 5 anti-hallucination layers,
        # accepted *pending* sign-off and therefore not yet exportable (R8.12).
        positives = [
            f for f in state["accepted_findings"] if f.finding == FindingType.POSITIVE
        ]
        assert len(positives) == 1
        finding = positives[0]
        assert finding.jurisdiction == jurisdiction
        assert finding.indicator == POSITIVE_INDICATOR
        assert finding.temporal_status == "IN_FORCE"  # Temporal Agent stamped status (R5)
        assert finding.verification_path is not None  # dual-path recorded (R15.5)
        assert len(finding.verbatim_text.split()) >= 20  # locked >=20-word quote (R3.4)
        assert finding.human_signoff is None
        assert finding.is_exportable is False  # blocked from export pre-sign-off (R11.4)

        # The unmatched indicator drove the Negative-Evidence Agent to a confirmed
        # absence, cross-checked against the (mocked) external reference (R6).
        neg = state["negative_evidence"]
        assert len(neg) == 1
        assert neg[0].indicator == ABSENT_INDICATOR
        assert neg[0].outcome is NegativeEvidenceOutcome.NO_EVIDENCE_FOUND
        assert neg[0].positive_for_absence is True

        accepted.append(finding)

    # The fixed seed flowed into deterministic decoding on every reasoner call.
    assert reasoner.calls
    assert all(call["options"].get("seed") == 7 for call in reasoner.calls)
    assert all(call["options"].get("temperature") == 0.0 for call in reasoner.calls)

    # Both accepted findings were written to the shared Evidence Graph (R7.1).
    assert graph.finding_count() == 2

    # ---- Human sign-off completes the loop, then export is produced (R11.1) ---- #

    # Before sign-off the Export Engine emits nothing (the R11.4 sign-off gate).
    export_engine = ExportEngine(model_version="e2e-test")
    assert export_engine.export_json(accepted)["finding_count"] == 0

    signed = [_sign_off(f) for f in accepted]
    assert all(f.is_exportable for f in signed)

    # Per-indicator JSON carries both economies' findings under indicator 6.4,
    # each conforming to the citation schema (round-trips back to a Finding).
    payload = export_engine.export_json(signed)
    assert payload["finding_count"] == 2
    assert set(payload["indicators"]) == {POSITIVE_INDICATOR}
    bucket = payload["indicators"][POSITIVE_INDICATOR]
    assert bucket["finding_count"] == 2
    exported_jurisdictions = {f["jurisdiction"] for f in bucket["findings"]}
    assert exported_jurisdictions == {"Singapore", "India"}

    # Every exported finding carries its verbatim quote and exact citation (R11.3).
    for entry in bucket["findings"]:
        assert entry["verbatim_text"]
        citation = entry["citation"]
        assert citation["source_url"]
        assert citation["char_offset_end"] >= citation["char_offset_start"]

    # CSV export is non-empty and surfaces both jurisdictions with their snippets.
    csv_text = export_engine.export_csv(signed).decode("utf-8-sig")
    assert "Singapore" in csv_text
    assert "India" in csv_text
    assert "outside Singapore" in csv_text
    assert "outside the territory of India" in csv_text


def test_full_pipeline_supports_comparative_query_across_jurisdictions() -> None:
    """The shared Evidence Graph answers a single-indicator multi-jurisdiction query (R7.3)."""
    graph, _states, _external, _reasoner = _run_two_jurisdictions()

    result = graph.compare(POSITIVE_INDICATOR, ["Singapore", "India"])

    # Not an error result, and one matching finding is returned per jurisdiction,
    # read only from the graph (R7.3) — never a substituted non-graph source.
    assert result.is_error is False
    assert result.indicator == POSITIVE_INDICATOR
    per_jurisdiction = {jf.jurisdiction: jf for jf in result.results}
    assert set(per_jurisdiction) == {"Singapore", "India"}
    for jurisdiction, jf in per_jurisdiction.items():
        assert len(jf.findings) == 1
        node = jf.findings[0]
        assert node.finding_type is FindingType.POSITIVE
        assert node.provenance.jurisdiction == jurisdiction
        assert node.text  # the stored verbatim evidence travels with the node

    # A jurisdiction with no stored finding yields an empty result set, never a
    # fabricated substitute (R7.4).
    empty = graph.compare(POSITIVE_INDICATOR, ["Atlantis"])
    assert empty.results == []


def test_full_pipeline_records_reference_edges_in_graph() -> None:
    """The Cross-Reference Agent linked resolved citations as `references` edges (R4.3)."""
    graph, _states, _external, _reasoner = _run_two_jurisdictions()

    reference_edges = [
        edge for edge in graph.edges() if edge[2] is EdgeType.REFERENCES
    ]
    # One resolved inter-law citation per jurisdiction clause.
    assert len(reference_edges) == 2
    assert all(dst == "ext-pdpa-s3" for _src, dst, _edge in reference_edges)
