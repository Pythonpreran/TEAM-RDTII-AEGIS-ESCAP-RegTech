"""Property test for cross-run reproducibility of the pipeline (task 9.2).

Feature: rdtii-aegis, Property 42

Property 42: Reproducibility across runs.
*For any* corpus and indicator configuration, two pipeline runs with the same
fixed seed and deterministic decoding produce Findings citing identical source
clauses and identical character offsets.

**Validates: Requirements 15.3, 15.4**

R15.3: "WHEN the same corpus and the same indicator configuration are processed,
THE AEGIS SHALL produce findings that cite the same source clauses and character
offsets across runs."
R15.4: "WHERE an underlying extraction or model component introduces
non-determinism, THE AEGIS SHALL apply fixed random seeds and deterministic
decoding settings so that character offsets and cited clauses remain stable
across runs of the same corpus."

Strategy
--------
The LangGraph orchestrator's pure-Python execution engine
(:meth:`aegis.orchestration.Orchestrator.run`) is exercised end to end over a
generated corpus of HTML legal documents, twice, with the *same* fixed seed and
fully deterministic, dependency-free fakes (no Ollama / Qdrant / Neo4j /
PostgreSQL / LangGraph):

- ``_unit_embedder`` maps every text to the same vector, so Pass-1 retrieval is
  driven purely by the classifier's stable ``(score, clause_id)`` tie-breaking
  rather than by floating-point embedding noise — isolating the determinism the
  property is about (R15.3).
- ``FakeReasoner`` replays a strict-JSON ``POSITIVE`` verdict whose ``quote`` is
  an exact contiguous slice of the clause body, so a real verbatim span is
  located-and-sliced from the source buffer and survives Layer 2 locking.
- The corpus generator builds one or more HTML acts, each with one or more
  sections whose bodies exceed 20 words (so a sliced quote satisfies the
  >=20-word verbatim rule, R3.4) and whose keywords let the dual-path keyword
  baseline agree with the LLM.

Two complementary properties are checked:

1. **Run reproducibility** — two runs over the *same* corpus + indicators + seed
   produce the identical ordered sequence of accepted findings: same cited
   ``clause_id``s, same citation character offsets, same verbatim text. This is
   the literal statement of Property 42 (R15.3).
2. **Determinism is seed-driven** — the fixed seed flows into the reasoner's
   deterministic decoding on every call (``temperature=0``, ``seed=<seed>``),
   which is the mechanism R15.4 mandates for stabilizing otherwise
   non-deterministic components.

Because the fakes are deterministic, any cross-run difference could come only
from non-deterministic *ordering* or *offset* computation inside the pipeline —
exactly what the property is designed to catch.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
from aegis.models.finding import Finding, FindingType
from aegis.models.provenance import Provenance
from aegis.orchestration import (
    AnalysisRequest,
    ClassificationStage,
    DiscoveryStage,
    ExtractionStage,
    InMemoryPipelineCheckpointer,
    Orchestrator,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# A pool of legal-clause "sentences" whose joined bodies comfortably exceed the
# 20-word verbatim minimum (R3.4) and contain the indicator keywords below so the
# dual-path keyword baseline agrees with the LLM (R8.4).
_SENTENCE_POOL = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act.",
    "Every data controller shall ensure that personal data transferred outside "
    "the jurisdiction receives a comparable standard of protection to that "
    "afforded under this Act.",
    "A person shall not disclose personal data to a recipient outside the "
    "territory unless the prescribed conditions for cross border transfer of "
    "personal data are satisfied in full.",
    "The Commission shall by regulation prescribe the requirements that an "
    "organisation must satisfy before it may transfer personal data to a place "
    "outside the jurisdiction.",
)

# Indicator keywords / deontic signals shared by the generated documents so the
# keyword baseline can confirm the LLM's positive verdict.
_KEYWORDS = ["transfer", "personal data", "outside"]
_MANDATORY = ["shall", "must"]


# --------------------------------------------------------------------------- #
# Deterministic fakes (no Ollama / Qdrant / Neo4j / Postgres / LangGraph)
# --------------------------------------------------------------------------- #


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector so retrieval order is fully determined."""
    return [[1.0, 0.0, 0.0] for _ in texts]


class FakeReasoner:
    """Deterministic reasoner that quotes the longest sentence of the clause.

    The replayed verdict's ``quote`` is an exact contiguous slice of the clause
    text (its first sentence), so the classifier locates and re-slices a genuine
    verbatim span from the source buffer. Decoding options are recorded so the
    test can assert the fixed seed reached the model on every call (R15.4).
    """

    def __init__(self, *, confidence: float = 0.9) -> None:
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
        self.calls.append({"role": role, "options": dict(options or {})})
        # Quote the clause's first sentence: the prompt embeds the clause text,
        # and the first sentence is itself a >=20-word contiguous source slice.
        quote = _first_sentence_in_prompt(prompt)
        return {
            "response": json.dumps(
                {
                    "finding": "POSITIVE",
                    "confidence": self._confidence,
                    "quote": quote,
                    "reasoning": "Restricts cross-border transfer of personal data.",
                }
            )
        }


def _first_sentence_in_prompt(prompt: str) -> str:
    """Return a long sentence from the prompt to use as the verbatim quote.

    The compiled indicator prompt embeds the clause text. We pick the longest
    sentence-like run (split on the period that ends each pooled sentence) so the
    quote is a genuine, >=20-word contiguous slice of the clause regardless of
    which generated body it came from.
    """
    candidates = [seg.strip() for seg in prompt.split(".") if seg.strip()]
    # Re-attach the period so the quote matches the source slice exactly.
    best = max(candidates, key=lambda s: len(s.split()))
    return f"{best}."


# --------------------------------------------------------------------------- #
# Corpus + indicator builders
# --------------------------------------------------------------------------- #


def _build_html_act(*, title: str, sections: list[tuple[str, str]]) -> bytes:
    """Render a minimal HTML legal act the dependency-light extractor can parse.

    ``sections`` is a list of ``(heading, body)`` pairs; each becomes an ``<h2>``
    section header followed by a ``<p>`` clause body.
    """
    parts = [f"<html><head><title>{title}</title></head><body>"]
    for heading, body in sections:
        parts.append(f"<h2>{heading}</h2><p>{body}</p>")
    parts.append("</body></html>")
    return "".join(parts).encode()


def _make_stored_document(
    *, document_id: str, content: bytes, tier: AuthorityTier
) -> StoredDocument:
    provenance = Provenance(
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=tier,
        sha256="0" * 64,  # rebound from content by StoredDocument.create
    )
    return StoredDocument.create(
        document_id=document_id, content=content, provenance=provenance
    )


def _make_indicator(indicator_id: str):
    pillar = int(indicator_id.split(".")[0])
    indicator = Indicator(
        id=indicator_id,
        name="Cross-border data transfer",
        definition="Whether the law restricts cross-border transfer of personal data.",
        keywords=list(_KEYWORDS),
        deontic_signals=DeonticSignals(mandatory=list(_MANDATORY), advisory=["should"]),
        few_shot_examples=[
            FewShotExample(
                text="Data may be sent abroad freely.",
                finding="NO",
                reasoning="No restriction is imposed.",
            )
        ],
    )
    return IndicatorEngine().compile_indicator("RDTII", pillar, indicator)


def _build_classifier(reasoner: FakeReasoner) -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=reasoner,
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
    )


def _build_orchestrator(
    documents: list[StoredDocument], indicators
) -> tuple[Orchestrator, FakeReasoner]:
    """A fresh orchestrator + reasoner over ``documents`` (no shared mutable state)."""
    reasoner = FakeReasoner()

    def discover(jurisdiction: str, indicator_ids: list[str]) -> DiscoveryResult:
        return DiscoveryResult(
            documents=list(documents),
            stats=CrawlStats(docs_scanned=len(documents), portals_crawled=1),
            failures=[],
        )

    orch = Orchestrator(
        discovery=DiscoveryStage(discover),
        classification=ClassificationStage(_build_classifier(reasoner)),
        indicators=indicators,
        extraction=ExtractionStage(),
        graph=InMemoryEvidenceGraph(),
        checkpointer=InMemoryPipelineCheckpointer(),
    )
    return orch, reasoner


def _finding_fingerprint(finding: Finding) -> dict[str, Any]:
    """The reproducibility-relevant projection of a finding (R15.3).

    Captures exactly what Property 42 requires to be stable across runs: the
    cited clause's character offsets and the verbatim source slice, plus the
    indicator/jurisdiction the finding is attributed to. The citation's SHA-256
    binds the offsets to a specific source document, so equal fingerprints mean
    the same clause was cited at the same offsets.
    """
    return {
        "indicator": finding.indicator,
        "jurisdiction": finding.jurisdiction,
        "document_sha256": finding.citation.document_sha256,
        "char_offset_start": finding.citation.char_offset_start,
        "char_offset_end": finding.citation.char_offset_end,
        "verbatim_text": finding.verbatim_text,
    }


# --------------------------------------------------------------------------- #
# Hypothesis strategies
# --------------------------------------------------------------------------- #

_section_body = st.lists(st.sampled_from(_SENTENCE_POOL), min_size=1, max_size=3).map(
    " ".join
)


@st.composite
def corpora(draw: st.DrawFn) -> list[StoredDocument]:
    """Generate a non-empty corpus of distinct HTML legal acts (Tier-1 sources).

    Each act has 1-3 sections; each section's body is one or more pooled
    sentences joined with a space, so every clause body exceeds 20 words and
    carries the indicator keywords. Documents are content-addressed, so distinct
    content yields distinct SHA-256 ids.
    """
    n_docs = draw(st.integers(min_value=1, max_value=3))
    documents: list[StoredDocument] = []
    for d in range(n_docs):
        n_sections = draw(st.integers(min_value=1, max_value=3))
        sections: list[tuple[str, str]] = []
        for s in range(n_sections):
            heading = f"Section {s + 1}. Transfer of personal data outside the jurisdiction"
            body = draw(_section_body)
            sections.append((heading, body))
        content = _build_html_act(title=f"Data Protection Act {d + 1}", sections=sections)
        documents.append(
            _make_stored_document(
                document_id=f"act-{d + 1}",
                content=content,
                tier=AuthorityTier.TIER_1,
            )
        )
    return documents


_indicator_ids = st.lists(
    st.sampled_from(["6.4", "7.1", "8.2", "9.3", "12.1"]),
    min_size=1,
    max_size=3,
    unique=True,
)


# --------------------------------------------------------------------------- #
# Property 42 — run reproducibility
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES, deadline=None)
@given(
    documents=corpora(),
    indicator_ids=_indicator_ids,
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_two_runs_same_corpus_and_seed_cite_identical_clauses_and_offsets(
    documents: list[StoredDocument], indicator_ids: list[str], seed: int
) -> None:
    """Two seeded runs over the same corpus cite identical clauses and offsets.

    Feature: rdtii-aegis, Property 42
    **Validates: Requirements 15.3, 15.4**
    """
    indicators = [_make_indicator(i) for i in indicator_ids]

    first_orch, _ = _build_orchestrator(documents, indicators)
    second_orch, _ = _build_orchestrator(documents, indicators)

    first = first_orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=indicators, seed=seed)
    )
    second = second_orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=indicators, seed=seed)
    )

    first_findings = first["accepted_findings"]
    second_findings = second["accepted_findings"]

    # Both runs accepted the same number of findings, in the same order...
    assert len(first_findings) == len(second_findings)

    # ...and every accepted finding cites the same source clause at the same
    # character offsets with the same verbatim slice (the literal Property 42).
    first_fps = [_finding_fingerprint(f) for f in first_findings]
    second_fps = [_finding_fingerprint(f) for f in second_findings]
    assert first_fps == second_fps

    # The extracted clause ids are themselves stable across runs (content-bound
    # ids over (document_id, path, offsets), R15.3), so the same clauses are
    # cited, not merely equal-looking text.
    first_clause_ids = [c.clause_id for c in first["clauses"]]
    second_clause_ids = [c.clause_id for c in second["clauses"]]
    assert first_clause_ids == second_clause_ids


# --------------------------------------------------------------------------- #
# Property 42 — determinism is driven by the fixed seed (R15.4)
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES, deadline=None)
@given(
    documents=corpora(),
    indicator_ids=_indicator_ids,
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_fixed_seed_drives_deterministic_decoding_on_every_call(
    documents: list[StoredDocument], indicator_ids: list[str], seed: int
) -> None:
    """The run's fixed seed reaches the reasoner's deterministic decoding (R15.4).

    Feature: rdtii-aegis, Property 42
    **Validates: Requirements 15.3, 15.4**
    """
    indicators = [_make_indicator(i) for i in indicator_ids]
    orch, reasoner = _build_orchestrator(documents, indicators)

    state = orch.run(
        AnalysisRequest(jurisdiction="Singapore", indicators=indicators, seed=seed)
    )

    # The seed is recorded on the state for replay/resume (R15.4)...
    assert state["seed"] == seed

    # ...and every reasoner call used deterministic decoding pinned to that seed,
    # which is the mechanism that makes cited clauses/offsets stable (R15.4).
    assert reasoner.calls  # at least one candidate was evaluated
    for call in reasoner.calls:
        assert call["options"]["seed"] == seed
        assert call["options"]["temperature"] == 0.0
