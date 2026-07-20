"""Pipeline state and (de)serialization for the orchestration spine (R15.3, R15.4).

The orchestrator threads a single :class:`PipelineState` through the core
discover -> extract -> classify -> verify -> graph_write loop. The state is the
design's ``PipelineState`` (design.md §"Orchestration: LangGraph Pipeline")
extended with two internal carry maps the verification stage needs:

- ``document_titles``  — ``document_id -> title`` (the human-readable title lives
  on the extraction-time :class:`StructuredDocument`, not on the
  content-addressed :class:`StoredDocument`); used to build the classifier's
  ``DocumentRef`` citations.
- ``document_buffers`` — ``sha256 -> normalized_text`` (the canonical buffer a
  finding's verbatim quote is locked against by the Anti-Hallucination
  Framework's Layer 2).

The ``seed`` is recorded in the state so a replay/resume reuses the *same* fixed
seed and deterministic decoding settings, keeping cited clauses and character
offsets stable across runs (R15.3, R15.4).

Checkpointing serializes the state to a plain JSON-compatible ``dict`` and back.
Pydantic models are dumped in JSON mode; the only non-JSON value is the stored
document ``content`` (raw bytes), which is base64-encoded under ``content_b64``
so the full corpus — including the bytes needed to re-run extraction on
resume — round-trips losslessly.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from aegis.agents.negative_evidence import CrawlStats, NegativeEvidenceResult
from aegis.models.document import Clause, StoredDocument
from aegis.models.finding import CandidateFinding, Finding

__all__ = [
    "PipelineError",
    "PipelineState",
    "new_state",
    "serialize_state",
    "deserialize_state",
]


class PipelineError(BaseModel):
    """A non-fatal error captured by a pipeline node (recorded, never silent).

    A node that fails records a :class:`PipelineError` on the state and the loop
    continues, so one unreachable portal or one un-parseable document never
    aborts the whole run. ``node`` is the stage that failed, ``error`` the
    exception type, ``detail`` its message, and ``document_id`` the document
    being processed when the failure is document-scoped (``None`` otherwise).
    """

    node: str
    error: str
    detail: str = ""
    document_id: str | None = None
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PipelineState(TypedDict):
    """The stateful payload threaded through the core loop (design §Orchestration).

    Mirrors the design's ``PipelineState`` (``run_id``, ``jurisdiction``,
    ``target_indicators``, ``seed``, ``documents``, ``clauses``,
    ``candidate_findings``, ``accepted_findings``, ``crawl_stats``, ``errors``)
    and adds the internal carry maps the agent and verification stages consume:

    - ``document_titles`` / ``document_law_numbers`` / ``document_buffers`` —
      sourced citation metadata + verbatim-lock carry maps (task 9.1).
    - ``clause_cross_references`` / ``clause_reference_context`` — the
      Cross-Reference Agent's resolved citation labels and injected provision text
      per clause (R4.3, R4.5).
    - ``document_law_numbers`` — supported law references derived from the
      content-verified authoritative title; absent references remain blank.
    - ``document_statuses`` — the Temporal Agent's classified status per document
      (R5.4-R5.6), applied to each finding's ``temporal_status``.
    - ``document_last_amended`` — a per-document sourced amendment-date display
      string that preserves source precision (for example, year, month-year, or
      full date) and the exact ``last_amended_date`` when supplied; enactment or
      status values are not substituted into the export's ``Last Amended`` field.
    - ``negative_evidence`` — the Negative Evidence Agent's absence
      determinations for indicators that matched no clause (R6.1).
    """

    run_id: str
    jurisdiction: str
    target_indicators: list[str]
    seed: int  # fixed seed for reproducibility (R15.4)
    documents: list[StoredDocument]
    clauses: list[Clause]
    candidate_findings: list[CandidateFinding]
    accepted_findings: list[Finding]
    crawl_stats: CrawlStats  # docs_scanned, portals_crawled (R6)
    document_titles: dict[str, str]  # document_id -> title (citation building)
    document_law_numbers: dict[str, str]  # document_id -> sourced law reference
    document_buffers: dict[str, str]  # sha256 -> normalized buffer (verbatim lock)
    clause_cross_references: dict[str, list[str]]  # clause_id -> citation labels (R4)
    clause_reference_context: dict[str, str]  # clause_id -> resolved ref text (R4.5)
    document_statuses: dict[str, str]  # document_id -> temporal status (R5)
    document_last_amended: dict[str, str]  # document_id -> last-amended display (R5)
    negative_evidence: list[NegativeEvidenceResult]  # absence determinations (R6.1)
    errors: list[PipelineError]


def new_state(
    *,
    run_id: str,
    jurisdiction: str,
    target_indicators: list[str],
    seed: int,
) -> PipelineState:
    """Build a fresh :class:`PipelineState` for a new run with empty stage outputs."""
    return PipelineState(
        run_id=run_id,
        jurisdiction=jurisdiction,
        target_indicators=list(target_indicators),
        seed=seed,
        documents=[],
        clauses=[],
        candidate_findings=[],
        accepted_findings=[],
        crawl_stats=CrawlStats(docs_scanned=0, portals_crawled=0),
        document_titles={},
        document_law_numbers={},
        document_buffers={},
        clause_cross_references={},
        clause_reference_context={},
        document_statuses={},
        document_last_amended={},
        negative_evidence=[],
        errors=[],
    )


# --------------------------------------------------------------------------- #
# Serialization (checkpoint <-> PipelineState)
# --------------------------------------------------------------------------- #


def _serialize_stored_document(doc: StoredDocument) -> dict[str, Any]:
    """Dump a :class:`StoredDocument` to JSON, base64-encoding its raw content."""
    data = doc.model_dump(mode="json", exclude={"content"})
    data["content_b64"] = base64.b64encode(doc.content).decode("ascii")
    return data


def _deserialize_stored_document(data: dict[str, Any]) -> StoredDocument:
    """Reconstruct a :class:`StoredDocument`, decoding its base64 content."""
    payload = dict(data)
    content = base64.b64decode(payload.pop("content_b64", ""))
    payload["content"] = content
    return StoredDocument.model_validate(payload)


def serialize_state(state: PipelineState) -> dict[str, Any]:
    """Serialize a :class:`PipelineState` to a JSON-compatible ``dict``.

    Every pydantic model is dumped in JSON mode; stored-document bytes are
    base64-encoded so the corpus needed to resume extraction round-trips
    losslessly. The result is safe to persist as a PostgreSQL ``jsonb`` value.
    """
    return {
        "run_id": state["run_id"],
        "jurisdiction": state["jurisdiction"],
        "target_indicators": list(state["target_indicators"]),
        "seed": state["seed"],
        "documents": [_serialize_stored_document(d) for d in state["documents"]],
        "clauses": [c.model_dump(mode="json") for c in state["clauses"]],
        "candidate_findings": [
            f.model_dump(mode="json") for f in state["candidate_findings"]
        ],
        "accepted_findings": [
            f.model_dump(mode="json") for f in state["accepted_findings"]
        ],
        "crawl_stats": state["crawl_stats"].model_dump(mode="json"),
        "document_titles": dict(state["document_titles"]),
        "document_law_numbers": dict(state["document_law_numbers"]),
        "document_buffers": dict(state["document_buffers"]),
        "clause_cross_references": {
            k: list(v) for k, v in state["clause_cross_references"].items()
        },
        "clause_reference_context": dict(state["clause_reference_context"]),
        "document_statuses": dict(state["document_statuses"]),
        "document_last_amended": dict(state["document_last_amended"]),
        "negative_evidence": [
            r.model_dump(mode="json") for r in state["negative_evidence"]
        ],
        "errors": [e.model_dump(mode="json") for e in state["errors"]],
    }


def deserialize_state(blob: dict[str, Any]) -> PipelineState:
    """Reconstruct a :class:`PipelineState` from a serialized checkpoint ``dict``.

    The inverse of :func:`serialize_state`; re-validates every model so an
    invalid checkpoint fails loudly rather than resuming from a corrupt state.
    """
    return PipelineState(
        run_id=blob["run_id"],
        jurisdiction=blob["jurisdiction"],
        target_indicators=list(blob.get("target_indicators", [])),
        seed=int(blob["seed"]),
        documents=[
            _deserialize_stored_document(d) for d in blob.get("documents", [])
        ],
        clauses=[Clause.model_validate(c) for c in blob.get("clauses", [])],
        candidate_findings=[
            CandidateFinding.model_validate(f)
            for f in blob.get("candidate_findings", [])
        ],
        accepted_findings=[
            Finding.model_validate(f) for f in blob.get("accepted_findings", [])
        ],
        crawl_stats=CrawlStats.model_validate(
            blob.get("crawl_stats", {"docs_scanned": 0, "portals_crawled": 0})
        ),
        document_titles=dict(blob.get("document_titles", {})),
        document_law_numbers=dict(blob.get("document_law_numbers", {})),
        document_buffers=dict(blob.get("document_buffers", {})),
        clause_cross_references={
            k: list(v) for k, v in blob.get("clause_cross_references", {}).items()
        },
        clause_reference_context=dict(blob.get("clause_reference_context", {})),
        document_statuses=dict(blob.get("document_statuses", {})),
        document_last_amended=dict(blob.get("document_last_amended", {})),
        negative_evidence=[
            NegativeEvidenceResult.model_validate(r)
            for r in blob.get("negative_evidence", [])
        ],
        errors=[PipelineError.model_validate(e) for e in blob.get("errors", [])],
    )
