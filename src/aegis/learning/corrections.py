"""Active Learning Module — correction store, ranked retrieval, fallback (R13).

The Active Learning Module captures human label corrections and feeds the most
relevant ones back into subsequent classifications as few-shot prompt examples.
Crucially, improvement happens purely through *prompt construction*: there is no
model weight retraining anywhere in this module (R13.5).

Design references
-----------------
- Active Learning Module ............. design.md §"Active Learning Module"
- Corrections store schema ........... design.md §6 + ``migrations/0001_initial_schema.sql``
- Edge case (retrieval empty/error) .. design.md "Correction-retrieval empty/error
  → Proceed with default few-shots; never block classification." (R13.4)

Behavioural contract
---------------------
- :meth:`ActiveLearningModule.record_correction` persists a correction (clause
  text, original/corrected label, jurisdiction, reviewer) together with a
  pgvector embedding of the clause text (R13.1).
- :meth:`ActiveLearningModule.retrieve_few_shots` retrieves the top-k stored
  corrections by cosine similarity to the current clause (R13.2) and returns
  them as :class:`CorrectionExample` few-shot items for prompt injection (R13.3).
- Retrieval is **non-blocking**: on an empty result *or any* failure (embedding
  error, database error, …) it returns the configured default few-shots and
  never raises, so active learning can never block classification (R13.4).

Testability
-----------
The embedder and the database are injected through small structural interfaces
(:class:`Embedder`, :class:`CorrectionRepository`). An in-memory fake repository
(:class:`InMemoryCorrectionRepository`) and a fake embedder are provided so the
whole module can be unit/property tested without a live Ollama server or
PostgreSQL. The real :class:`PostgresCorrectionRepository` imports ``psycopg``
lazily, so importing this module never requires a database driver.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a hard import cycle
    from aegis.models import Clause

__all__ = [
    "Correction",
    "CorrectionExample",
    "Embedder",
    "EmbeddingBackbone",
    "BackboneEmbedder",
    "CorrectionRepository",
    "InMemoryCorrectionRepository",
    "PostgresCorrectionRepository",
    "ActiveLearningModule",
    "DEFAULT_FEW_SHOT_LIMIT",
    "cosine_similarity",
]

logger = logging.getLogger(__name__)

#: Default number of corrections to retrieve as few-shot examples (design §ALM).
DEFAULT_FEW_SHOT_LIMIT = 5


# --------------------------------------------------------------------------- #
# Data models
# --------------------------------------------------------------------------- #


class Correction(BaseModel):
    """A human label correction persisted by the Active Learning Module (R13.1).

    Captures exactly the five fields Requirement 13.1 mandates — the clause
    text, the original (model) label, the corrected (human) label, the
    jurisdiction, and the reviewer identifier — plus the database-assigned id
    and creation timestamp once stored.
    """

    clause_text: str
    original_label: str  # e.g. "6.2" — what the classifier produced
    corrected_label: str  # e.g. "6.4" — what the human reviewer set
    jurisdiction: str
    reviewer_id: str
    correction_id: int | None = None  # assigned by the store on persist
    created_at: datetime | None = None

    def to_example(self) -> "CorrectionExample":
        """Project this correction onto the few-shot example fields (R13.3)."""
        return CorrectionExample(
            clause_text=self.clause_text,
            original_label=self.original_label,
            corrected_label=self.corrected_label,
        )


class CorrectionExample(BaseModel):
    """A few-shot example injected into the classification prompt (R13.2, R13.3).

    Mirrors the columns the design's retrieval query selects
    (``clause_text, original_label, corrected_label``): the clause, the label
    the model originally assigned, and the label the human corrected it to.
    """

    clause_text: str
    original_label: str
    corrected_label: str


# --------------------------------------------------------------------------- #
# Embedding interface (injectable, decoupled from the LLM backbone)
# --------------------------------------------------------------------------- #


@runtime_checkable
class Embedder(Protocol):
    """Produces a single embedding vector for a piece of text.

    Any object with a compatible :meth:`embed` satisfies this protocol, so the
    module can be tested with a deterministic fake embedder.
    """

    def embed(self, text: str) -> list[float]:  # pragma: no cover - protocol
        ...


@runtime_checkable
class EmbeddingBackbone(Protocol):
    """Structural type for the subset of :class:`~aegis.llm.LLMBackbone` used here.

    Only the embedding entry point is required; declaring it structurally avoids
    importing the concrete backbone (and its Ollama dependency) into this module.
    """

    def embed(self, inputs: Any, **kwargs: Any) -> Any:  # pragma: no cover - protocol
        ...


class BackboneEmbedder:
    """Adapt an :class:`EmbeddingBackbone` (the LLM backbone) to :class:`Embedder`.

    Extracts the first embedding vector from the backbone's response, which may
    be a dict (``{"embeddings": [[...]]}``) or an object exposing the same
    fields. The multilingual BGE-M3 model produces 1024-dim vectors, matching
    the ``VECTOR(1024)`` column in the corrections table.
    """

    def __init__(self, backbone: EmbeddingBackbone) -> None:
        self._backbone = backbone

    def embed(self, text: str) -> list[float]:
        response = self._backbone.embed(text)
        return _extract_embedding(response)


def _extract_embedding(response: Any) -> list[float]:
    """Pull a single embedding vector out of an Ollama-style embed response."""
    embeddings = _response_field(response, "embeddings")
    if embeddings:
        return [float(x) for x in embeddings[0]]
    # Older single-vector field name, for resilience across client versions.
    embedding = _response_field(response, "embedding")
    if embedding:
        return [float(x) for x in embedding]
    raise ValueError("embedding backbone returned no embedding vector")


def _response_field(obj: Any, field: str) -> Any:
    """Read ``field`` from a response that may be a dict or an attribute object."""
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field, None)


# --------------------------------------------------------------------------- #
# Cosine similarity (used by the in-memory repository and tie-breaking)
# --------------------------------------------------------------------------- #


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine similarity of two equal-length vectors in [-1, 1].

    Returns ``0.0`` for a zero-magnitude vector (undefined direction) so ranking
    stays total and never raises.
    """
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# --------------------------------------------------------------------------- #
# Correction repository (injectable persistence)
# --------------------------------------------------------------------------- #


class CorrectionRepository(Protocol):
    """Persistence boundary for corrections.

    Implementations store a correction with its clause embedding and retrieve
    the top-k corrections most similar to a query embedding. Keeping this a
    protocol lets the module run against PostgreSQL in production and an
    in-memory fake in tests.
    """

    def add(
        self, correction: Correction, embedding: Sequence[float]
    ) -> Correction:  # pragma: no cover - protocol
        """Persist ``correction`` with its clause ``embedding``; return it stored."""
        ...

    def top_k_by_cosine(
        self, embedding: Sequence[float], k: int
    ) -> list[Correction]:  # pragma: no cover - protocol
        """Return up to ``k`` corrections ordered by descending cosine similarity."""
        ...


class InMemoryCorrectionRepository:
    """In-memory :class:`CorrectionRepository` for tests and local development.

    Ranks by cosine similarity in Python with a stable ``(-score, id)`` ordering
    so ties resolve deterministically (design.md retrieval tie-break rule).
    """

    def __init__(self) -> None:
        self._rows: list[tuple[int, list[float], Correction]] = []
        self._next_id = 1

    def add(self, correction: Correction, embedding: Sequence[float]) -> Correction:
        stored = correction.model_copy(
            update={
                "correction_id": self._next_id,
                "created_at": correction.created_at or datetime.utcnow(),
            }
        )
        self._rows.append((self._next_id, [float(x) for x in embedding], stored))
        self._next_id += 1
        return stored

    def top_k_by_cosine(self, embedding: Sequence[float], k: int) -> list[Correction]:
        if k <= 0 or not self._rows:
            return []
        query = [float(x) for x in embedding]
        scored = [
            (cosine_similarity(query, vector), row_id, correction)
            for row_id, vector, correction in self._rows
        ]
        # Highest similarity first; break ties by ascending insertion id (stable).
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [correction for _, _, correction in scored[:k]]

    def all_corrections(self) -> list[Correction]:
        """Return every stored correction in insertion order (test convenience)."""
        return [correction for _, _, correction in self._rows]


class PostgresCorrectionRepository:
    """PostgreSQL-backed :class:`CorrectionRepository` using pgvector cosine search.

    The DB-API connection is injected (never opened at import time) and
    ``psycopg`` is only needed by the caller that builds the connection, so this
    module imports cleanly without a database driver. The embedding is bound as
    a ``::vector`` literal, so no pgvector type registration is required on the
    connection.
    """

    _INSERT_SQL = (
        "INSERT INTO corrections "
        "(clause_text, clause_embedding, original_label, corrected_label, "
        "jurisdiction, reviewer_id) "
        "VALUES (%s, %s::vector, %s, %s, %s, %s) "
        "RETURNING id, created_at"
    )

    # Cosine distance (<=>) ascending == cosine similarity descending; the
    # trailing ``id`` makes the ordering stable across equal-distance rows.
    _SELECT_TOPK_SQL = (
        "SELECT id, clause_text, original_label, corrected_label, "
        "jurisdiction, reviewer_id, created_at "
        "FROM corrections "
        "ORDER BY clause_embedding <=> %s::vector, id "
        "LIMIT %s"
    )

    def __init__(self, connection: _DBAPIConnection) -> None:
        self._connection = connection

    def add(self, correction: Correction, embedding: Sequence[float]) -> Correction:
        vector_literal = _vector_literal(embedding)
        cursor = self._connection.cursor()
        try:
            cursor.execute(
                self._INSERT_SQL,
                (
                    correction.clause_text,
                    vector_literal,
                    correction.original_label,
                    correction.corrected_label,
                    correction.jurisdiction,
                    correction.reviewer_id,
                ),
            )
            row = cursor.fetchone()
        finally:
            cursor.close()
        self._connection.commit()
        correction_id = row[0] if row else None
        created_at = row[1] if row and len(row) > 1 else None
        return correction.model_copy(
            update={"correction_id": correction_id, "created_at": created_at}
        )

    def top_k_by_cosine(self, embedding: Sequence[float], k: int) -> list[Correction]:
        if k <= 0:
            return []
        vector_literal = _vector_literal(embedding)
        cursor = self._connection.cursor()
        try:
            cursor.execute(self._SELECT_TOPK_SQL, (vector_literal, k))
            rows = cursor.fetchall()
        finally:
            cursor.close()
        return [
            Correction(
                correction_id=row[0],
                clause_text=row[1],
                original_label=row[2],
                corrected_label=row[3],
                jurisdiction=row[4],
                reviewer_id=row[5],
                created_at=row[6] if len(row) > 6 else None,
            )
            for row in rows
        ]


def _vector_literal(embedding: Sequence[float]) -> str:
    """Render an embedding as a pgvector text literal, e.g. ``[0.1,0.2,0.3]``."""
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


class _DBAPIConnection(Protocol):
    """Minimal DB-API 2.0 connection surface used by the Postgres repository."""

    def cursor(self) -> "_DBAPICursor": ...  # pragma: no cover - protocol
    def commit(self) -> object: ...  # pragma: no cover - protocol


class _DBAPICursor(Protocol):
    def execute(self, query: str, params: Sequence[Any] = ..., /) -> object: ...  # pragma: no cover - protocol
    def fetchone(self) -> Any: ...  # pragma: no cover - protocol
    def fetchall(self) -> list[Any]: ...  # pragma: no cover - protocol
    def close(self) -> object: ...  # pragma: no cover - protocol


# --------------------------------------------------------------------------- #
# Active Learning Module
# --------------------------------------------------------------------------- #


class ActiveLearningModule:
    """Store corrections and supply ranked few-shot examples — never blocking (R13).

    Parameters
    ----------
    repository:
        The correction store (PostgreSQL in production, in-memory in tests).
    embedder:
        Produces the clause embedding used for persistence and cosine retrieval.
    default_few_shots:
        The configured fallback few-shot examples returned when retrieval is
        empty or fails (R13.4). Defaults to none (an empty, still-valid prompt).
    """

    def __init__(
        self,
        repository: CorrectionRepository,
        embedder: Embedder,
        *,
        default_few_shots: Sequence[CorrectionExample] = (),
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._default_few_shots: tuple[CorrectionExample, ...] = tuple(
            default_few_shots
        )

    @property
    def default_few_shots(self) -> tuple[CorrectionExample, ...]:
        """The configured fallback few-shot examples (R13.4)."""
        return self._default_few_shots

    def record_correction(self, correction: Correction) -> Correction:
        """Persist a human correction with a pgvector embedding (R13.1).

        Embeds the clause text and stores the correction. Unlike retrieval, this
        is an explicit reviewer action (not the classification path), so a
        persistence failure is allowed to surface to the caller.
        """
        embedding = self._embedder.embed(correction.clause_text)
        return self._repository.add(correction, embedding)

    def retrieve_few_shots(
        self, clause: "Clause | str", k: int = DEFAULT_FEW_SHOT_LIMIT
    ) -> list[CorrectionExample]:
        """Return the top-k corrections most similar to ``clause`` (R13.2, R13.3).

        Never raises and never blocks classification (R13.4): on an empty result
        or *any* failure (embedding error, database error, …) it falls back to
        the configured default few-shot examples.
        """
        clause_text = clause if isinstance(clause, str) else clause.text
        try:
            embedding = self._embedder.embed(clause_text)
            corrections = self._repository.top_k_by_cosine(embedding, k)
        except Exception:  # noqa: BLE001 - active learning must never block (R13.4)
            logger.warning(
                "Correction retrieval failed; falling back to default few-shots "
                "(R13.4).",
                exc_info=True,
            )
            return list(self._default_few_shots)

        if not corrections:
            return list(self._default_few_shots)
        return [correction.to_example() for correction in corrections]

    def format_few_shots(self, examples: Sequence[CorrectionExample]) -> str:
        """Render few-shot examples as a prompt block for injection (R13.3).

        Returns an empty string when there are no examples so the caller can
        unconditionally concatenate the block into the classification prompt.
        """
        if not examples:
            return ""
        lines = [
            "Past human corrections (learn from these reviewer-verified labels):"
        ]
        for index, example in enumerate(examples, start=1):
            lines.append(
                f"Example {index}:\n"
                f'  Clause: "{example.clause_text}"\n'
                f"  Originally classified as: {example.original_label}\n"
                f"  Corrected by reviewer to: {example.corrected_label}"
            )
        return "\n".join(lines)

    def build_few_shot_prompt(
        self, clause: "Clause | str", k: int = DEFAULT_FEW_SHOT_LIMIT
    ) -> str:
        """Retrieve and format few-shot examples in one step (R13.2, R13.3, R13.4)."""
        return self.format_few_shots(self.retrieve_few_shots(clause, k))
