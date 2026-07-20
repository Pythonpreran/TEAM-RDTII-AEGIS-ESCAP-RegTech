"""Pass-1 BGE-M3 semantic retrieval for the Two-Pass Classifier (R3.1).

Pass 1 of the classifier embeds every extracted :class:`~aegis.models.document.Clause`
into a vector store (Qdrant in production) and, for each compiled indicator,
retrieves the top ``min(10, n)`` most semantically similar candidate clauses.
Those candidates are handed to Pass 2 (Qwen chain-of-thought) for evaluation.

This module implements the retrieval half only. It is deliberately decoupled
from the rest of the pipeline so it can be imported and unit-tested without a
live Qdrant server or a running Ollama backbone:

- **Embeddings are injected.** The retriever takes an ``EmbeddingFn`` callable.
  :func:`backbone_embedder` adapts :class:`aegis.llm.LLMBackbone` (BGE-M3 via
  Ollama) to that callable, but tests can pass any deterministic function.
- **The vector store is an interface.** :class:`VectorStore` is a structural
  protocol; :class:`InMemoryVectorStore` is a dependency-free implementation
  used for tests, and :class:`QdrantVectorStore` lazily imports
  ``qdrant-client`` so importing this module never requires the package.
- **The indicator input is minimal and structural.** :class:`IndicatorQuery`
  carries only an ``indicator_id`` plus either a query text (to embed) or a
  precomputed query vector, so this module does not depend on the richer
  ``CompiledIndicator`` type produced by the Indicator Engine (task 5.4).

Determinism (R15.3, R15.4): retrieval results are ordered by a stable
``(-score, clause_id)`` key, so tied similarity scores resolve identically on
every run and the same corpus always yields the same candidate ordering.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from aegis.models.document import Clause

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids importing the backbone
    from aegis.llm import LLMBackbone

__all__ = [
    "EmbeddingFn",
    "VectorRecord",
    "ScoredHit",
    "VectorStore",
    "InMemoryVectorStore",
    "QdrantVectorStore",
    "IndicatorQuery",
    "RetrievedCandidate",
    "Pass1Retriever",
    "backbone_embedder",
    "DEFAULT_TOP_K",
]

#: Top-k candidates retrieved per indicator in Pass 1 (R3.1: "top 10").
DEFAULT_TOP_K = 10

#: Deterministic UUID namespace for deriving stable point ids from clause ids.
#: Qdrant point ids must be unsigned ints or UUIDs, while ``clause_id`` is a
#: 64-char SHA-256 hex digest; ``uuid5`` gives a collision-free, reproducible map.
_POINT_ID_NAMESPACE = uuid.UUID("a1e6c0de-0000-4000-8000-000000000010")


# --------------------------------------------------------------------------- #
# Embedding function contract
# --------------------------------------------------------------------------- #


@runtime_checkable
class EmbeddingFn(Protocol):
    """Callable mapping a batch of texts to one dense vector each.

    The returned list MUST have the same length and order as ``texts``. BGE-M3
    (via Ollama) satisfies this through :func:`backbone_embedder`; tests may use
    any deterministic implementation.
    """

    def __call__(self, texts: Sequence[str]) -> list[list[float]]: ...


# --------------------------------------------------------------------------- #
# Vector store contract + records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class VectorRecord:
    """A clause embedding to be stored, keyed by its content-addressed id."""

    clause_id: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class ScoredHit:
    """A single similarity hit returned by a vector store search."""

    clause_id: str
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Structural interface for the clause vector index.

    Implemented by :class:`InMemoryVectorStore` (tests) and
    :class:`QdrantVectorStore` (production). Keeping this a protocol lets the
    retriever stay agnostic of the backing store and fully unit-testable.
    """

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        """Insert or replace clause vectors by ``clause_id``."""
        ...

    def search(self, query_vector: Sequence[float], *, limit: int) -> list[ScoredHit]:
        """Return up to ``limit`` hits ordered by descending similarity score."""
        ...

    def count(self) -> int:
        """Return the number of vectors currently stored."""
        ...


# --------------------------------------------------------------------------- #
# Similarity helpers
# --------------------------------------------------------------------------- #


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; 0.0 for any zero-magnitude or empty vector.

    Raises ``ValueError`` on a dimension mismatch so misconfigured embeddings
    fail loudly rather than silently scoring garbage.
    """
    if len(a) != len(b):
        raise ValueError(
            f"vector dimension mismatch: {len(a)} != {len(b)}"
        )
    if not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# --------------------------------------------------------------------------- #
# In-memory vector store (dependency-free, for tests and local runs)
# --------------------------------------------------------------------------- #


class InMemoryVectorStore:
    """A simple cosine-similarity vector store with no external dependencies.

    It scores every stored vector against the query and returns the top
    ``limit`` hits. Tie ordering here is left to the caller: the
    :class:`Pass1Retriever` re-sorts hits by the stable ``(-score, clause_id)``
    key, so this store does not need to break ties itself.
    """

    def __init__(self) -> None:
        self._vectors: dict[str, tuple[float, ...]] = {}

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for record in records:
            self._vectors[record.clause_id] = tuple(record.vector)

    def search(self, query_vector: Sequence[float], *, limit: int) -> list[ScoredHit]:
        if limit <= 0:
            return []
        query = tuple(query_vector)
        hits = [
            ScoredHit(clause_id=clause_id, score=_cosine_similarity(query, vector))
            for clause_id, vector in self._vectors.items()
        ]
        # Order by descending score, then ascending clause_id for a stable result
        # (the retriever re-applies this ordering, but a sensible default helps
        # any other consumer of the store).
        hits.sort(key=lambda h: (-h.score, h.clause_id))
        return hits[:limit]

    def count(self) -> int:
        return len(self._vectors)

    def reset(self) -> None:
        """Drop all stored vectors (useful between runs/tests)."""
        self._vectors.clear()


# --------------------------------------------------------------------------- #
# Qdrant-backed vector store (lazily imported)
# --------------------------------------------------------------------------- #


class QdrantVectorStore:
    """Production vector store backed by Qdrant (R3.1).

    ``qdrant-client`` is imported lazily inside the methods so that importing
    this module never requires the package or a running Qdrant server. The
    client itself is injectable for testing; when omitted it is constructed from
    ``url`` on first use.

    The collection is created on demand using cosine distance. Point ids are
    derived deterministically from ``clause_id`` via ``uuid5`` (Qdrant ids must
    be ints or UUIDs), and the original ``clause_id`` is stored in the point
    payload so search results can be mapped back to clauses.
    """

    def __init__(
        self,
        *,
        collection_name: str = "aegis_clauses",
        url: str | None = None,
        client: Any | None = None,
        vector_size: int | None = None,
    ) -> None:
        self._collection = collection_name
        self._url = url
        self._client = client
        self._vector_size = vector_size
        self._ensured = False

    # -- lazy client / collection lifecycle ---------------------------------- #

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:  # pragma: no cover - only without qdrant
                raise RuntimeError(
                    "The 'qdrant-client' package is required to use "
                    "QdrantVectorStore. Install it or inject a client/use "
                    "InMemoryVectorStore for tests."
                ) from exc
            self._client = QdrantClient(url=self._url or "http://localhost:6333")
        return self._client

    def _ensure_collection(self, vector_size: int) -> None:
        if self._ensured:
            return
        from qdrant_client import models as qmodels

        client = self._get_client()
        if not client.collection_exists(self._collection):
            client.create_collection(
                collection_name=self._collection,
                vectors_config=qmodels.VectorParams(
                    size=vector_size, distance=qmodels.Distance.COSINE
                ),
            )
        self._vector_size = vector_size
        self._ensured = True

    @staticmethod
    def _point_id(clause_id: str) -> str:
        return str(uuid.uuid5(_POINT_ID_NAMESPACE, clause_id))

    # -- VectorStore protocol ------------------------------------------------ #

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        from qdrant_client import models as qmodels

        self._ensure_collection(len(records[0].vector))
        client = self._get_client()
        points = [
            qmodels.PointStruct(
                id=self._point_id(record.clause_id),
                vector=list(record.vector),
                payload={"clause_id": record.clause_id},
            )
            for record in records
        ]
        client.upsert(collection_name=self._collection, points=points)

    def search(self, query_vector: Sequence[float], *, limit: int) -> list[ScoredHit]:
        if limit <= 0:
            return []
        client = self._get_client()
        response = client.query_points(
            collection_name=self._collection,
            query=list(query_vector),
            limit=limit,
            with_payload=True,
        )
        points = getattr(response, "points", response)
        hits: list[ScoredHit] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            clause_id = payload.get("clause_id")
            if clause_id is None:
                continue
            hits.append(ScoredHit(clause_id=str(clause_id), score=float(point.score)))
        return hits

    def count(self) -> int:
        client = self._get_client()
        if not client.collection_exists(self._collection):
            return 0
        return int(client.count(collection_name=self._collection).count)


# --------------------------------------------------------------------------- #
# Indicator query (minimal structural input — no dependency on task 5.4)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IndicatorQuery:
    """The minimal information Pass-1 needs to retrieve candidates for one indicator.

    Exactly one of ``query_text`` or ``query_vector`` must be provided:

    - ``query_text``  — embedded with the retriever's :class:`EmbeddingFn`.
    - ``query_vector`` — a precomputed embedding (e.g. cached from the Indicator
      Engine), used as-is without re-embedding.

    This keeps the retriever decoupled from the richer ``CompiledIndicator``
    type (task 5.4); a compiled indicator can be adapted via
    :meth:`from_text` using its ``embedding_query``.
    """

    indicator_id: str
    query_text: str | None = None
    query_vector: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        has_text = self.query_text is not None
        has_vector = self.query_vector is not None
        if has_text == has_vector:
            raise ValueError(
                "IndicatorQuery requires exactly one of query_text or query_vector"
            )

    @classmethod
    def from_text(cls, indicator_id: str, query_text: str) -> "IndicatorQuery":
        """Build a query that will be embedded by the retriever."""
        return cls(indicator_id=indicator_id, query_text=query_text)

    @classmethod
    def from_vector(
        cls, indicator_id: str, query_vector: Sequence[float]
    ) -> "IndicatorQuery":
        """Build a query from a precomputed embedding vector."""
        return cls(indicator_id=indicator_id, query_vector=tuple(query_vector))


@dataclass(frozen=True)
class RetrievedCandidate:
    """A clause retrieved for an indicator in Pass 1, with its similarity score."""

    clause: Clause
    score: float


# --------------------------------------------------------------------------- #
# Pass-1 retriever
# --------------------------------------------------------------------------- #


@dataclass
class Pass1Retriever:
    """Embed clauses and retrieve the top ``min(top_k, n)`` candidates per indicator.

    Parameters
    ----------
    embedder:
        Batch text-embedding function (BGE-M3 in production; see
        :func:`backbone_embedder`).
    store:
        The vector store holding clause embeddings. Defaults to a fresh
        :class:`InMemoryVectorStore`.
    top_k:
        Maximum candidates returned per indicator (R3.1: 10).

    Lifecycle: call :meth:`index_clauses` once with all extracted clauses, then
    :meth:`retrieve` (single indicator) or :meth:`retrieve_many` (batch). The
    retriever keeps an internal ``clause_id -> Clause`` map so it can return rich
    :class:`Clause` objects and bound retrieval to the indexed candidate pool.
    """

    embedder: EmbeddingFn
    store: VectorStore = field(default_factory=InMemoryVectorStore)
    top_k: int = DEFAULT_TOP_K
    _clauses: dict[str, Clause] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive (got {self.top_k})")

    @property
    def clause_count(self) -> int:
        """Number of distinct clauses currently indexed (the candidate pool size ``n``)."""
        return len(self._clauses)

    def index_clauses(self, clauses: Iterable[Clause]) -> int:
        """Embed ``clauses`` and upsert them into the vector store.

        Returns the number of distinct clauses indexed. Duplicate ``clause_id``s
        are de-duplicated (content-addressed ids make this safe and idempotent),
        which keeps the candidate pool size stable across re-runs (R15.3).
        """
        # De-duplicate by clause_id while preserving first-seen order.
        unique: dict[str, Clause] = {}
        for clause in clauses:
            unique.setdefault(clause.clause_id, clause)
        if not unique:
            return 0

        ids = list(unique.keys())
        vectors = self.embedder([unique[cid].text for cid in ids])
        if len(vectors) != len(ids):
            raise ValueError(
                "embedder returned a different number of vectors than inputs "
                f"({len(vectors)} != {len(ids)})"
            )

        records = [
            VectorRecord(clause_id=cid, vector=tuple(vec))
            for cid, vec in zip(ids, vectors, strict=True)
        ]
        self.store.upsert(records)
        self._clauses.update(unique)
        return len(unique)

    def _query_vector(self, query: IndicatorQuery) -> list[float]:
        if query.query_vector is not None:
            return list(query.query_vector)
        assert query.query_text is not None  # guaranteed by IndicatorQuery
        vectors = self.embedder([query.query_text])
        if not vectors:
            raise ValueError("embedder returned no vector for the indicator query")
        return list(vectors[0])

    def retrieve(self, query: IndicatorQuery) -> list[RetrievedCandidate]:
        """Retrieve the top ``min(top_k, n)`` candidate clauses for one indicator.

        ``n`` is the number of indexed clauses. Results are ordered by the stable
        ``(-score, clause_id)`` key, so tied similarity scores resolve
        deterministically across runs (R15.3, R15.4). The result length is
        exactly ``min(top_k, n)`` (Property 10 / R3.1).
        """
        n = self.clause_count
        if n == 0:
            return []

        limit = min(self.top_k, n)
        query_vector = self._query_vector(query)

        # Fetch the full candidate pool's hits so boundary ties are resolved by
        # our own deterministic key rather than the store's arbitrary tie order.
        hits = self.store.search(query_vector, limit=n)

        # Keep only hits for clauses we actually indexed (defensive against a
        # shared store), then apply the stable ordering and bound the count.
        ranked = sorted(
            (h for h in hits if h.clause_id in self._clauses),
            key=lambda h: (-h.score, h.clause_id),
        )
        return [
            RetrievedCandidate(clause=self._clauses[h.clause_id], score=h.score)
            for h in ranked[:limit]
        ]

    def retrieve_many(
        self, queries: Iterable[IndicatorQuery]
    ) -> dict[str, list[RetrievedCandidate]]:
        """Retrieve candidates for several indicators, keyed by ``indicator_id``."""
        return {q.indicator_id: self.retrieve(q) for q in queries}


# --------------------------------------------------------------------------- #
# Backbone embedding adapter
# --------------------------------------------------------------------------- #


def _extract_embeddings(response: Any) -> list[list[float]]:
    """Pull the embedding vectors out of an Ollama-style embed response.

    Handles both dict responses (``{"embeddings": [...]}``) and objects exposing
    an ``embeddings`` attribute, and tolerates the singular ``embedding`` key.
    """
    embeddings = None
    if isinstance(response, dict):
        embeddings = response.get("embeddings")
        if embeddings is None and "embedding" in response:
            embeddings = [response["embedding"]]
    else:
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None:
            single = getattr(response, "embedding", None)
            if single is not None:
                embeddings = [single]
    if embeddings is None:
        raise ValueError("embed response did not contain embeddings")
    return [list(vec) for vec in embeddings]


# Default embedding batch size. Ollama's embedding runner can drop its
# connection when a single ``embed`` call carries a very large batch (hundreds of
# texts), so texts are embedded in bounded chunks and concatenated in order. This
# keeps large corpora (e.g. a 400+ clause statute) reliable on a modest local
# server without changing the returned vectors.
DEFAULT_EMBED_BATCH_SIZE = 16


def backbone_embedder(
    backbone: "LLMBackbone", *, batch_size: int = DEFAULT_EMBED_BATCH_SIZE
) -> EmbeddingFn:
    """Adapt :class:`aegis.llm.LLMBackbone` (BGE-M3 via Ollama) to an ``EmbeddingFn``.

    The returned callable embeds texts with the configured embedding model and
    returns one dense vector per input, in order. Texts are embedded in bounded
    batches of ``batch_size`` (default :data:`DEFAULT_EMBED_BATCH_SIZE`) and the
    results concatenated, which keeps large corpora reliable against a local
    Ollama server that can drop its embedding-runner connection on an oversized
    single request. The output is identical to embedding all texts at once.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive (got {batch_size})")

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            vectors.extend(_extract_embeddings(backbone.embed(chunk)))
        return vectors

    return _embed
