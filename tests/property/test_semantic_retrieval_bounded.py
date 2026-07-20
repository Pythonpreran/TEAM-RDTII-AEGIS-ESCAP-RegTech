"""Property test for bounded Pass-1 semantic retrieval.

Feature: rdtii-aegis, Property 10

Property 10: Semantic retrieval is bounded.
*For any* set of clauses and any indicator, Pass-1 retrieval returns
``min(10, number_of_clauses)`` candidate clauses, with stable
``(-score, clause_id)`` tie-breaking.

**Validates: Requirements 3.1**

The :class:`~aegis.classifier.retrieval.Pass1Retriever` is exercised against an
in-memory vector store (:class:`~aegis.classifier.retrieval.InMemoryVectorStore`)
and deterministic, dependency-free embedding functions, so the property is
proven without a live Qdrant server or an Ollama backbone:

- ``_hash_embedder`` maps text to a content-derived vector, giving varied
  similarity scores -- this drives the headline boundedness check.
- ``_constant_embedder`` maps every text to the same vector, forcing an
  all-ties scenario -- this proves tie-breaking is deterministic and resolves
  by ascending ``clause_id`` exactly as the retriever documents (R15.3, R15.4).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.classifier.retrieval import (
    DEFAULT_TOP_K,
    IndicatorQuery,
    InMemoryVectorStore,
    Pass1Retriever,
)
from aegis.models.document import Clause

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Embedding dimensionality used by the deterministic test embedders. Both the
# clause and the indicator query are embedded into the same dimension so cosine
# similarity is always well defined.
_DIM = 8


def _hash_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Deterministically map each text to a content-derived dense vector.

    Identical text always yields the identical vector (so re-runs are stable),
    while different text generally yields different vectors (so similarity
    scores vary). This makes the boundedness property meaningful without
    depending on a real embedding model.
    """
    vectors: list[list[float]] = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vectors.append([digest[i % len(digest)] / 255.0 for i in range(_DIM)])
    return vectors


def _constant_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same non-zero vector, forcing all-equal scores.

    Used to construct a worst-case tie scenario in which every clause is exactly
    as similar to the query as every other, so the deterministic
    ``(-score, clause_id)`` tie-break is the only thing ordering the results.
    """
    return [[1.0] * _DIM for _ in texts]


@st.composite
def clause_sets(draw: st.DrawFn, *, min_size: int = 0, max_size: int = 25) -> list[Clause]:
    """Generate a set of clauses with distinct content-addressed ids.

    Each clause gets a unique ``path`` segment and a unique starting offset, so
    every ``clause_id`` (a hash of document_id/path/offsets) is distinct and the
    candidate pool size ``n`` equals the number of generated clauses. The size
    range spans both sides of the top-k boundary (``DEFAULT_TOP_K == 10``) so
    examples exercise ``n < 10``, ``n == 10`` and ``n > 10``.
    """
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    clauses: list[Clause] = []
    for i in range(n):
        text = draw(st.text(min_size=0, max_size=40))
        span = draw(st.integers(min_value=0, max_value=5))
        clauses.append(
            Clause.create(
                document_id="doc-1",
                path=[f"S.{i}"],
                text=text,
                char_offset_start=i,
                char_offset_end=i + span,
                language="en",
            )
        )
    return clauses


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(clauses=clause_sets(), query_text=st.text(min_size=1, max_size=40))
def test_pass1_retrieval_is_bounded(clauses: list[Clause], query_text: str) -> None:
    """Pass-1 retrieval returns exactly ``min(10, n)`` distinct candidates.

    Feature: rdtii-aegis, Property 10
    **Validates: Requirements 3.1**
    """
    retriever = Pass1Retriever(embedder=_hash_embedder, store=InMemoryVectorStore())
    # top_k is the production default (10) per R3.1 / DEFAULT_TOP_K.
    assert retriever.top_k == DEFAULT_TOP_K

    n = retriever.index_clauses(clauses)
    assert n == len({c.clause_id for c in clauses}) == len(clauses)

    result = retriever.retrieve(IndicatorQuery.from_text("ind-1", query_text))
    expected = min(DEFAULT_TOP_K, n)

    # Bounded: the count is exactly min(10, n) and never exceeds either bound.
    assert len(result) == expected
    assert len(result) <= DEFAULT_TOP_K
    assert len(result) <= n

    # Every candidate is a distinct, genuinely-indexed clause (no fabrication).
    returned_ids = [c.clause.clause_id for c in result]
    assert len(set(returned_ids)) == len(returned_ids)
    assert set(returned_ids) <= {c.clause_id for c in clauses}


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(clauses=clause_sets(min_size=1), query_text=st.text(min_size=1, max_size=40))
def test_pass1_retrieval_tie_breaking_is_stable(
    clauses: list[Clause], query_text: str
) -> None:
    """Tied similarity scores resolve deterministically by ascending clause_id.

    Feature: rdtii-aegis, Property 10
    **Validates: Requirements 3.1**
    """
    retriever = Pass1Retriever(embedder=_constant_embedder, store=InMemoryVectorStore())
    n = retriever.index_clauses(clauses)
    query = IndicatorQuery.from_text("ind-1", query_text)

    first = retriever.retrieve(query)
    second = retriever.retrieve(query)

    first_ids = [c.clause.clause_id for c in first]
    second_ids = [c.clause.clause_id for c in second]

    # Still bounded under a pure-tie scenario.
    limit = min(DEFAULT_TOP_K, n)
    assert len(first) == limit

    # The constant embedder makes every score identical -> a pure tie.
    assert len({round(c.score, 12) for c in first}) <= 1

    # Repeatable: identical ordering on every run (R15.4).
    assert first_ids == second_ids

    # Deterministic resolution: ties broken by ascending clause_id, so the
    # bounded result is the smallest clause_ids in sorted order (R15.3).
    expected_ids = sorted(c.clause_id for c in clauses)[:limit]
    assert first_ids == expected_ids
