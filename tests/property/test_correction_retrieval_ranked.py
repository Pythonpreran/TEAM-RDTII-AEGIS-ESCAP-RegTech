"""Property test for ranked correction retrieval and few-shot injection.

Feature: rdtii-aegis, Property 39

Property 39: Correction retrieval is ranked and injected.
*For any* clause and any store of corrections, retrieval returns the top-k
corrections ordered by descending semantic (cosine) similarity, and the
retrieved corrections appear as few-shot examples in the constructed
classification prompt.

**Validates: Requirements 13.2, 13.3**

The Active Learning Module's real retrieval path is exercised end to end:
corrections are persisted in the in-memory repository with explicit embeddings,
a deterministic fake embedder fixes the query embedding, and
``retrieve_few_shots`` / ``build_few_shot_prompt`` are driven over arbitrary
stores. We assert (a) the returned examples are exactly the top-k corrections in
strictly non-increasing cosine-similarity order (with the module's stable
insertion-id tie-break) — proving retrieval is *ranked* by similarity (R13.2),
and (b) every retrieved correction's clause text and both labels are present in
the constructed prompt — proving the retrieved corrections are *injected* as
few-shot examples (R13.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.learning import (
    ActiveLearningModule,
    Correction,
    InMemoryCorrectionRepository,
    cosine_similarity,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100


class _FixedEmbedder:
    """Embedder that returns one fixed query vector regardless of input text.

    The query embedding is what retrieval ranks corrections against, so fixing it
    lets the test control similarity ordering precisely while still driving the
    module's real embed -> retrieve -> format code path.
    """

    def __init__(self, vector: list[float]) -> None:
        self._vector = [float(x) for x in vector]

    def embed(self, text: str) -> list[float]:  # noqa: ARG002 - text irrelevant here
        return list(self._vector)


@dataclass(frozen=True)
class _Stored:
    """A correction destined for the store together with its clause embedding."""

    clause_text: str
    original_label: str
    corrected_label: str
    embedding: list[float]


_finite = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)


def _label() -> st.SearchStrategy[str]:
    """Indicator-style labels such as ``6.2`` / ``7.4`` (RDTII pillar.sub)."""
    return st.builds(
        lambda a, b: f"{a}.{b}",
        st.integers(min_value=1, max_value=9),
        st.integers(min_value=0, max_value=9),
    )


@st.composite
def store_and_query(
    draw: st.DrawFn,
) -> tuple[list[_Stored], list[float], int]:
    """Generate a correction store, a query embedding, and a retrieval k.

    All embeddings share one drawn dimension so cosine similarity is defined.
    Clause texts are made unique by index so each retrieved example maps back to
    exactly one stored correction unambiguously.
    """
    dim = draw(st.integers(min_value=1, max_value=8))
    vector = st.lists(_finite, min_size=dim, max_size=dim)

    count = draw(st.integers(min_value=0, max_value=12))
    stored: list[_Stored] = []
    for index in range(count):
        body = draw(st.text(min_size=0, max_size=24))
        stored.append(
            _Stored(
                clause_text=f"[c{index}] {body}",
                original_label=draw(_label()),
                corrected_label=draw(_label()),
                embedding=draw(vector),
            )
        )

    query = draw(vector)
    k = draw(st.integers(min_value=1, max_value=15))
    return stored, query, k


def _build_module(
    stored: list[_Stored], query: list[float]
) -> ActiveLearningModule:
    """Persist ``stored`` corrections and wire up the module with a fixed query."""
    repository = InMemoryCorrectionRepository()
    for item in stored:
        repository.add(
            Correction(
                clause_text=item.clause_text,
                original_label=item.original_label,
                corrected_label=item.corrected_label,
                jurisdiction="XX",
                reviewer_id="reviewer-1",
            ),
            item.embedding,
        )
    return ActiveLearningModule(repository, _FixedEmbedder(query))


def _expected_top_k(
    stored: list[_Stored], query: list[float], k: int
) -> list[_Stored]:
    """Reference ranking: descending cosine similarity, insertion-id tie-break.

    Uses the module's own ``cosine_similarity`` so the reference scores match the
    repository's bit-for-bit, isolating the property under test from float drift.
    """
    scored = [
        (cosine_similarity(query, item.embedding), index, item)
        for index, item in enumerate(stored)
    ]
    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    return [item for _, _, item in scored[:k]]


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(case=store_and_query())
def test_correction_retrieval_is_ranked_and_injected(
    case: tuple[list[_Stored], list[float], int],
) -> None:
    """Retrieval is ranked by cosine similarity and injected as few-shots.

    Feature: rdtii-aegis, Property 39
    **Validates: Requirements 13.2, 13.3**
    """
    stored, query, k = case
    module = _build_module(stored, query)

    # The clause text is irrelevant to ranking here: the fixed embedder maps any
    # clause to the same query embedding, so the store's vectors decide the order.
    examples = module.retrieve_few_shots("current clause", k)

    expected = _expected_top_k(stored, query, k)

    # --- Ranked retrieval (R13.2) -----------------------------------------
    # The retrieved set is exactly the top-k corrections in the module's order.
    assert len(examples) == min(k, len(stored))
    assert [(e.clause_text, e.original_label, e.corrected_label) for e in examples] == [
        (s.clause_text, s.original_label, s.corrected_label) for s in expected
    ]

    # Similarity scores are non-increasing down the returned ranking.
    embedding_by_text = {s.clause_text: s.embedding for s in stored}
    scores = [
        cosine_similarity(query, embedding_by_text[e.clause_text]) for e in examples
    ]
    assert all(earlier >= later for earlier, later in zip(scores, scores[1:])), scores

    # --- Few-shot injection (R13.3) ---------------------------------------
    # Every retrieved correction surfaces in the constructed classification
    # prompt as a few-shot example (clause text plus both labels).
    prompt = module.build_few_shot_prompt("current clause", k)
    for example in examples:
        assert example.clause_text in prompt
        assert example.original_label in prompt
        assert example.corrected_label in prompt
    if examples:
        assert "few-shot" in prompt.lower() or "corrections" in prompt.lower()
