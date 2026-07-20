"""Property test for corrections round-trip persistence.

Feature: rdtii-aegis, Property 38

Property 38: Corrections persist round-trip.
*For any* human correction, storing then reading returns the clause text, original
label, corrected label, jurisdiction, and reviewer identifier intact.

**Validates: Requirements 13.1**

A correction is recorded through the :class:`ActiveLearningModule` (which embeds
the clause and persists it via the injected :class:`CorrectionRepository`) and
then read back through the same repository's cosine-retrieval path. The five
Requirement-13.1 fields -- clause text, original label, corrected label,
jurisdiction, and reviewer identifier -- must survive the round trip unchanged.
The store is exercised with an in-memory repository and a deterministic fake
embedder so the property runs without a live PostgreSQL/pgvector backend.
"""

from __future__ import annotations

import hashlib

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.learning import (
    ActiveLearningModule,
    Correction,
    InMemoryCorrectionRepository,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Dimensionality of the fake embedding vectors (kept small for speed; the
# round-trip property is independent of the embedding width).
_EMBED_DIM = 8


class _DeterministicEmbedder:
    """A pure, deterministic stand-in for the BGE-M3 embedder.

    Maps text to a fixed-length vector derived from its SHA-256 digest, so equal
    text always embeds identically. The exact vector is irrelevant to the
    round-trip property -- only persistence and read-back of the stored fields
    is under test -- but determinism keeps retrieval stable.
    """

    def embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i % len(digest)] / 255.0 for i in range(_EMBED_DIM)]


@st.composite
def corrections(draw: st.DrawFn) -> Correction:
    """Generate arbitrary human corrections covering the Requirement-13.1 fields.

    Clause text may be empty or contain arbitrary unicode (real clauses are
    multilingual); labels, jurisdiction, and reviewer identifier are non-empty
    free-form strings, matching what a reviewer action could supply.
    """
    field = st.text(min_size=1, max_size=32)
    return Correction(
        clause_text=draw(st.text(max_size=200)),
        original_label=draw(field),
        corrected_label=draw(field),
        jurisdiction=draw(field),
        reviewer_id=draw(field),
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(correction=corrections())
def test_corrections_persist_round_trip(correction: Correction) -> None:
    """Storing then reading a correction returns all five fields intact.

    Feature: rdtii-aegis, Property 38
    **Validates: Requirements 13.1**
    """
    repository = InMemoryCorrectionRepository()
    embedder = _DeterministicEmbedder()
    module = ActiveLearningModule(repository, embedder)

    stored = module.record_correction(correction)

    # Persistence assigns an id; the five reviewer-supplied fields are unchanged.
    assert stored.correction_id is not None
    assert stored.clause_text == correction.clause_text
    assert stored.original_label == correction.original_label
    assert stored.corrected_label == correction.corrected_label
    assert stored.jurisdiction == correction.jurisdiction
    assert stored.reviewer_id == correction.reviewer_id

    # Read back through the repository's cosine-retrieval path, then locate the
    # row we just stored by its assigned id.
    query_embedding = embedder.embed(correction.clause_text)
    retrieved = repository.top_k_by_cosine(query_embedding, k=1)
    assert len(retrieved) == 1

    read_back = retrieved[0]
    assert read_back.correction_id == stored.correction_id
    assert read_back.clause_text == correction.clause_text
    assert read_back.original_label == correction.original_label
    assert read_back.corrected_label == correction.corrected_label
    assert read_back.jurisdiction == correction.jurisdiction
    assert read_back.reviewer_id == correction.reviewer_id
