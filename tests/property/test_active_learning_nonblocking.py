"""Property test for non-blocking active learning.

Feature: rdtii-aegis, Property 40

Property 40: Active learning never blocks classification.
*For any* correction-retrieval outcome that is empty or fails, classification
proceeds using the configured default few-shot examples and never raises or
blocks.

**Validates: Requirements 13.4**

Requirement 13.4 mandates that if correction retrieval returns no results *or*
fails, the Active Learning Module proceeds with the configured default few-shot
examples without blocking classification. This test drives
:meth:`ActiveLearningModule.retrieve_few_shots` (and the prompt builders that
sit on top of it) through every empty/failed retrieval outcome and asserts that

  * the call never raises, and
  * the returned few-shots are exactly the configured defaults (always usable).

The input space is deliberately constrained to the failure/empty cases the
property is about: an embedder that raises, a repository whose similarity search
raises (a stand-in for a database error), and repositories that legitimately
return no rows. The successful non-empty path is covered by Property 39.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.learning import (
    ActiveLearningModule,
    Correction,
    CorrectionExample,
    InMemoryCorrectionRepository,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Width of the fake embedding vectors (small for speed; the non-blocking
# property is independent of the embedding dimensionality).
_EMBED_DIM = 8


class _DeterministicEmbedder:
    """A pure, deterministic stand-in for the BGE-M3 embedder.

    Maps text to a fixed-length vector derived from its SHA-256 digest, so equal
    text always embeds identically. Used for the cases where embedding itself
    succeeds but retrieval is empty or the repository raises.
    """

    def embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i % len(digest)] / 255.0 for i in range(_EMBED_DIM)]


class _RaisingEmbedder:
    """An embedder that always fails (e.g. Ollama unreachable / bad response)."""

    def embed(self, text: str) -> list[float]:
        raise RuntimeError("embedding backbone unavailable")


class _RaisingRepository:
    """A repository whose similarity search always fails (e.g. DB/pgvector error)."""

    def add(self, correction: Correction, embedding: Sequence[float]) -> Correction:
        raise RuntimeError("correction store unavailable")

    def top_k_by_cosine(
        self, embedding: Sequence[float], k: int
    ) -> list[Correction]:
        raise RuntimeError("correction store unavailable")


class _EmptyRepository:
    """A repository that succeeds but always returns no matching corrections."""

    def add(self, correction: Correction, embedding: Sequence[float]) -> Correction:
        return correction

    def top_k_by_cosine(
        self, embedding: Sequence[float], k: int
    ) -> list[Correction]:
        return []


@st.composite
def correction_examples(draw: st.DrawFn) -> CorrectionExample:
    """Generate arbitrary configured default few-shot examples."""
    field = st.text(min_size=1, max_size=24)
    return CorrectionExample(
        clause_text=draw(st.text(max_size=120)),
        original_label=draw(field),
        corrected_label=draw(field),
    )


def _empty_or_failed_modules(
    defaults: Sequence[CorrectionExample],
) -> st.SearchStrategy[ActiveLearningModule]:
    """Strategy over modules whose retrieval is guaranteed empty or failing.

    Covers every Requirement-13.4 trigger:
      * embedding failure (raising embedder, with any repository),
      * repository/similarity-search failure (raising repository), and
      * a legitimately empty result set (empty fakes + a fresh in-memory store).
    """

    def with_raising_embedder() -> ActiveLearningModule:
        return ActiveLearningModule(
            _EmptyRepository(), _RaisingEmbedder(), default_few_shots=defaults
        )

    def with_raising_repository() -> ActiveLearningModule:
        return ActiveLearningModule(
            _RaisingRepository(), _DeterministicEmbedder(), default_few_shots=defaults
        )

    def with_empty_repository() -> ActiveLearningModule:
        return ActiveLearningModule(
            _EmptyRepository(), _DeterministicEmbedder(), default_few_shots=defaults
        )

    def with_empty_inmemory() -> ActiveLearningModule:
        return ActiveLearningModule(
            InMemoryCorrectionRepository(),
            _DeterministicEmbedder(),
            default_few_shots=defaults,
        )

    return st.sampled_from(
        [
            with_raising_embedder,
            with_raising_repository,
            with_empty_repository,
            with_empty_inmemory,
        ]
    ).map(lambda factory: factory())


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    defaults=st.lists(correction_examples(), max_size=5),
    clause_text=st.text(max_size=200),
    k=st.integers(min_value=-3, max_value=10),
    data=st.data(),
)
def test_active_learning_never_blocks_classification(
    defaults: list[CorrectionExample],
    clause_text: str,
    k: int,
    data: st.DataObject,
) -> None:
    """Empty/failed retrieval never raises and yields the configured defaults.

    Feature: rdtii-aegis, Property 40
    **Validates: Requirements 13.4**
    """
    module = data.draw(_empty_or_failed_modules(defaults))

    # Retrieval must not raise, regardless of embedding/repository failure or an
    # empty result set, and must fall back to exactly the configured defaults.
    few_shots = module.retrieve_few_shots(clause_text, k)
    assert few_shots == list(defaults)

    # The downstream prompt builders that consume retrieval must also never block
    # and must always produce a usable (string) prompt for classification.
    prompt = module.build_few_shot_prompt(clause_text, k)
    assert isinstance(prompt, str)
    if not defaults:
        # No defaults configured -> an empty, still-valid prompt block.
        assert prompt == ""
