"""Active Learning Module.

Persists human label corrections (clause text, original/corrected label,
jurisdiction, reviewer) with a pgvector embedding and supplies the most relevant
ones as few-shot examples to subsequent classifications. No model retraining; on
empty/failed retrieval it falls back to configured defaults without blocking.
(Requirement 13)
"""

from aegis.learning.corrections import (
    DEFAULT_FEW_SHOT_LIMIT,
    ActiveLearningModule,
    BackboneEmbedder,
    Correction,
    CorrectionExample,
    CorrectionRepository,
    Embedder,
    EmbeddingBackbone,
    InMemoryCorrectionRepository,
    PostgresCorrectionRepository,
    cosine_similarity,
)

__all__ = [
    "ActiveLearningModule",
    "BackboneEmbedder",
    "Correction",
    "CorrectionExample",
    "CorrectionRepository",
    "Embedder",
    "EmbeddingBackbone",
    "InMemoryCorrectionRepository",
    "PostgresCorrectionRepository",
    "cosine_similarity",
    "DEFAULT_FEW_SHOT_LIMIT",
]
