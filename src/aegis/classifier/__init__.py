"""Two-Pass Classifier.

Maps clauses to RDTII indicators via BGE-M3 semantic retrieval (Pass 1) then
Qwen 2.5 chain-of-thought reasoning (Pass 2), emitting confidence, verbatim
quote, matched indicator, and reasoning; emits NO_EVIDENCE when warranted.
Deterministic decoding (temperature 0, fixed seed) for reproducibility.
(Requirements 3, 14.2-14.4, 15.3-15.4)
"""

from aegis.classifier.pass2 import (
    REASONER_ROLE,
    DocumentRef,
    LlmVerdict,
    Pass2Classifier,
    ReasonerBackbone,
    VerdictParseError,
    normalize_finding_type,
    parse_llm_verdict,
)
from aegis.classifier.retrieval import (
    DEFAULT_TOP_K,
    EmbeddingFn,
    IndicatorQuery,
    InMemoryVectorStore,
    Pass1Retriever,
    QdrantVectorStore,
    RetrievedCandidate,
    ScoredHit,
    VectorRecord,
    VectorStore,
    backbone_embedder,
)
from aegis.classifier.translation import (
    DEFAULT_NLLB_MODEL,
    NLLB_LANG_CODES,
    IdentityTranslator,
    NllbTranslator,
    Translator,
    normalize_lang,
)

__all__ = [
    # Pass-1 retrieval
    "DEFAULT_TOP_K",
    "EmbeddingFn",
    "IndicatorQuery",
    "InMemoryVectorStore",
    "Pass1Retriever",
    "QdrantVectorStore",
    "RetrievedCandidate",
    "ScoredHit",
    "VectorRecord",
    "VectorStore",
    "backbone_embedder",
    # Pass-2 reasoning
    "REASONER_ROLE",
    "DocumentRef",
    "LlmVerdict",
    "Pass2Classifier",
    "ReasonerBackbone",
    "VerdictParseError",
    "normalize_finding_type",
    "parse_llm_verdict",
    # Translation (R14.4)
    "DEFAULT_NLLB_MODEL",
    "NLLB_LANG_CODES",
    "IdentityTranslator",
    "NllbTranslator",
    "Translator",
    "normalize_lang",
]
