"""Keyword + BGE-M3 semantic candidate selection for the crawler (R1.3).

When the Discovery Agent crawls a portal it must decide which fetched pages are
*candidate legal documents* worth storing and which are navigation/boilerplate.
The design fixes the rule (design.md §"Discovery Agent" key behaviors):

> Keyword seeding per indicator comes from the Indicator Engine; semantic
> relevance uses BGE-M3 cosine similarity of page text vs. indicator query
> (R1.3).

A page is selected when **either** signal fires:

- **Keyword signal** — any of an indicator's seed keywords occurs in the page's
  title/text (case- and whitespace-insensitive, so the test is robust across the
  multilingual corpus, R14).
- **Semantic signal** — the cosine similarity between the page embedding and an
  indicator's embedding query meets a configurable threshold.

Testability
-----------
The embedding step is injected as an :class:`~aegis.classifier.retrieval.EmbeddingFn`
(BGE-M3 via Ollama in production; any deterministic callable in tests), and when
no embedder is supplied selection degrades gracefully to keyword-only. This
keeps the selector importable and unit-testable without the heavy embedding
model. The minimal :class:`IndicatorSeeds` input mirrors the retrieval module's
``IndicatorQuery`` so the selector does not depend on the richer
``CompiledIndicator`` produced by the Indicator Engine — a compiled indicator is
adapted via :meth:`IndicatorSeeds.from_compiled`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aegis.classifier.retrieval import EmbeddingFn

__all__ = [
    "DEFAULT_SEMANTIC_THRESHOLD",
    "IndicatorSeeds",
    "CandidatePage",
    "CandidateAssessment",
    "CandidateSelector",
]

#: Default cosine-similarity threshold above which a page is a semantic candidate.
DEFAULT_SEMANTIC_THRESHOLD = 0.55


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IndicatorSeeds:
    """The per-indicator signals candidate selection needs for one indicator (R1.3).

    ``keywords`` seed the keyword baseline and ``query_text`` (optional) is the
    indicator's embedding query for the semantic signal. Either may drive a
    selection; an indicator with no ``query_text`` contributes keyword signal
    only. This minimal shape mirrors the retrieval module's ``IndicatorQuery`` so
    the crawler stays decoupled from the Indicator Engine's ``CompiledIndicator``.
    """

    indicator_id: str
    keywords: tuple[str, ...] = ()
    query_text: str | None = None

    @classmethod
    def from_compiled(cls, compiled: Any) -> IndicatorSeeds:
        """Adapt a ``CompiledIndicator`` (or any object exposing the same shape).

        Reads ``indicator_id``, ``indicator.keywords``, and ``embedding_query``
        without importing the Indicator Engine, keeping this module dependency
        free. The compiled indicator's embedding query becomes the semantic seed
        and its keywords become the keyword seed.
        """
        return cls(
            indicator_id=str(compiled.indicator_id),
            keywords=tuple(compiled.indicator.keywords),
            query_text=getattr(compiled, "embedding_query", None) or None,
        )


@dataclass(frozen=True)
class CandidatePage:
    """A fetched page evaluated as a candidate legal document.

    ``content`` is the exact bytes that would be hashed and stored (R1.4); ``url``
    and ``title`` provide the authority-classification and provenance signals;
    ``text`` is the visible text used for keyword and semantic matching.
    """

    url: str
    title: str
    text: str
    content: bytes


@dataclass(frozen=True)
class CandidateAssessment:
    """The selection verdict for one page, with the signals that produced it.

    ``selected`` is ``True`` when the keyword signal fired *or* the best semantic
    score met the threshold. ``matched_indicators`` lists every indicator whose
    keyword or semantic signal matched, so the discovery tags can be recorded.
    """

    page: CandidatePage
    selected: bool
    keyword_hit: bool
    semantic_score: float
    matched_keywords: tuple[str, ...]
    matched_indicators: tuple[str, ...]


# --------------------------------------------------------------------------- #
# Similarity helper
# --------------------------------------------------------------------------- #


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; 0.0 for any empty/zero-magnitude vector."""
    if len(a) != len(b):
        raise ValueError(f"vector dimension mismatch: {len(a)} != {len(b)}")
    if not a:
        return 0.0
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _normalize(text: str) -> str:
    """Collapse whitespace and casefold for tolerant, multilingual matching."""
    return " ".join(text.split()).casefold()


# --------------------------------------------------------------------------- #
# Selector
# --------------------------------------------------------------------------- #


@dataclass
class CandidateSelector:
    """Selects candidate legal documents via keyword + semantic signals (R1.3).

    Parameters
    ----------
    seeds:
        Per-indicator keyword/query seeds (typically one per target indicator).
    embedder:
        Optional batch text-embedding function (BGE-M3 in production). When
        omitted, selection uses the keyword signal only — the semantic score is
        reported as ``0.0`` and never triggers a selection.
    semantic_threshold:
        Minimum cosine similarity for the semantic signal to fire.
    """

    seeds: tuple[IndicatorSeeds, ...] = ()
    embedder: EmbeddingFn | None = None
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD
    _semantic_seeds: tuple[IndicatorSeeds, ...] = field(
        default_factory=tuple, init=False, repr=False
    )
    _all_keywords: tuple[str, ...] = field(
        default_factory=tuple, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.seeds = tuple(self.seeds)
        self._semantic_seeds = tuple(s for s in self.seeds if s.query_text)
        seen: dict[str, None] = {}
        for seed in self.seeds:
            for kw in seed.keywords:
                if kw and kw.strip():
                    seen.setdefault(kw, None)
        self._all_keywords = tuple(seen)

    def select(self, pages: Sequence[CandidatePage]) -> list[CandidateAssessment]:
        """Assess every page, returning one :class:`CandidateAssessment` each.

        Keyword matching is exact (normalized, case-insensitive) substring
        containment. The semantic score for a page is the maximum cosine
        similarity across all indicator embedding queries; a page is selected if
        any keyword matched or that maximum meets ``semantic_threshold``.
        """
        pages = list(pages)
        if not pages:
            return []

        page_vectors, query_vectors = self._embed(pages)

        assessments: list[CandidateAssessment] = []
        for index, page in enumerate(pages):
            normalized = _normalize(f"{page.title} {page.text}")
            matched_keywords = tuple(
                kw for kw in self._all_keywords if _normalize(kw) in normalized
            )
            matched_indicators: set[str] = set()
            for seed in self.seeds:
                if any(_normalize(kw) in normalized for kw in seed.keywords):
                    matched_indicators.add(seed.indicator_id)

            semantic_score = 0.0
            if page_vectors is not None and query_vectors is not None:
                for seed_index, seed in enumerate(self._semantic_seeds):
                    similarity = _cosine_similarity(
                        page_vectors[index], query_vectors[seed_index]
                    )
                    semantic_score = max(semantic_score, similarity)
                    if similarity >= self.semantic_threshold:
                        matched_indicators.add(seed.indicator_id)

            keyword_hit = bool(matched_keywords)
            selected = keyword_hit or semantic_score >= self.semantic_threshold
            assessments.append(
                CandidateAssessment(
                    page=page,
                    selected=selected,
                    keyword_hit=keyword_hit,
                    semantic_score=semantic_score,
                    matched_keywords=matched_keywords,
                    matched_indicators=tuple(sorted(matched_indicators)),
                )
            )
        return assessments

    def _embed(
        self, pages: Sequence[CandidatePage]
    ) -> tuple[list[list[float]] | None, list[list[float]] | None]:
        """Embed page texts and indicator queries in two batches, or return Nones.

        Returns ``(None, None)`` when no embedder is configured or there are no
        semantic seeds, so the caller falls back to keyword-only selection.
        """
        if self.embedder is None or not self._semantic_seeds:
            return None, None
        page_vectors = self.embedder([p.text for p in pages])
        query_vectors = self.embedder(
            [s.query_text or "" for s in self._semantic_seeds]
        )
        if len(page_vectors) != len(pages):
            raise ValueError(
                "embedder returned a different number of page vectors than inputs "
                f"({len(page_vectors)} != {len(pages)})"
            )
        if len(query_vectors) != len(self._semantic_seeds):
            raise ValueError(
                "embedder returned a different number of query vectors than seeds "
                f"({len(query_vectors)} != {len(self._semantic_seeds)})"
            )
        return page_vectors, query_vectors
