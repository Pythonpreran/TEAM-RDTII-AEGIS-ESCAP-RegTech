"""Finding, citation, and verification models (R3.3-R3.8, R8.8, R11.5, R14.3, R15.5).

These are the canonical export-facing schemas (R11.5 — matches the hackathon
output sample in ``MASTER_PLAN.md`` §Q4). Runtime validation of :class:`Finding`
is itself part of the anti-hallucination guarantee: an invalid positive finding
(verbatim quote shorter than 20 words, or sub-threshold confidence) cannot be
constructed, and a ``NO_EVIDENCE`` result can never carry positive confidence.

:class:`CandidateFinding` is the pre-verification counterpart that flows into the
Anti-Hallucination Framework: it carries the same content fields but omits the
human sign-off and relaxes the positive/no-evidence invariants (those gates are
applied by the framework, not at construction time).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator

from aegis.models.enums import AuthorityTier

__all__ = [
    "FindingType",
    "VerificationPath",
    "Citation",
    "HumanSignoff",
    "CandidateFinding",
    "Finding",
]

# SHA-256 hex digest pattern: 64 lowercase hexadecimal characters.
_SHA256_PATTERN = r"^[a-f0-9]{64}$"

# A Verbatim_Quote for a positive finding must be at least 20 words (R3.4).
_MIN_VERBATIM_WORDS = 20

# Confidence band floor: findings below 0.6 are rejected (R8.8).
_MIN_POSITIVE_CONFIDENCE = 0.6


class FindingType(str, Enum):
    """The kind of classification result a finding represents (R3.3, R3.8, R6.5)."""

    POSITIVE = "POSITIVE"  # evidence found mapping a clause to an indicator
    NO_EVIDENCE = "NO_EVIDENCE"  # candidate clause holds no evidence (R3.8)
    NO_EVIDENCE_FOUND = "NO_EVIDENCE_FOUND"  # confirmed absence of regulation (R6.5)


class VerificationPath(BaseModel):
    """Dual-path verification outcome recorded for every finding (R8.4, R15.5).

    Captures the independent LLM and keyword/regex baseline results plus whether
    they agree. ``llm_found`` true with ``keyword_baseline_found`` false is the
    disagreement case flagged for human review (R8.5).
    """

    llm_found: bool
    keyword_baseline_found: bool
    paths_agree: bool


class Citation(BaseModel):
    """An exact, traceable citation into a stored source document (R3.4, R11.3, R15.1).

    Character offsets refer to the source document's canonical normalized buffer
    so the cited text can be re-sliced verbatim (never LLM-regenerated). The
    SHA-256 binds the citation to the exact stored content.
    """

    document_title: str
    source_url: HttpUrl
    retrieval_timestamp: datetime
    document_sha256: str = Field(pattern=_SHA256_PATTERN)
    law_number: str | None = None  # law number/reference, e.g. "Act 709", "BE 2562"
    article: str | None = None
    section: str | None = None
    paragraph: str | None = None
    page: int | None = Field(default=None, ge=1)  # page for Location Reference
    char_offset_start: int = Field(ge=0)
    char_offset_end: int = Field(ge=0)
    authority_tier: AuthorityTier

    @model_validator(mode="after")
    def _offsets_ordered(self) -> "Citation":
        """The end offset must never precede the start offset (R15.1)."""
        if self.char_offset_end < self.char_offset_start:
            raise ValueError(
                "char_offset_end must be >= char_offset_start "
                f"(got start={self.char_offset_start}, end={self.char_offset_end})"
            )
        return self


class HumanSignoff(BaseModel):
    """A recorded human-reviewer decision on a finding (R8.11, R10.6).

    The presence of a sign-off is the single chokepoint that makes a finding
    exportable (R8.12, R11.4); its absence blocks export.
    """

    reviewer_id: str
    decision: Literal["APPROVE", "REJECT", "FLAG", "EDIT"]
    timestamp: datetime


class _FindingBase(BaseModel):
    """Content fields shared by :class:`CandidateFinding` and :class:`Finding`.

    Holds everything the Classifier produces at evaluation time. The original
    ``verbatim_text`` is preserved in the source language (R14.3) and
    ``verbatim_text_translation`` carries the English rendering for non-English
    findings (R14.4).
    """

    jurisdiction: str
    indicator: str  # e.g. "6.4"
    finding: FindingType
    confidence: float = Field(ge=0.0, le=1.0)  # R3.3
    citation: Citation
    verbatim_text: str  # >=20 words for POSITIVE (R3.4); original language (R14.3)
    verbatim_text_translation: str | None = None  # English translation (R14.4)
    language: str = "en"  # ISO 639-1 of verbatim_text; en|th|pt|hi (R14.1)
    reasoning: str  # one-sentence reasoning statement (R3.5)
    cross_references: list[str] = Field(default_factory=list)
    amendment_note: str | None = None  # R5.7
    # Sourced Last Amended display preserving the source's available precision
    # (e.g. "2024", "October 2024", or an exact ISO date). ``None`` remains
    # blank in export; enactment dates and temporal status are never fallbacks.
    last_amended: str | None = None
    discovery_tags: list[str] = Field(default_factory=list)  # R11.3
    # Discovery classification surfaced as its own export column (MASTER_PLAN 0.4
    # item 5 / 0.5): "NEW" (found beyond the known-provision baseline) or "KNOWN"
    # (already in the provided baseline). ``None`` until the Discovery-Tag agent
    # classifies the finding. The single biggest accuracy-score differentiator.
    discovery_tag: Literal["NEW", "KNOWN"] | None = None
    # Regulatory coverage of the cited measure, per the ESCAP data-collection
    # format guide ("Format requirements: Act and/or practice & Coverage"):
    # "Horizontal" when the measure applies to all sectors, otherwise "Sectoral".
    # ``None`` until set; coverage is a JSON-only extra because the official CSV
    # schema is exactly 13 columns and has no Coverage column (never fabricated).
    coverage: Literal["Horizontal", "Sectoral"] | None = None


class CandidateFinding(_FindingBase):
    """Pre-verification finding flowing into the Anti-Hallucination Framework.

    Same content fields as :class:`Finding` but without a human sign-off, and
    with the positive/no-evidence invariants relaxed: the verbatim-length,
    confidence-band, and authority gates are enforced by the framework rather
    than at construction time. ``temporal_status`` and ``verification_path`` are
    populated by downstream pipeline stages, so they are optional here.
    """

    temporal_status: str = ""  # filled by the Temporal Agent
    verification_path: VerificationPath | None = None  # filled by Layer 3 (R15.5)


class Finding(_FindingBase):
    """A verified, export-facing finding (R11.5 — canonical citation schema).

    Construction enforces the core anti-hallucination invariants: a ``POSITIVE``
    finding must carry a verbatim quote of at least 20 words (R3.4) and a
    confidence of at least 0.6 (R8.8), while a ``NO_EVIDENCE`` result must carry
    a confidence of exactly 0.0 (R3.8). Non-English positive findings must supply
    an English translation alongside the original quote (R14.3, R14.4).
    """

    temporal_status: str  # e.g. "CURRENT (amended 2020)"
    verification_path: VerificationPath  # R15.5
    human_signoff: HumanSignoff | None = None  # None => not exportable (R8.12, R11.4)

    @property
    def is_exportable(self) -> bool:
        """A finding is exportable iff it has a recorded human sign-off (R8.12, R11.4)."""
        return self.human_signoff is not None

    @model_validator(mode="after")
    def _validate_finding_invariants(self) -> "Finding":
        """Enforce the construction-time anti-hallucination invariants."""
        if self.finding == FindingType.POSITIVE:
            word_count = len(self.verbatim_text.split())
            if word_count < _MIN_VERBATIM_WORDS:  # R3.4
                raise ValueError(
                    "POSITIVE finding requires a verbatim quote of at least "
                    f"{_MIN_VERBATIM_WORDS} words (got {word_count})"
                )
            if self.confidence < _MIN_POSITIVE_CONFIDENCE:  # R8.8
                raise ValueError(
                    "POSITIVE finding requires confidence >= "
                    f"{_MIN_POSITIVE_CONFIDENCE} (got {self.confidence})"
                )

        if self.finding == FindingType.NO_EVIDENCE and self.confidence != 0.0:  # R3.8
            raise ValueError(
                "NO_EVIDENCE finding requires confidence == 0.0 "
                f"(got {self.confidence})"
            )

        # Non-English positive findings must provide an English translation
        # alongside the original-language verbatim quote (R14.3, R14.4).
        if (
            self.finding == FindingType.POSITIVE
            and self.language.lower() != "en"
            and not (self.verbatim_text_translation or "").strip()
        ):
            raise ValueError(
                "non-English POSITIVE finding requires an English "
                "verbatim_text_translation (R14.3, R14.4)"
            )

        return self
