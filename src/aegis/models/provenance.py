"""Provenance and temporal-metadata models (R1.4, R1.5, R1.11, R5.1, R5.6).

Every stored document carries complete ``Provenance`` (source URL, retrieval
timestamp, document type, jurisdiction, authority tier, SHA-256) plus a history
of deduplicated ``RetrievalEvent``s, and ``TemporalMetadata`` capturing
enactment/amendment dates and in-force status.
"""

from __future__ import annotations

from datetime import datetime
from datetime import date

from pydantic import BaseModel, Field, HttpUrl

from aegis.models.enums import AuthorityTier, DocFormat, DocStatus

__all__ = ["RetrievalEvent", "Provenance", "TemporalMetadata"]

# SHA-256 hex digest pattern: 64 lowercase hexadecimal characters.
_SHA256_PATTERN = r"^[a-f0-9]{64}$"


class RetrievalEvent(BaseModel):
    """A single retrieval of a document, used to track dedup history (R1.11)."""

    source_url: HttpUrl
    retrieval_timestamp: datetime


class Provenance(BaseModel):
    """Provenance metadata recorded for every stored document (R1.4, R1.5).

    A document is only persisted inside a transaction that also writes a
    complete ``Provenance`` record; on incomplete provenance the document is
    discarded (R1.6). Duplicate retrievals (same SHA-256) append to
    ``retrieval_events`` instead of re-storing content (R1.10, R1.11).
    """

    source_url: HttpUrl
    retrieval_timestamp: datetime
    document_type: DocFormat
    jurisdiction: str
    authority_tier: AuthorityTier
    sha256: str = Field(pattern=_SHA256_PATTERN)
    retrieval_events: list[RetrievalEvent] = Field(default_factory=list)


class TemporalMetadata(BaseModel):
    """Sourced temporal values and in-force status (R5.1, R5.6).

    Exact dates are populated only when the source supplies day precision.
    ``last_amended_display`` preserves coarser authoritative values such as
    ``"2024"`` or ``"October 2024"`` without inventing a day for ordering.
    """

    enactment_date: date | None = None
    last_amended_date: date | None = None
    last_amended_display: str | None = None
    status: DocStatus
    missing_temporal_flag: bool = False  # R5.6
