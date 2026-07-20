"""Authoritative local source metadata and jurisdiction safeguards.

Known bundled laws are identified from extracted content (or an exact bundled
file hash), never from a filename supplied by the caller.  The Round-1 ESCAP
inventory supplies display metadata; unknown or ambiguous content stays
unresolved and is never relabelled as the requested economy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class SourceMetadata:
    jurisdiction: str
    law_name: str
    source_url: str
    source_reference_type: Literal["official_government", "escap_inventory"]
    law_number: str | None = None
    enactment_date: date | None = None
    last_amended_date: date | None = None
    last_amended_display: str | None = None


@dataclass(frozen=True)
class _KnownSource:
    metadata: SourceMetadata
    content_cues: tuple[re.Pattern[str], ...]
    bundled_sha256: frozenset[str]


KNOWN_SAMPLE_SOURCES: tuple[_KnownSource, ...] = (
    _KnownSource(
        metadata=SourceMetadata(
            jurisdiction="Malaysia",
            law_name="Personal Data Protection Act (Act 709) 2010",
            law_number="Act 709",
            # No exact official-government URL is established in the local
            # inventory; retain its authoritative ESCAP source reference.
            source_url="https://mohre.um.edu.my/img/files/Personal%20Data%20Protection%20(PDPA)%20Act%202010.pdf",
            source_reference_type="escap_inventory",
            enactment_date=date(2010, 6, 2),  # exact Royal Assent date in PDF
            last_amended_display="2024",
        ),
        content_cues=(
            re.compile(r"\blaws\s+of\s+malaysia\b", re.I),
            re.compile(r"\bact\s+709\b", re.I),
            re.compile(r"\bpersonal\s+data\s+protection\s+act\s+2010\b", re.I),
        ),
        bundled_sha256=frozenset(
            {"6d3bcc0e5cdadcbccd7cd2efdb7edf46d5c900636f5206637f41dec28d0fc0c1"}
        ),
    ),
    _KnownSource(
        metadata=SourceMetadata(
            jurisdiction="Singapore",
            law_name="Telecommunications Act 1999 (Chapter 323)",
            law_number="Chapter 323",
            source_url="https://sso.agc.gov.sg/Act/TA1999",
            source_reference_type="official_government",
            last_amended_display="December 2021",
        ),
        content_cues=(
            re.compile(r"\bsingapore\s+statutes\s+online\b", re.I),
            re.compile(r"\btelecommunications\s+act\s+1999\b", re.I),
        ),
        bundled_sha256=frozenset(
            {"63f2729d616b6ce9d58e7ca83b233623509a03738cc606174237af6fb65c420a"}
        ),
    ),
    _KnownSource(
        metadata=SourceMetadata(
            jurisdiction="Australia",
            law_name="Criminal Code Act 1995 (Act 12 of 1995)",
            law_number="Act 12 of 1995",
            source_url="https://www.legislation.gov.au/C2004A04868/latest/versions",
            source_reference_type="official_government",
            last_amended_display="October 2024",
        ),
        content_cues=(
            re.compile(r"\boffice\s+of\s+parliamentary\s+counsel\s*,?\s*canberra\b", re.I),
            re.compile(r"\bcriminal\s+code\s+act\s+1995\b", re.I),
            re.compile(r"\bno\.\s*12\s*,\s*1995\b", re.I),
        ),
        bundled_sha256=frozenset(
            {"2d4adb1996810f3f602793c4f9605fd678ad382159c562ce56b116f4bcc813e5"}
        ),
    ),
)


def resolve_source_metadata(
    path: Path,
    *,
    title_hint: str = "",
    extracted_text: str = "",
    content_sha256: str | None = None,
) -> SourceMetadata | None:
    """Resolve a known source only from content-bound identity evidence.

    ``path`` and ``title_hint`` remain accepted for API compatibility and audit
    context, but are intentionally not identity evidence: files can be renamed.
    A unique full content-signature match or an exact bundled-file SHA-256 match
    is required. Ambiguous or unknown content returns ``None``.
    """
    del path, title_hint
    digest = (content_sha256 or "").casefold()
    hash_matches = [
        source.metadata
        for source in KNOWN_SAMPLE_SOURCES
        if digest and digest in source.bundled_sha256
    ]
    if len(hash_matches) == 1:
        return hash_matches[0]
    if len(hash_matches) > 1:
        return None

    normalized = " ".join(extracted_text.split())
    cue_matches = [
        source.metadata
        for source in KNOWN_SAMPLE_SOURCES
        if normalized and all(cue.search(normalized) for cue in source.content_cues)
    ]
    return cue_matches[0] if len(cue_matches) == 1 else None


def jurisdiction_matches(requested: str, detected: str) -> bool:
    """Case/whitespace-insensitive equality for explicit jurisdiction checks."""
    norm = lambda value: " ".join(value.split()).casefold()
    return norm(requested) == norm(detected)
