"""Multi-law volume splitting (R2.5 — consolidated-volume support).

A consolidated *volume* bundles several distinct laws into one source file
(e.g. a country's "Volume 1" of principal legislation, or an Australia-style
compilation that staples several Acts together). Treating such a volume as a
single document produces one giant :class:`~aegis.models.document.StructuredDocument`
whose hierarchy conflates unrelated laws. This module splits a flat
:class:`~aegis.extraction.structure.Segment` list into one slice per detected
law so each law can be assembled — and stored, classified, and cited —
independently.

Boundary detection is **deterministic** (never an LLM, R15.4): a segment begins
a new law when its (whitespace-normalized) text *is* a law title — a Title-Cased
name ending in one of the instrument words ``Act`` / ``Ordinance`` /
``Regulations`` / ``Decree`` / ``Law``, optionally followed by a year or
number, and optionally preceded by a ``CHAPTER`` / ``CHAP.`` / ``CAP.`` /
``PART`` volume marker. The match is anchored to the *whole* segment, so an
ordinary paragraph that merely mentions "this Act" or a hierarchy heading like
"PART IX Enforcement" is never mistaken for a law boundary.

Conservatism (the important bit): with zero or one detected boundary the volume
is returned as a **single** :class:`LawPart` spanning every segment, identical to
the non-split behaviour. Front-matter appearing before the first detected law
title is attached to the first law (so no content is ever dropped).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from aegis.extraction.structure import (
    ExtractionResult,
    Segment,
    build_extraction_result,
    normalize_whitespace,
)
from aegis.models.enums import DocFormat

__all__ = [
    "LawPart",
    "LAW_INSTRUMENT_WORDS",
    "is_law_title",
    "split_into_laws",
    "extract_law_volume",
]

#: Instrument words whose Title-Cased phrase marks the start of a new law.
LAW_INSTRUMENT_WORDS: tuple[str, ...] = (
    "Act",
    "Ordinance",
    "Regulations",
    "Decree",
    "Law",
)

# Optional leading volume marker: "CHAPTER 12", "CHAP. IV", "CAP. 50", "PART 2",
# each followed by an alphanumeric/Roman token and separating punctuation.
_VOLUME_PREFIX = (
    r"(?:(?:CHAPTER|CHAP\.?|CAP\.?|PART)\s+[A-Za-z0-9IVXLCDM]+[\s:.\-]+)?"
)

# A Title-Cased word: starts uppercase, then letters/marks (covers accented and
# non-Latin scripts via \w with re.UNICODE) plus the usual name punctuation.
_TITLECASE_WORD = r"[A-Z][\w'&.\-]*"

# Lowercase connector words allowed inside a law name ("Bank of Niue Act").
_CONNECTORS = r"(?:of|and|the|for|on|to|in|a)"

_INSTRUMENT = r"(?:" + "|".join(LAW_INSTRUMENT_WORDS) + r")"

# The law name: a run of Title-Cased / connector words leading into the
# instrument word. The leading Title-Cased word is required, so a bare
# instrument word ("Act.", "Law") is never treated as a law title; connector
# words ("of", "and", ...) may appear between title words ("Bank of Niue Act").
_LAW_NAME = (
    rf"{_TITLECASE_WORD}(?:\s+(?:{_TITLECASE_WORD}|{_CONNECTORS}))*\s+{_INSTRUMENT}"
)

# Optional trailing year / number, e.g. " 2012", ", 2003", " (No. 14 of 2003)".
_YEAR = r"(?:[,\s]+\(?(?:No\.?\s*\d+\s*of\s*)?\d{4}\)?)?"

#: A segment is a law boundary iff its whole normalized text matches this.
_LAW_TITLE_RE = re.compile(
    rf"^{_VOLUME_PREFIX}{_LAW_NAME}{_YEAR}[.\s]*$",
    re.UNICODE,
)


@dataclass(frozen=True)
class LawPart:
    """One detected law within a volume: a title plus its segment slice.

    ``title`` is the detected law-title text (``None`` when the part has no
    detected title — e.g. the single-record fallback or pure front-matter).
    ``segments`` is the contiguous slice of the volume's segments belonging to
    this law, in original order, ready to feed to :func:`build_extraction_result`.
    """

    title: str | None
    segments: list[Segment]


def is_law_title(segment: Segment) -> bool:
    """Return whether ``segment`` is a standalone law title (a law boundary).

    Matching is deterministic and anchored to the whole normalized segment text,
    so only a segment that *is* a law title — not a paragraph that mentions an
    Act — counts as the start of a new law.
    """
    normalized = normalize_whitespace(segment.text)
    if not normalized:
        return False
    return _LAW_TITLE_RE.match(normalized) is not None


def split_into_laws(segments: list[Segment]) -> list[LawPart]:
    """Split a volume's flat segment list into one :class:`LawPart` per law.

    Detects law boundaries with :func:`is_law_title`. With zero or one boundary
    the whole volume is returned as a single :class:`LawPart` (identical to the
    non-split behaviour). With two or more distinct boundaries the segments are
    sliced at each boundary; any front-matter before the first boundary is
    attached to the first law so no content is dropped.

    Running-header de-duplication: legal PDFs repeat the law title at the top of
    every page, so the same normalized title recurring back-to-back is treated as
    one law (the repeated header segments simply become that law's content), not
    a fresh boundary on each page.
    """
    seg_list = list(segments)
    raw_boundaries = [i for i, seg in enumerate(seg_list) if is_law_title(seg)]

    # Collapse consecutive boundaries that share the same normalized title: a
    # repeated running header marks the same law, not a new one. A boundary only
    # starts a new law when its title differs from the current law's title.
    boundaries: list[int] = []
    current_title: str | None = None
    for index in raw_boundaries:
        title = normalize_whitespace(seg_list[index].text)
        if title != current_title:
            boundaries.append(index)
            current_title = title

    # Conservative: zero or one law detected -> a single record (today's path).
    if len(boundaries) <= 1:
        title = (
            normalize_whitespace(seg_list[boundaries[0]].text) if boundaries else None
        )
        return [LawPart(title=title, segments=seg_list)]

    parts: list[LawPart] = []
    for index, start in enumerate(boundaries):
        end = boundaries[index + 1] if index + 1 < len(boundaries) else len(seg_list)
        # Front-matter before the first detected law attaches to the first law.
        slice_start = 0 if index == 0 else start
        parts.append(
            LawPart(
                title=normalize_whitespace(seg_list[start].text),
                segments=seg_list[slice_start:end],
            )
        )
    return parts


def extract_law_volume(
    *,
    segments: list[Segment],
    language: str,
    doc_format: DocFormat,
    title: str | None = None,
) -> list[ExtractionResult]:
    """Assemble a consolidated volume into one :class:`ExtractionResult` per law.

    The volume is split with :func:`split_into_laws`, then each law slice is run
    through :func:`build_extraction_result` independently, so every returned
    result owns its own canonical ``normalized_text`` buffer and offsets (offsets
    are correct *within* each law, never shared across laws). Each result's title
    is the detected law title, falling back to ``title`` when a part has none. A
    single-law (or boundary-less) volume yields a one-element list identical to
    extracting the volume without splitting.
    """
    results: list[ExtractionResult] = []
    for part in split_into_laws(segments):
        results.append(
            build_extraction_result(
                title=part.title or title,
                segments=part.segments,
                language=language,
                doc_format=doc_format,
            )
        )
    return results
