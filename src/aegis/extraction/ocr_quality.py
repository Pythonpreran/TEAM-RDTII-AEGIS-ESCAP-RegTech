"""OCR character-error-rate (CER) quality metric for scanned documents (R12 / brief §0.5).

The hackathon brief's Technical-Resilience score (``MASTER_PLAN.md`` §0.2) rewards
a reported OCR character-error rate **below 5%**, but the scanned-PDF path only
*ran* Surya OCR + the legal-vocabulary correction pass and never reported a
number — ``ocr_quality_cer`` was emitted as ``null``. This module supplies that
number.

The practical metric — the "raw-vs-corrected" proxy
---------------------------------------------------
There is no ground-truth transcription for a real scanned statute, so a literal
CER (against a reference transcription) cannot be computed. Instead we report a
**reproducible, dependency-free proxy**: the character-error rate between the
**raw OCR text** and the **legal-vocabulary-corrected text** — i.e. *how much the
correction pass had to change*. A noisier scan forces the corrector to rewrite
more characters, so a higher raw-vs-corrected CER signals a noisier OCR result;
a clean scan the corrector barely touches yields a CER near zero. This is what we
surface as ``ocr_quality_cer`` (documented identically in the export layer).

The distance is a classic Levenshtein edit distance implemented in pure Python so
the metric is fully deterministic and self-contained (``rapidfuzz`` is the
project's declared production accelerator and could back this computation, but is
not required — the algorithm is specified explicitly here so the result is
identical with or without the optimized library, and the module imports and
unit-tests with no third-party dependency).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

__all__ = [
    "levenshtein_distance",
    "character_error_rate",
    "aggregate_cer",
    "estimate_ocr_cer",
]


def levenshtein_distance(a: str, b: str) -> int:
    """Levenshtein edit distance between ``a`` and ``b`` (insert/delete/substitute).

    Pure-Python two-row dynamic program: ``O(len(a) * len(b))`` time and
    ``O(len(b))`` space. Deterministic, so identical inputs always yield the same
    distance (R15.4). ``rapidfuzz.distance.Levenshtein.distance`` computes the
    same value and may be used as a drop-in accelerator in production.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i] + [0] * len(b)
        for j, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            current[j] = min(
                previous[j] + 1,        # deletion (drop a char of ``a``)
                current[j - 1] + 1,     # insertion (add a char of ``b``)
                previous[j - 1] + cost,  # match or substitution
            )
        previous = current
    return previous[len(b)]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Normalized Levenshtein distance of ``hypothesis`` against ``reference``.

    Defined as ``levenshtein_distance(reference, hypothesis) / len(reference)``,
    clamped to ``[0.0, 1.0]`` (the raw ratio can exceed 1 when the hypothesis is
    much longer than the reference; we cap it so the reported metric is always a
    fraction in ``[0, 1]``). ``0.0`` means the strings are identical; values near
    ``1.0`` mean almost every reference character had to change.

    For the scanned-PDF quality metric the ``reference`` is the **raw OCR text**
    and the ``hypothesis`` is the **legal-vocabulary-corrected text**, so this
    measures how much the correction pass had to rewrite (a dependency-free proxy
    for OCR noise — see the module docstring).

    Division-by-zero is guarded: an empty ``reference`` returns ``0.0`` when the
    ``hypothesis`` is also empty (nothing to correct) and ``1.0`` otherwise (the
    correction is entirely insertions relative to an empty reference).
    """
    if reference == hypothesis:
        return 0.0
    if not reference:
        return 0.0 if not hypothesis else 1.0
    distance = levenshtein_distance(reference, hypothesis)
    return min(1.0, distance / len(reference))


def aggregate_cer(total_distance: int, total_reference_length: int) -> float:
    """Combine per-page edit distance and reference length into one CER in [0,1].

    This is the reference-length-weighted aggregate: summing each page's edit
    distance and each page's reference length, then dividing, weights every page
    by how much text it contributed (a long noisy page counts more than a short
    clean one). Returns ``0.0`` when there is no reference text (guards
    div-by-zero) and clamps the result into ``[0.0, 1.0]``.
    """
    if total_reference_length <= 0:
        return 0.0
    return min(1.0, total_distance / total_reference_length)


class _OcrPageLike(Protocol):
    """Structural type for an OCR page: a page number plus its whole-page text."""

    page_number: int

    def page_text(self) -> str:  # pragma: no cover - structural typing only
        ...


def estimate_ocr_cer(
    pages: Sequence[_OcrPageLike | Any],
    corrector: Callable[[str], str],
) -> float:
    """Aggregate raw-vs-corrected CER across ``pages`` (weighted by reference length).

    Runs ``corrector`` over each page's raw OCR text and measures, per page, the
    Levenshtein distance between the raw text (reference) and the corrected text
    (hypothesis); the per-page distances and raw lengths are summed and divided
    once (:func:`aggregate_cer`) so the result is the document-level CER weighted
    by how much text each page held. The result lies in ``[0.0, 1.0]`` and is
    ``0.0`` when the corrector changes nothing (a perfectly clean scan) or when
    there is no recognized text at all.

    Note this runs the corrector itself, so callers that already correct the
    pages (e.g. :func:`~aegis.extraction.scanned_pdf_extractor.extract_scanned_pdf`)
    capture the CER during their single correction pass instead of calling this
    again.
    """
    total_distance = 0
    total_reference_length = 0
    for page in sorted(pages, key=lambda p: p.page_number):
        raw = page.page_text()
        corrected = corrector(raw)
        total_distance += levenshtein_distance(raw, corrected)
        total_reference_length += len(raw)
    return aggregate_cer(total_distance, total_reference_length)
