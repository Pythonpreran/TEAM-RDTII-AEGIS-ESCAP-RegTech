"""Unit tests for the OCR character-error-rate (CER) quality metric.

Covers :mod:`aegis.extraction.ocr_quality` — the dependency-free CER utility the
scanned-PDF path uses to populate ``ocr_quality_cer`` (judges score OCR error
< 5%, ``MASTER_PLAN.md`` §0.2/§12). The metric is the **raw-vs-corrected proxy**:
the normalized Levenshtein distance between the raw OCR text and the
legal-vocabulary-corrected text, in ``[0, 1]``.

These tests exercise the maths directly (identical -> 0, total mismatch -> ~1,
empty cases, the [0,1] bound) and the page-aggregate helper, with no Surya /
Ollama dependency.
"""

from __future__ import annotations

import pytest

from aegis.extraction.ocr_quality import (
    aggregate_cer,
    character_error_rate,
    estimate_ocr_cer,
    levenshtein_distance,
)
from aegis.extraction.scanned_pdf_extractor import OcrPage

# --------------------------------------------------------------------------- #
# levenshtein_distance
# --------------------------------------------------------------------------- #


def test_levenshtein_identical_is_zero() -> None:
    assert levenshtein_distance("organisation", "organisation") == 0


def test_levenshtein_classic_example() -> None:
    # kitten -> sitting is the textbook distance of 3.
    assert levenshtein_distance("kitten", "sitting") == 3


def test_levenshtein_empty_operands() -> None:
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance("", "abc") == 3


def test_levenshtein_is_symmetric() -> None:
    assert levenshtein_distance("0rganisation", "organisation") == levenshtein_distance(
        "organisation", "0rganisation"
    )


# --------------------------------------------------------------------------- #
# character_error_rate
# --------------------------------------------------------------------------- #


def test_cer_identical_strings_is_zero() -> None:
    assert character_error_rate("the quick brown fox", "the quick brown fox") == 0.0


def test_cer_single_char_fix() -> None:
    # One substitution over a 12-char reference => 1/12.
    assert character_error_rate("0rganisation", "organisation") == pytest.approx(1 / 12)


def test_cer_total_mismatch_is_about_one() -> None:
    # Equal-length, fully disjoint alphabets => every char substituted => 1.0.
    assert character_error_rate("aaaaa", "bbbbb") == pytest.approx(1.0)


def test_cer_empty_reference_empty_hypothesis_is_zero() -> None:
    # Guard div-by-zero: nothing to correct.
    assert character_error_rate("", "") == 0.0


def test_cer_empty_reference_nonempty_hypothesis_is_one() -> None:
    # Guard div-by-zero: pure insertion relative to an empty reference.
    assert character_error_rate("", "inserted text") == 1.0


def test_cer_nonempty_reference_empty_hypothesis_is_one() -> None:
    # Every reference character deleted => distance == len(reference) => 1.0.
    assert character_error_rate("abcdef", "") == pytest.approx(1.0)


def test_cer_is_clamped_into_unit_interval() -> None:
    # A hypothesis far longer than the reference would push the raw ratio above
    # 1; the metric is clamped so it stays a fraction in [0, 1].
    cer = character_error_rate("ab", "a" + "z" * 50)
    assert 0.0 <= cer <= 1.0
    assert cer == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("reference", "hypothesis"),
    [
        ("", ""),
        ("a", "a"),
        ("0rganisation", "organisation"),
        ("consant", "consent"),
        ("aaaaa", "bbbbb"),
        ("short", "a much longer hypothesis string entirely different"),
    ],
)
def test_cer_always_in_unit_interval(reference: str, hypothesis: str) -> None:
    assert 0.0 <= character_error_rate(reference, hypothesis) <= 1.0


# --------------------------------------------------------------------------- #
# aggregate_cer
# --------------------------------------------------------------------------- #


def test_aggregate_cer_zero_reference_length_is_zero() -> None:
    assert aggregate_cer(0, 0) == 0.0
    assert aggregate_cer(5, 0) == 0.0  # guard: no reference text


def test_aggregate_cer_weights_by_reference_length() -> None:
    # 3 edits over 100 reference chars => 0.03.
    assert aggregate_cer(3, 100) == pytest.approx(0.03)


def test_aggregate_cer_is_clamped() -> None:
    assert aggregate_cer(200, 100) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# estimate_ocr_cer (page aggregate, weighted by reference length)
# --------------------------------------------------------------------------- #


def _noisy_corrector(text: str) -> str:
    return text.replace("0rganisation", "organisation").replace("consant", "consent")


def test_estimate_ocr_cer_noop_corrector_is_zero() -> None:
    pages = [
        OcrPage(page_number=0, lines=("the organisation shall act",)),
        OcrPage(page_number=1, lines=("with consent of the data subject",)),
    ]
    assert estimate_ocr_cer(pages, lambda t: t) == 0.0


def test_estimate_ocr_cer_reports_positive_for_corrected_noise() -> None:
    pages = [
        OcrPage(page_number=0, lines=("the 0rganisation shall act",)),
        OcrPage(page_number=1, lines=("with consant of the data subject",)),
    ]
    cer = estimate_ocr_cer(pages, _noisy_corrector)
    assert 0.0 < cer <= 1.0


def test_estimate_ocr_cer_empty_pages_is_zero() -> None:
    assert estimate_ocr_cer([], _noisy_corrector) == 0.0
