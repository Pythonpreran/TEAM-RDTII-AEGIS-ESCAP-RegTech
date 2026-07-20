"""Unit tests for translation language-code resolution (R14.1, R14.4).

Round 1 is English-only, but the final round adds the non-English economies
AEGIS must cover -- China, Indonesia, the Russian Federation, Lao PDR,
Mongolia, and Timor-Leste. These tests pin the ISO 639-1/639-3 -> FLORES-200
mapping in :data:`NLLB_LANG_CODES` so every supported language resolves to the
exact code NLLB expects, and confirm that:

- ``normalize_lang`` leaves a 3-letter code such as ``"tet"`` unchanged (it only
  splits on region subtags) while still folding case/region for 2-letter codes;
- :meth:`NllbTranslator._to_flores` resolves each supported code (including via
  case/region normalization) to its FLORES-200 code;
- an unsupported language raises the existing ``ValueError``.
"""

from __future__ import annotations

import pytest

from aegis.classifier.translation import (
    NLLB_LANG_CODES,
    NllbTranslator,
    normalize_lang,
)

#: The full set of languages AEGIS must support after the final round, mapped to
#: the FLORES-200 codes NLLB expects.
EXPECTED_FLORES: dict[str, str] = {
    # Round 1 / already-supported.
    "en": "eng_Latn",
    "th": "tha_Thai",
    "pt": "por_Latn",
    "hi": "hin_Deva",
    # Final-round additions (non-English economies).
    "zh": "zho_Hans",
    "id": "ind_Latn",
    "ru": "rus_Cyrl",
    "mn": "khk_Cyrl",
    "lo": "lao_Laoo",
    "tet": "tet_Latn",
}


def test_all_ten_languages_present() -> None:
    """All 10 supported codes are keys in the mapping, with no extras."""
    assert set(NLLB_LANG_CODES) == set(EXPECTED_FLORES)


@pytest.mark.parametrize(("code", "flores"), sorted(EXPECTED_FLORES.items()))
def test_language_resolves_to_flores_code(code: str, flores: str) -> None:
    """Each supported ISO code maps to its exact FLORES-200 code (R14.1)."""
    assert NLLB_LANG_CODES[code] == flores


def test_normalize_lang_leaves_three_letter_code_unchanged() -> None:
    """A 3-letter code like ``"tet"`` survives normalization intact."""
    assert normalize_lang("tet") == "tet"
    assert normalize_lang("TET") == "tet"
    # Region subtags are still stripped without truncating the base code.
    assert normalize_lang("tet-TL") == "tet"
    assert normalize_lang("tet_TL") == "tet"


def test_normalize_lang_preserves_two_letter_behaviour() -> None:
    """2-letter codes still fold case and drop region subtags."""
    assert normalize_lang("EN") == "en"
    assert normalize_lang("en-US") == "en"
    assert normalize_lang("pt_BR") == "pt"
    assert normalize_lang("zh-Hans") == "zh"


@pytest.mark.parametrize(("code", "flores"), sorted(EXPECTED_FLORES.items()))
def test_to_flores_resolves_supported_languages(code: str, flores: str) -> None:
    """``NllbTranslator`` resolves every supported code to its FLORES-200 code."""
    translator = NllbTranslator(pipeline_factory=lambda *_: (lambda text: text))
    assert translator._to_flores(code) == flores
    # Case/region normalization routes to the same FLORES-200 code.
    assert translator._to_flores(f"{code.upper()}-XX") == flores


def test_to_flores_rejects_unsupported_language() -> None:
    """An unsupported language code raises the existing ``ValueError`` (R14.1)."""
    translator = NllbTranslator(pipeline_factory=lambda *_: (lambda text: text))
    with pytest.raises(ValueError, match="unsupported language"):
        translator._to_flores("xx")
