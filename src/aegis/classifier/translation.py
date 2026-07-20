"""English translation for non-English findings (R14.4).

When the Two-Pass Classifier produces a finding for a non-English clause it must
preserve the original-language verbatim quote *and* attach an English
translation alongside it (R14.3, R14.4). This module defines the small,
injectable :class:`Translator` contract the classifier depends on, plus a
self-hosted :class:`NllbTranslator` backed by NLLB-200 (design §"Technology
Stack": "Translation | NLLB-200 (swap -> MarianMT MIT)").

The translator is deliberately decoupled and lazy:

- :class:`Translator` is a structural :class:`~typing.Protocol`, so the
  classifier never imports a heavyweight model and tests can pass any callable
  object (an :class:`IdentityTranslator`, a fake, ...).
- :class:`NllbTranslator` imports ``transformers``/``torch`` lazily inside its
  methods and accepts an injected ``pipeline`` factory, so importing this module
  never requires the optional ML stack or downloads any weights. Weights are
  loaded only on first :meth:`NllbTranslator.translate` call, from the locally
  configured model.

Language handling: Round 1 is English-only, but the final round adds the
non-English economies AEGIS must cover -- China, Indonesia, the Russian
Federation, Lao PDR, Mongolia, and Timor-Leste (R14.1). :data:`NLLB_LANG_CODES`
maps each supported ISO 639-1 (or ISO 639-3, e.g. ``"tet"``) code to the
FLORES-200 code NLLB expects (e.g. ``"th" -> "tha_Thai"``). The final-round
additions are Chinese (``zh -> zho_Hans``), Indonesian (``id -> ind_Latn``),
Russian (``ru -> rus_Cyrl``), Mongolian (``mn -> khk_Cyrl``, NLLB uses Halh
Mongolian), Lao (``lo -> lao_Laoo``), and Tetum (``tet -> tet_Latn``); English,
Thai, Portuguese, and Hindi remain supported.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "Translator",
    "IdentityTranslator",
    "NllbTranslator",
    "NLLB_LANG_CODES",
    "DEFAULT_NLLB_MODEL",
    "normalize_lang",
]

#: Default self-hosted NLLB-200 checkpoint (distilled 600M variant — fits the
#: 8 GB VRAM budget alongside the classifier; swappable, design §Tech Stack).
DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"

#: ISO 639-1/639-3 -> FLORES-200 codes for the languages AEGIS supports (R14.1).
#: Round 1 is English-only; the final round adds the non-English economies
#: (China, Indonesia, Russian Federation, Lao PDR, Mongolia, Timor-Leste).
NLLB_LANG_CODES: dict[str, str] = {
    # Round 1 (English-only) + already-supported languages.
    "en": "eng_Latn",
    "th": "tha_Thai",
    "pt": "por_Latn",
    "hi": "hin_Deva",
    # Final-round additions (non-English economies).
    "zh": "zho_Hans",  # Chinese (Simplified)
    "id": "ind_Latn",  # Indonesian
    "ru": "rus_Cyrl",  # Russian
    "mn": "khk_Cyrl",  # Mongolian (NLLB uses Halh Mongolian, Cyrillic)
    "lo": "lao_Laoo",  # Lao
    "tet": "tet_Latn",  # Tetum (Timor-Leste)
}


def normalize_lang(lang: str) -> str:
    """Normalize a language tag to a bare lowercase ISO 639-1 code.

    Accepts values such as ``"EN"``, ``"en-US"`` or ``"pt_BR"`` and returns
    ``"en"`` / ``"pt"`` so callers can key into :data:`NLLB_LANG_CODES`
    consistently.
    """
    if not lang:
        return ""
    return lang.strip().lower().replace("_", "-").split("-", 1)[0]


@runtime_checkable
class Translator(Protocol):
    """Translate ``text`` from ``source_lang`` into ``target_lang`` (default English).

    Implementations must return the translated string and must not mutate the
    input. ``source_lang``/``target_lang`` are ISO 639-1 codes (``en``, ``th``,
    ``pt``, ``hi``). A translator may return ``text`` unchanged when the source
    and target languages are the same.
    """

    def translate(
        self, text: str, *, source_lang: str, target_lang: str = "en"
    ) -> str: ...  # pragma: no cover - protocol


class IdentityTranslator:
    """A no-op translator that echoes its input (tests / English-only runs).

    Useful as an injectable default in tests and as an explicit, dependency-free
    stand-in where real translation is unavailable. It never raises, so a
    classification path that attaches a translation can always proceed.
    """

    def translate(
        self, text: str, *, source_lang: str, target_lang: str = "en"
    ) -> str:
        return text


class NllbTranslator:
    """Self-hosted NLLB-200 translator with lazy model loading (R14.4).

    ``transformers``/``torch`` are imported lazily and the translation pipeline
    is built on first use, so importing this module (and the classifier that
    depends on it) never requires the ML stack or pulls any weights. The
    ``pipeline_factory`` is injectable for testing: pass a callable that returns
    a translation callable to exercise the adapter without a real model.

    Parameters
    ----------
    model_name:
        The NLLB checkpoint to load (defaults to the distilled 600M variant).
    pipeline_factory:
        Builds the underlying translation pipeline given
        ``(model_name, src_code, tgt_code)`` and returns a callable that maps a
        string to the pipeline's raw output. Defaults to a ``transformers``
        ``pipeline("translation", ...)`` builder (lazily imported).
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_NLLB_MODEL,
        pipeline_factory: Callable[[str, str, str], Callable[[str], Any]]
        | None = None,
    ) -> None:
        self._model_name = model_name
        self._pipeline_factory = pipeline_factory or self._default_pipeline_factory
        # Cache one pipeline per (src, tgt) language pair so repeated calls for
        # the same languages reuse the loaded model.
        self._pipelines: dict[tuple[str, str], Callable[[str], Any]] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @staticmethod
    def _default_pipeline_factory(
        model_name: str, src_code: str, tgt_code: str
    ) -> Callable[[str], Any]:
        """Build a real ``transformers`` translation pipeline (lazy import)."""
        try:
            from transformers import pipeline  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover - only without transformers
            raise RuntimeError(
                "The 'transformers' package is required to use NllbTranslator. "
                "Install it (and a backend such as torch), or inject a "
                "pipeline_factory / use IdentityTranslator for tests."
            ) from exc
        return pipeline(
            "translation",
            model=model_name,
            src_lang=src_code,
            tgt_lang=tgt_code,
        )

    def _to_flores(self, lang: str) -> str:
        code = NLLB_LANG_CODES.get(normalize_lang(lang))
        if code is None:
            raise ValueError(
                f"unsupported language {lang!r}; NllbTranslator supports "
                f"{sorted(NLLB_LANG_CODES)} (R14.1)"
            )
        return code

    def _pipeline_for(self, source_lang: str, target_lang: str) -> Callable[[str], Any]:
        key = (normalize_lang(source_lang), normalize_lang(target_lang))
        if key not in self._pipelines:
            self._pipelines[key] = self._pipeline_factory(
                self._model_name,
                self._to_flores(source_lang),
                self._to_flores(target_lang),
            )
        return self._pipelines[key]

    def translate(
        self, text: str, *, source_lang: str, target_lang: str = "en"
    ) -> str:
        """Translate ``text`` into ``target_lang`` (default English) via NLLB-200.

        Returns the input unchanged when it is empty or already in the target
        language, so an English (or blank) verbatim quote is never needlessly
        round-tripped through the model.
        """
        if not text.strip():
            return text
        if normalize_lang(source_lang) == normalize_lang(target_lang):
            return text
        translator = self._pipeline_for(source_lang, target_lang)
        return _extract_translation(translator(text))


def _extract_translation(output: Any) -> str:
    """Pull the translated string out of a ``transformers`` pipeline result.

    ``transformers`` translation pipelines return a list of dicts shaped like
    ``[{"translation_text": "..."}]``; this also tolerates a bare dict or a
    plain string so injected fakes can return the simplest thing that works.
    """
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        return str(output.get("translation_text", ""))
    if isinstance(output, (list | tuple)) and output:
        first = output[0]
        if isinstance(first, dict):
            return str(first.get("translation_text", ""))
        return str(first)
    raise ValueError("translation pipeline returned no translation text")
