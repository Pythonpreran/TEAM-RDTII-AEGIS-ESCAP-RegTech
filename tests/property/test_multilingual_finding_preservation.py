"""Property test for multilingual finding preservation (task 6.6).

Feature: rdtii-aegis, Property 41

Property 41: Non-English findings preserve original text and provide translation.
*For any* non-English positive Finding, the verbatim quote is the exact
original-language source slice (unmodified) and an English translation is present
alongside it.

**Validates: Requirements 14.3, 14.4**

The Two-Pass Classifier's second pass (:mod:`aegis.classifier.pass2`) is exercised
end-to-end against deterministic, dependency-free fakes so the property is proven
without a live Qwen backbone or a real NLLB model:

- ``_unit_embedder`` maps every text to the same vector, so the single indexed
  non-English clause is always the retrieved Pass-1 candidate.
- ``ReplayReasoner`` replays a strict-JSON ``POSITIVE`` verdict whose ``quote`` is
  an exact contiguous slice of the generated clause text (built with
  :func:`json.dumps`, so arbitrary Unicode is escaped safely).
- ``RecordingTranslator`` is a deterministic stand-in for the NLLB translator
  (design §"Technology Stack": "Translation | NLLB-200"); it records its inputs
  and returns an observably-transformed string, so the test can assert a real
  English translation was attached *alongside* the untouched original quote.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.citation import CitationEngine
from aegis.classifier.pass2 import DocumentRef, Pass2Classifier
from aegis.classifier.retrieval import InMemoryVectorStore, Pass1Retriever
from aegis.classifier.translation import normalize_lang
from aegis.indicators.compiler import IndicatorEngine
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.models import (
    AuthorityTier,
    Clause,
    DocFormat,
    FindingType,
    Provenance,
    StoredDocument,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

DOCUMENT_ID = "multilingual-doc"
SOURCE_URL = "https://sso.agc.gov.sg/Act/MultilingualAct"

# The non-English languages AEGIS supports (R14.1). English is deliberately
# excluded: Property 41 is about *non-English* findings.
_NON_ENGLISH_LANGS = ("th", "pt", "hi", "TH", "pt-BR", "hi-IN")

# A curated, whitespace-free, multi-script alphabet so generated "words" join
# unambiguously with single spaces and exercise Thai/Devanagari/Portuguese text.
_WORD_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyz"
    "ãáàâéêíóôõúç"  # Portuguese accents
    "กขคงจฉชซดตถทธนบปผฝพฟภมยรลวสหอฮ"  # Thai
    "अआइईउऊएकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह"  # Devanagari
    "0123456789"
)


# --------------------------------------------------------------------------- #
# Deterministic fakes (no live Qwen / NLLB)
# --------------------------------------------------------------------------- #


class ReplayReasoner:
    """A reasoner backbone that replays one fixed strict-JSON verdict string."""

    def __init__(self, response: str) -> None:
        self._response = response

    def generate(self, role, prompt, *, options=None, **kwargs):  # noqa: ANN001, ANN003
        return {"response": self._response}


class RecordingTranslator:
    """Deterministic translator stand-in that observably transforms its input.

    Records every call so the test can assert the translation was produced from
    the *original-language* verbatim text and targeted English (R14.4). The
    transform is intentionally not the identity, so the attached translation is
    distinguishable from the preserved original quote.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def translate(self, text: str, *, source_lang: str, target_lang: str = "en") -> str:
        self.calls.append((text, source_lang, target_lang))
        return f"<{source_lang}->{target_lang}> {text}"


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector so the lone clause is always retrieved."""
    return [[1.0, 0.0, 0.0] for _ in texts]


def _make_document_ref() -> DocumentRef:
    provenance = Provenance(
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Thailand",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )
    stored = StoredDocument.create(
        document_id=DOCUMENT_ID, content=b"multilingual content", provenance=provenance
    )
    return DocumentRef(stored=stored, title="Multilingual Data Protection Act")


def _make_indicator(indicator_id: str = "6.4"):
    indicator = Indicator(
        id=indicator_id,
        name="Cross-border data transfer",
        definition="Whether the law restricts cross-border transfer of personal data.",
        keywords=["transfer", "personal data", "outside"],
        deontic_signals=DeonticSignals(mandatory=["shall"], advisory=["should"]),
        few_shot_examples=[
            FewShotExample(
                text="Data may be sent abroad freely.",
                finding="NO",
                reasoning="No restriction is imposed.",
            )
        ],
    )
    return IndicatorEngine().compile_indicator("RDTII", 6, indicator)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

_word = st.text(alphabet=_WORD_ALPHABET, min_size=1, max_size=8)


@st.composite
def multilingual_cases(draw: st.DrawFn) -> tuple[str, str, str, float]:
    """Generate ``(language, clause_text, quote, confidence)``.

    ``clause_text`` is single-space-joined words; ``quote`` is an exact
    contiguous sub-slice of those words, so it appears verbatim inside
    ``clause_text`` and the classifier can locate-and-slice it from source.
    """
    language = draw(st.sampled_from(_NON_ENGLISH_LANGS))
    words = draw(st.lists(_word, min_size=1, max_size=12))
    start = draw(st.integers(min_value=0, max_value=len(words) - 1))
    end = draw(st.integers(min_value=start + 1, max_value=len(words)))
    clause_text = " ".join(words)
    quote = " ".join(words[start:end])
    confidence = draw(
        st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    return language, clause_text, quote, confidence


# --------------------------------------------------------------------------- #
# Property 41
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES, deadline=None)
@given(case=multilingual_cases())
def test_non_english_positive_finding_preserves_quote_and_translates(
    case: tuple[str, str, str, float],
) -> None:
    """A non-English positive finding keeps the original quote and adds a translation.

    Feature: rdtii-aegis, Property 41
    **Validates: Requirements 14.3, 14.4**
    """
    language, clause_text, quote, confidence = case

    base_offset = 100
    clause = Clause.create(
        document_id=DOCUMENT_ID,
        path=["Act", "Part IX", "S.26", "(1)"],
        text=clause_text,
        char_offset_start=base_offset,
        char_offset_end=base_offset + len(clause_text),
        language=language,
    )

    verdict = json.dumps(
        {
            "indicator": "6.4",
            "finding": "POSITIVE",
            "confidence": confidence,
            "quote": quote,
            "reasoning": "Restricts cross-border transfer of personal data.",
        }
    )
    translator = RecordingTranslator()
    classifier = Pass2Classifier(
        reasoner=ReplayReasoner(verdict),
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
        translator=translator,
        seed=7,
    )

    findings = classifier.classify(
        [clause], [_make_indicator("6.4")], {DOCUMENT_ID: _make_document_ref()}
    )

    assert len(findings) == 1
    finding = findings[0]

    # The clause is genuinely non-English (precondition of the property, R14.1).
    assert normalize_lang(language) != "en"

    # A positive finding was produced for the non-English clause.
    assert finding.finding == FindingType.POSITIVE

    # (R14.3) The original-language language tag is preserved unchanged...
    assert finding.language == language

    # (R14.3) ...and the verbatim quote is the exact, unmodified source slice:
    #   - it is a genuine substring of the stored clause text (never regenerated)
    #   - it equals the quote the model claimed (an exact contiguous slice)
    assert finding.verbatim_text == quote
    assert finding.verbatim_text in clause.text

    # The citation offsets pin to the verbatim span, so re-slicing the source by
    # those offsets reproduces the original quote byte-for-byte (R15.1 support).
    rel_start = finding.citation.char_offset_start - clause.char_offset_start
    rel_end = finding.citation.char_offset_end - clause.char_offset_start
    assert clause.text[rel_start:rel_end] == finding.verbatim_text

    # (R14.4) An English translation is present alongside the original quote...
    assert finding.verbatim_text_translation is not None
    assert finding.verbatim_text_translation.strip() != ""

    # ...derived from the *original-language* verbatim text and targeting English,
    # and distinct from the preserved original (translation never overwrites it).
    assert translator.calls == [(finding.verbatim_text, language, "en")]
    assert finding.verbatim_text_translation == f"<{language}->en> {quote}"
    assert finding.verbatim_text_translation != finding.verbatim_text
