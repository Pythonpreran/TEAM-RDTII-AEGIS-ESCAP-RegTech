"""Unit tests for Pass-2 Qwen chain-of-thought classification (task 6.3).

Covers the Two-Pass Classifier's second pass (:mod:`aegis.classifier.pass2`):

- Strict-JSON verdict parsing, including markdown-fenced / prose-wrapped output
  and alternate key spellings (R3.2).
- Positive findings carry a confidence, a >=20-word verbatim quote sliced from
  source (never regenerated), the matched indicator, and one-sentence reasoning
  (R3.3-R3.5).
- NO_EVIDENCE is emitted with confidence 0.0 and never yields a positive finding
  (R3.8), including the zero-confidence and empty-quote safety defaults.
- The original-language verbatim quote is preserved and an English translation
  is attached for non-English clauses (R14.3, R14.4).
- The identical path runs for mandatory 6.x/7.x and loaded bonus indicators
  (R3.6, R3.7, R3.9).
- Deterministic decoding options (temperature 0, fixed top_p, fixed seed) are
  applied on every reasoner call (R15.3, R15.4).

External dependencies (Ollama/Qwen, NLLB) are replaced with deterministic fakes,
so the behaviour is proven without a live backbone.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from aegis.citation import CitationEngine
from aegis.classifier.pass2 import (
    DocumentRef,
    Pass2Classifier,
    VerdictParseError,
    normalize_finding_type,
    parse_llm_verdict,
)
from aegis.classifier.retrieval import (
    InMemoryVectorStore,
    Pass1Retriever,
)
from aegis.classifier.translation import Translator
from aegis.indicators.compiler import IndicatorEngine
from aegis.indicators.models import (
    DeonticSignals,
    FewShotExample,
    Indicator,
)
from aegis.learning.corrections import CorrectionExample
from aegis.models import (
    AuthorityTier,
    Clause,
    DocFormat,
    FindingType,
    Provenance,
    StoredDocument,
)

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #

SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

# A long English clause whose body alone exceeds 20 words, so a quote sliced from
# it can satisfy the >=20-word verbatim rule (R3.4).
EN_CLAUSE_TEXT = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection "
    "for the personal data so transferred to the receiving jurisdiction."
)

# A Thai clause used to exercise multilingual preservation + translation.
TH_CLAUSE_TEXT = (
    "องค์กรจะต้องไม่โอนข้อมูลส่วนบุคคลไปยังประเทศหรือดินแดนภายนอกประเทศไทย "
    "เว้นแต่เป็นไปตามข้อกำหนดที่กำหนดไว้ภายใต้พระราชบัญญัตินี้เพื่อให้มั่นใจในมาตรฐานการคุ้มครองที่เทียบเท่ากัน "
    "สำหรับข้อมูลส่วนบุคคลที่ถูกโอนไปยังเขตอำนาจที่รับโอนนั้น"
)


def make_clause(text: str, *, language: str = "en", document_id: str = "pdpa-2012") -> Clause:
    """Build a clause whose offsets describe its own text within a document buffer."""
    return Clause.create(
        document_id=document_id,
        path=["Act", "Part IX", "S.26", "(1)"],
        text=text,
        char_offset_start=100,
        char_offset_end=100 + len(text),
        language=language,
    )


def make_document_ref(document_id: str = "pdpa-2012") -> DocumentRef:
    provenance = Provenance(
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )
    stored = StoredDocument.create(
        document_id=document_id, content=b"PDPA 2012 content", provenance=provenance
    )
    return DocumentRef(stored=stored, title="Personal Data Protection Act 2012")


def make_indicator(indicator_id: str = "6.4"):
    """Compile a single indicator the way the Indicator Engine would (task 5.4)."""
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


class FakeReasoner:
    """A deterministic reasoner backbone that records calls and replays a response.

    ``responses`` maps the clause text found in the rendered prompt to the raw
    string the model should "generate"; a single ``default`` string is used when
    no clause-specific response is registered. Every ``generate`` call's options
    are captured so tests can assert deterministic decoding (R15.3, R15.4).
    """

    def __init__(self, *, default: str = "", responses: dict[str, str] | None = None):
        self._default = default
        self._responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        role: Any,
        prompt: str,
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        self.calls.append({"role": role, "prompt": prompt, "options": options or {}})
        for needle, response in self._responses.items():
            if needle in prompt:
                return {"response": response}
        return {"response": self._default}


class RecordingTranslator:
    """A fake translator that prefixes text so a translation is observable."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def translate(self, text: str, *, source_lang: str, target_lang: str = "en") -> str:
        self.calls.append((text, source_lang, target_lang))
        return f"[{source_lang}->{target_lang}] {text}"


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Map every text to the same vector, so the single indexed clause is retrieved."""
    return [[1.0, 0.0, 0.0] for _ in texts]


def build_classifier(
    reasoner: FakeReasoner,
    *,
    translator: Translator | None = None,
    seed: int | None = 7,
) -> Pass2Classifier:
    retriever = Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore())
    kwargs: dict[str, Any] = {
        "reasoner": reasoner,
        "retriever": retriever,
        "citation_engine": CitationEngine(),
        "seed": seed,
    }
    if translator is not None:
        kwargs["translator"] = translator
    return Pass2Classifier(**kwargs)


# --------------------------------------------------------------------------- #
# parse_llm_verdict / normalize_finding_type (R3.2-R3.5, R3.8)
# --------------------------------------------------------------------------- #


def test_parse_verdict_strict_json_positive() -> None:
    raw = (
        '{"indicator": "6.4", "finding": "POSITIVE", "confidence": 0.91, '
        '"quote": "An organisation shall not transfer any personal data", '
        '"reasoning": "The clause restricts cross-border transfer."}'
    )
    verdict = parse_llm_verdict(raw, indicator_id="6.4")

    assert verdict.finding == FindingType.POSITIVE
    assert verdict.confidence == pytest.approx(0.91)
    assert verdict.matched_indicator == "6.4"
    assert verdict.quote.startswith("An organisation shall not")
    assert verdict.reasoning == "The clause restricts cross-border transfer."
    assert verdict.is_positive is True


def test_parse_verdict_tolerates_code_fence_and_prose() -> None:
    raw = (
        "Here is my analysis.\n```json\n"
        '{"finding": "yes", "confidence": 0.8, "verbatim_quote": "shall not transfer"}'
        "\n```\nThat is my answer."
    )
    verdict = parse_llm_verdict(raw, indicator_id="7.1")

    assert verdict.finding == FindingType.POSITIVE
    assert verdict.confidence == pytest.approx(0.8)
    # Falls back to the indicator under evaluation when none is echoed (R3.5).
    assert verdict.matched_indicator == "7.1"
    assert verdict.quote == "shall not transfer"


def test_parse_verdict_no_evidence_forces_zero_confidence() -> None:
    raw = '{"finding": "NO_EVIDENCE", "confidence": 0.7, "quote": ""}'
    verdict = parse_llm_verdict(raw, indicator_id="6.1")

    # An explicit negative label always wins; its confidence is reset to 0.0 (R3.8).
    assert verdict.finding == FindingType.NO_EVIDENCE
    assert verdict.confidence == 0.0


def test_parse_verdict_positive_label_without_quote_is_no_evidence() -> None:
    # Positive label but no supporting quote -> cannot be POSITIVE (R3.8 safety).
    raw = '{"finding": "POSITIVE", "confidence": 0.95, "quote": ""}'
    verdict = parse_llm_verdict(raw, indicator_id="6.2")

    assert verdict.finding == FindingType.NO_EVIDENCE
    assert verdict.confidence == 0.0


def test_parse_verdict_clamps_confidence_into_unit_interval() -> None:
    raw = '{"finding": "POSITIVE", "confidence": 5.0, "quote": "shall not transfer data"}'
    verdict = parse_llm_verdict(raw, indicator_id="6.2")

    assert verdict.confidence == 1.0


def test_parse_verdict_raises_on_non_json() -> None:
    with pytest.raises(VerdictParseError):
        parse_llm_verdict("the model said nothing parseable", indicator_id="6.4")


def test_normalize_finding_type_requires_label_confidence_and_quote() -> None:
    assert normalize_finding_type("POSITIVE", 0.9, "a quote") == FindingType.POSITIVE
    assert normalize_finding_type("POSITIVE", 0.0, "a quote") == FindingType.NO_EVIDENCE
    assert normalize_finding_type("POSITIVE", 0.9, "   ") == FindingType.NO_EVIDENCE
    assert normalize_finding_type("garbage", 0.9, "a quote") == FindingType.NO_EVIDENCE


# --------------------------------------------------------------------------- #
# classify — positive finding (R3.3-R3.5)
# --------------------------------------------------------------------------- #


def test_classify_positive_slices_verbatim_from_source() -> None:
    quote = (
        "An organisation shall not transfer any personal data to a country or "
        "territory outside Singapore except in accordance with requirements"
    )
    reasoner = FakeReasoner(
        default=(
            '{"indicator": "6.4", "finding": "POSITIVE", "confidence": 0.88, '
            f'"quote": "{quote}", "reasoning": "Restricts cross-border transfer."}}'
        )
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)
    indicator = make_indicator("6.4")

    findings = classifier.classify([clause], [indicator], {"pdpa-2012": make_document_ref()})

    assert len(findings) == 1
    finding = findings[0]
    assert finding.finding == FindingType.POSITIVE
    assert finding.indicator == "6.4"
    assert finding.jurisdiction == "Singapore"
    assert finding.confidence == pytest.approx(0.88)
    assert finding.reasoning == "Restricts cross-border transfer."
    # The verbatim is an exact source slice located within the clause (R3.4).
    assert finding.verbatim_text == quote
    assert finding.verbatim_text in clause.text
    assert len(finding.verbatim_text.split()) >= 20
    # The citation offsets pin to the located quote span (R15.1).
    expected_start = clause.char_offset_start + clause.text.index(quote)
    assert finding.citation.char_offset_start == expected_start
    assert finding.citation.char_offset_end == expected_start + len(quote)
    assert finding.verbatim_text_translation is None  # English clause


def test_classify_unlocatable_quote_falls_back_to_full_clause() -> None:
    # The model "quotes" text not present verbatim; the classifier must still
    # emit a genuine source slice (the whole clause), never the regenerated text.
    reasoner = FakeReasoner(
        default=(
            '{"finding": "POSITIVE", "confidence": 0.9, '
            '"quote": "completely different fabricated text", '
            '"reasoning": "x"}'
        )
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)

    findings = classifier.classify(
        [clause], [make_indicator("6.4")], {"pdpa-2012": make_document_ref()}
    )

    assert findings[0].verbatim_text == clause.text
    assert "fabricated" not in findings[0].verbatim_text


# --------------------------------------------------------------------------- #
# classify — NO_EVIDENCE (R3.8)
# --------------------------------------------------------------------------- #


def test_classify_no_evidence_emits_zero_confidence_no_positive() -> None:
    reasoner = FakeReasoner(
        default='{"finding": "NO_EVIDENCE", "confidence": 0.0, "quote": "", "reasoning": "Off-topic."}'
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)

    findings = classifier.classify(
        [clause], [make_indicator("6.4")], {"pdpa-2012": make_document_ref()}
    )

    assert len(findings) == 1
    finding = findings[0]
    assert finding.finding == FindingType.NO_EVIDENCE
    assert finding.confidence == 0.0
    assert finding.verbatim_text == ""
    assert finding.verbatim_text_translation is None
    # Citation still points at the evaluated clause for traceability.
    assert finding.citation.char_offset_start == clause.char_offset_start


# --------------------------------------------------------------------------- #
# Multilingual preservation + translation (R14.3, R14.4)
# --------------------------------------------------------------------------- #


def test_classify_non_english_preserves_quote_and_attaches_translation() -> None:
    reasoner = FakeReasoner(
        default=(
            '{"finding": "POSITIVE", "confidence": 0.82, '
            f'"quote": "{TH_CLAUSE_TEXT}", "reasoning": "จำกัดการโอนข้อมูล"}}'
        )
    )
    translator = RecordingTranslator()
    classifier = build_classifier(reasoner, translator=translator)
    clause = make_clause(TH_CLAUSE_TEXT, language="th")

    findings = classifier.classify(
        [clause], [make_indicator("6.4")], {"pdpa-2012": make_document_ref()}
    )

    finding = findings[0]
    # Original-language quote preserved unchanged (R14.3).
    assert finding.verbatim_text == TH_CLAUSE_TEXT
    assert finding.language == "th"
    # English translation attached alongside (R14.4).
    assert finding.verbatim_text_translation is not None
    assert finding.verbatim_text_translation.startswith("[th->en]")
    assert translator.calls and translator.calls[0][1] == "th"


def test_classify_english_finding_skips_translator() -> None:
    reasoner = FakeReasoner(
        default=(
            '{"finding": "POSITIVE", "confidence": 0.9, '
            f'"quote": "{EN_CLAUSE_TEXT}", "reasoning": "x"}}'
        )
    )
    translator = RecordingTranslator()
    classifier = build_classifier(reasoner, translator=translator)
    clause = make_clause(EN_CLAUSE_TEXT)

    findings = classifier.classify(
        [clause], [make_indicator("6.4")], {"pdpa-2012": make_document_ref()}
    )

    assert findings[0].verbatim_text_translation is None
    assert translator.calls == []  # never invoked for English (R14.4)


# --------------------------------------------------------------------------- #
# Pipeline uniformity across indicators (R3.6, R3.7, R3.9)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("indicator_id", ["6.1", "6.5", "7.1", "7.4", "8.2", "12.3"])
def test_classify_runs_identical_path_for_all_indicators(indicator_id: str) -> None:
    quote = (
        "An organisation shall not transfer any personal data to a country or "
        "territory outside Singapore except in accordance with requirements"
    )
    reasoner = FakeReasoner(
        default=(
            f'{{"indicator": "{indicator_id}", "finding": "POSITIVE", '
            f'"confidence": 0.9, "quote": "{quote}", "reasoning": "x"}}'
        )
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)

    findings = classifier.classify(
        [clause], [make_indicator(indicator_id)], {"pdpa-2012": make_document_ref()}
    )

    assert len(findings) == 1
    assert findings[0].indicator == indicator_id
    assert findings[0].finding == FindingType.POSITIVE


def test_classify_emits_one_finding_per_indicator_in_order() -> None:
    reasoner = FakeReasoner(
        default='{"finding": "NO_EVIDENCE", "confidence": 0.0, "quote": ""}'
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)
    indicators = [make_indicator("6.1"), make_indicator("7.2"), make_indicator("8.3")]

    findings = classifier.classify(
        [clause], indicators, {"pdpa-2012": make_document_ref()}
    )

    # One clause * three indicators -> three findings, in indicator input order.
    assert [f.indicator for f in findings] == ["6.1", "7.2", "8.3"]


# --------------------------------------------------------------------------- #
# Deterministic decoding (R15.3, R15.4)
# --------------------------------------------------------------------------- #


def test_classify_applies_deterministic_decoding_options() -> None:
    reasoner = FakeReasoner(
        default='{"finding": "NO_EVIDENCE", "confidence": 0.0, "quote": ""}'
    )
    classifier = build_classifier(reasoner, seed=42)
    clause = make_clause(EN_CLAUSE_TEXT)

    classifier.classify([clause], [make_indicator("6.4")], {"pdpa-2012": make_document_ref()})

    assert len(reasoner.calls) == 1
    options = reasoner.calls[0]["options"]
    assert options["temperature"] == 0.0
    assert options["top_p"] == 1.0
    assert options["seed"] == 42
    assert reasoner.calls[0]["role"] == "reasoner"


def test_classify_seed_argument_overrides_instance_seed() -> None:
    reasoner = FakeReasoner(
        default='{"finding": "NO_EVIDENCE", "confidence": 0.0, "quote": ""}'
    )
    classifier = build_classifier(reasoner, seed=7)
    clause = make_clause(EN_CLAUSE_TEXT)

    classifier.classify(
        [clause], [make_indicator("6.4")], {"pdpa-2012": make_document_ref()}, seed=99
    )

    assert reasoner.calls[0]["options"]["seed"] == 99


def test_classify_repeatable_across_runs() -> None:
    raw = (
        '{"finding": "POSITIVE", "confidence": 0.9, '
        f'"quote": "{EN_CLAUSE_TEXT}", "reasoning": "stable"}}'
    )
    clause = make_clause(EN_CLAUSE_TEXT)
    indicator = make_indicator("6.4")

    first = build_classifier(FakeReasoner(default=raw)).classify(
        [clause], [indicator], {"pdpa-2012": make_document_ref()}
    )
    second = build_classifier(FakeReasoner(default=raw)).classify(
        [clause], [indicator], {"pdpa-2012": make_document_ref()}
    )

    assert first[0].model_dump() == second[0].model_dump()


# --------------------------------------------------------------------------- #
# Active-learning few-shot injection (R13.3) and error handling
# --------------------------------------------------------------------------- #


def test_classify_injects_correction_few_shots_into_prompt() -> None:
    reasoner = FakeReasoner(
        default='{"finding": "NO_EVIDENCE", "confidence": 0.0, "quote": ""}'
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)
    few_shots = [
        CorrectionExample(
            clause_text="Some prior clause text",
            original_label="6.2",
            corrected_label="6.4",
        )
    ]

    classifier.classify(
        [clause],
        [make_indicator("6.4")],
        {"pdpa-2012": make_document_ref()},
        few_shots=few_shots,
    )

    prompt = reasoner.calls[0]["prompt"]
    assert "reviewer-verified corrections" in prompt
    assert "Some prior clause text" in prompt
    assert "CORRECTED TO: 6.4" in prompt


def test_classify_raises_when_document_ref_missing() -> None:
    reasoner = FakeReasoner(
        default='{"finding": "NO_EVIDENCE", "confidence": 0.0, "quote": ""}'
    )
    classifier = build_classifier(reasoner)
    clause = make_clause(EN_CLAUSE_TEXT)

    with pytest.raises(KeyError, match="no DocumentRef"):
        classifier.classify([clause], [make_indicator("6.4")], {})
