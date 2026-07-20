"""Unit tests for Anti-Hallucination Layer 3 — Dual-Path Verification (task 7.5).

Layer 3 (R8.4, R8.5, R15.5) runs an independent keyword/regex baseline alongside
the LLM path, records ``VerificationPath{llm_found, keyword_baseline_found,
paths_agree}`` on every finding, and flags LLM-yes / keyword-no disagreements for
human review.
"""

from __future__ import annotations

from datetime import UTC, datetime

from aegis.antihallucination import (
    DualPathResult,
    KeywordBaselineResult,
    build_verification_path,
    dual_path_gate,
    run_keyword_baseline,
    verify_dual_path,
)
from aegis.indicators import (
    DeonticSignals,
    FewShotExample,
    Indicator,
    compile_indicator,
)
from aegis.indicators.compiler import KeywordMatchers
from aegis.models import (
    AuthorityTier,
    CandidateFinding,
    Citation,
    FindingType,
    VerificationPath,
)

# A localization clause that contains an indicator keyword AND a mandatory signal.
LOCALIZATION_SOURCE = (
    "All personal data of citizens shall be stored within servers located in "
    "the territory of Singapore and must not be transferred to any data centre "
    "located in another jurisdiction without prior written approval."
)

# An advisory-only passage: carries the keyword but only advisory deontic signals.
ADVISORY_SOURCE = (
    "Vendors are encouraged to keep personal data stored within local hosting "
    "facilities and it is recommended that they should consider local servers "
    "wherever this is commercially practicable for their own operations."
)

# A passage with no indicator keyword at all.
UNRELATED_SOURCE = (
    "Every applicant for an electronic signature certificate shall submit the "
    "prescribed particulars to the certifying authority before any issuance is "
    "granted under the relevant provisions of this Act and its regulations."
)


def make_indicator() -> Indicator:
    return Indicator(
        id="6.2",
        name="Local storage requirements (data localization)",
        definition=(
            "Laws requiring that certain data be stored on servers physically "
            "located within the country's territory."
        ),
        keywords=[
            "stored within",
            "data centre located in",
            "servers located in the territory",
        ],
        deontic_signals=DeonticSignals(
            mandatory=["shall", "must", "required to"],
            advisory=["should consider", "recommended", "encouraged"],
        ),
        few_shot_examples=[
            FewShotExample(
                text="All personal data shall be stored within local servers.",
                finding="YES",
                reasoning="Mandatory localization requirement.",
            ),
        ],
    )


def make_matchers() -> KeywordMatchers:
    return compile_indicator("RDTII 2.1", 6, make_indicator()).matchers


def make_citation() -> Citation:
    return Citation(
        document_title="PDPA 2012",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 6, 15, tzinfo=UTC),
        document_sha256="a" * 64,
        char_offset_start=0,
        char_offset_end=len(LOCALIZATION_SOURCE),
        authority_tier=AuthorityTier.TIER_1,
    )


def make_candidate(
    verbatim_text: str, *, finding: FindingType = FindingType.POSITIVE
) -> CandidateFinding:
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="6.2",
        finding=finding,
        confidence=0.0 if finding != FindingType.POSITIVE else 0.9,
        citation=make_citation(),
        verbatim_text=verbatim_text,
        reasoning="Test candidate.",
    )


# --------------------------------------------------------------------------- #
# run_keyword_baseline — the independent Path B
# --------------------------------------------------------------------------- #


def test_baseline_finds_keyword_with_mandatory_signal() -> None:
    result = run_keyword_baseline(make_matchers(), LOCALIZATION_SOURCE)
    assert isinstance(result, KeywordBaselineResult)
    assert result.found is True
    assert "stored within" in result.matched_keywords
    assert "shall" in result.matched_mandatory
    assert result.deontic_conflict is False


def test_baseline_suppresses_advisory_only_passage() -> None:
    # Keyword present, but only advisory deontic signals -> binding not confirmed.
    result = run_keyword_baseline(make_matchers(), ADVISORY_SOURCE)
    assert result.matched_keywords  # the keyword "stored within" is present
    assert result.matched_advisory
    assert not result.matched_mandatory
    assert result.deontic_conflict is True
    assert result.found is False


def test_baseline_reports_not_found_when_no_keyword_present() -> None:
    result = run_keyword_baseline(make_matchers(), UNRELATED_SOURCE)
    assert result.matched_keywords == ()
    assert result.found is False
    assert result.deontic_conflict is False


def test_baseline_is_deterministic() -> None:
    matchers = make_matchers()
    first = run_keyword_baseline(matchers, LOCALIZATION_SOURCE)
    second = run_keyword_baseline(matchers, LOCALIZATION_SOURCE)
    assert first == second


# --------------------------------------------------------------------------- #
# build_verification_path — paths_agree bookkeeping (R15.5)
# --------------------------------------------------------------------------- #


def test_build_verification_path_agreement_and_disagreement() -> None:
    assert build_verification_path(True, True).paths_agree is True
    assert build_verification_path(False, False).paths_agree is True
    assert build_verification_path(True, False).paths_agree is False
    assert build_verification_path(False, True).paths_agree is False


# --------------------------------------------------------------------------- #
# dual_path_gate — verdict + recorded path (Property 26, 27)
# --------------------------------------------------------------------------- #


def test_gate_records_path_and_passes_on_agreement() -> None:
    cf = make_candidate(LOCALIZATION_SOURCE, finding=FindingType.POSITIVE)
    result = dual_path_gate(cf, make_matchers(), baseline_text=LOCALIZATION_SOURCE)

    assert isinstance(result, DualPathResult)
    assert result.verification_path == VerificationPath(
        llm_found=True, keyword_baseline_found=True, paths_agree=True
    )
    assert result.verdict.decision == "PASS"
    assert result.rerun_recommended is False


def test_gate_flags_llm_yes_keyword_no() -> None:
    # LLM produced a positive finding but the quote has no supporting terms.
    cf = make_candidate(UNRELATED_SOURCE, finding=FindingType.POSITIVE)
    result = dual_path_gate(cf, make_matchers(), baseline_text=UNRELATED_SOURCE)

    assert result.verification_path.llm_found is True
    assert result.verification_path.keyword_baseline_found is False
    assert result.verification_path.paths_agree is False
    assert result.verdict.decision == "FLAG"
    assert result.flagged is True
    assert result.rerun_recommended is False


def test_gate_flags_advisory_only_positive_finding() -> None:
    # The deontic-discrimination false-positive case: advisory-only passage that
    # the LLM read as a binding requirement is flagged (LLM-yes / keyword-no).
    cf = make_candidate(ADVISORY_SOURCE, finding=FindingType.POSITIVE)
    result = dual_path_gate(cf, make_matchers(), baseline_text=ADVISORY_SOURCE)

    assert result.baseline.deontic_conflict is True
    assert result.verification_path.paths_agree is False
    assert result.verdict.decision == "FLAG"


def test_gate_recommends_rerun_on_keyword_yes_llm_no() -> None:
    # Baseline finds supporting terms the LLM missed -> pass but recommend re-run.
    cf = make_candidate("", finding=FindingType.NO_EVIDENCE)
    result = dual_path_gate(cf, make_matchers(), baseline_text=LOCALIZATION_SOURCE)

    assert result.verification_path.llm_found is False
    assert result.verification_path.keyword_baseline_found is True
    assert result.verification_path.paths_agree is False
    assert result.verdict.decision == "PASS"
    assert result.rerun_recommended is True


def test_gate_passes_on_mutual_no_evidence_agreement() -> None:
    cf = make_candidate("", finding=FindingType.NO_EVIDENCE)
    result = dual_path_gate(cf, make_matchers(), baseline_text=UNRELATED_SOURCE)

    assert result.verification_path == VerificationPath(
        llm_found=False, keyword_baseline_found=False, paths_agree=True
    )
    assert result.verdict.decision == "PASS"
    assert result.rerun_recommended is False


def test_gate_defaults_baseline_text_to_verbatim_quote() -> None:
    cf = make_candidate(LOCALIZATION_SOURCE, finding=FindingType.POSITIVE)
    # No baseline_text supplied -> falls back to the candidate's verbatim quote.
    result = dual_path_gate(cf, make_matchers())
    assert result.verification_path.keyword_baseline_found is True
    assert result.verdict.decision == "PASS"


# --------------------------------------------------------------------------- #
# verify_dual_path — stamps the path onto the candidate without mutating input
# --------------------------------------------------------------------------- #


def test_verify_dual_path_stamps_path_without_mutating_input() -> None:
    cf = make_candidate(LOCALIZATION_SOURCE, finding=FindingType.POSITIVE)
    assert cf.verification_path is None  # not yet recorded

    recorded, result = verify_dual_path(
        cf, make_matchers(), baseline_text=LOCALIZATION_SOURCE
    )

    # Input candidate is left untouched (pure copy semantics).
    assert cf.verification_path is None
    # The returned candidate carries the recorded dual-path result (R15.5).
    assert recorded.verification_path == result.verification_path
    assert recorded.verification_path is not None
    assert recorded.verification_path.paths_agree is True


def test_dual_path_result_is_recorded_for_every_finding() -> None:
    # Property 26 in spirit: a path is recorded regardless of the verdict.
    matchers = make_matchers()
    for cf in (
        make_candidate(LOCALIZATION_SOURCE, finding=FindingType.POSITIVE),
        make_candidate(UNRELATED_SOURCE, finding=FindingType.POSITIVE),
        make_candidate("", finding=FindingType.NO_EVIDENCE),
    ):
        recorded, _ = verify_dual_path(cf, matchers)
        assert recorded.verification_path is not None
