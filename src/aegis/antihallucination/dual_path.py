"""Layer 3 — Dual-Path Verification (R8.4, R8.5, R15.5).

The third anti-hallucination gate cross-checks the LLM against an *independent*
evidence path so a fabricated classification cannot pass silently. Two paths are
compared for every candidate finding (design §"Layer 3 — Dual-Path
Verification"):

* **Path A — the LLM verdict.** ``llm_found`` is ``True`` exactly when the
  classifier produced a positive finding (``FindingType.POSITIVE``); a
  ``NO_EVIDENCE`` / ``NO_EVIDENCE_FOUND`` result means the LLM found nothing.
* **Path B — the keyword/regex baseline.** :func:`run_keyword_baseline` runs the
  indicator's compiled :class:`~aegis.indicators.compiler.KeywordMatchers`
  (built by the Indicator Engine from the indicator's keywords and deontic
  signals, R9.3) against the source text, with **no LLM involvement** (R8.4).

The gate records a :class:`~aegis.models.finding.VerificationPath`
``{llm_found, keyword_baseline_found, paths_agree}`` on *every* finding
(Property 26, R15.5) and resolves disagreements (design flowchart):

* **LLM-yes / keyword-no** → ``FLAG`` for human review — a positive finding with
  no supporting terms is a possible hallucination (R8.5, Property 27).
* **keyword-yes / LLM-no** → ``rerun_recommended`` — the baseline found terms the
  LLM missed; the design re-runs the LLM once with the matched passage
  highlighted and re-enters Layer 2. The gate itself stays pure (it cannot call
  the model), so it passes the candidate through while signalling the re-run.
* **agreement** (both yes or both no) → ``PASS``.

**Deontic discrimination** is enforced here (design §"Layer 3", ``MASTER_PLAN``
§5 false-positive case): when an indicator distinguishes binding from advisory
language, a passage carrying only advisory signals ("should consider",
"recommended") with no mandatory signal ("shall", "must") does **not** let the
baseline confirm a mandatory classification. That conflict drives the baseline to
``keyword_baseline_found = False``, so an advisory-only passage the LLM read as a
binding requirement surfaces as an LLM-yes / keyword-no disagreement and is
flagged.

Every function here is pure and deterministic — the same candidate, matchers,
and source text always yield the same recorded path and verdict — which is a
precondition for reproducibility (R15) and what makes Properties 26 and 27
directly assertable on the returned values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from aegis.antihallucination.gates import GateResult
from aegis.indicators.compiler import KeywordMatchers
from aegis.models.finding import CandidateFinding, FindingType, VerificationPath

__all__ = [
    "KeywordBaselineResult",
    "DualPathResult",
    "run_keyword_baseline",
    "build_verification_path",
    "dual_path_gate",
    "verify_dual_path",
]


@dataclass(frozen=True)
class KeywordBaselineResult:
    """Outcome of the independent keyword/regex baseline search (R8.4).

    ``found`` is the baseline's verdict — whether the source text carries
    indicator-specific supporting terms — *after* deontic discrimination. The
    raw components are retained for the audit trail:

    * ``matched_keywords`` — the defined indicator keywords present in the text;
    * ``matched_mandatory`` / ``matched_advisory`` — the deontic signal phrases
      present, used to tell binding from advisory language;
    * ``deontic_conflict`` — ``True`` when the indicator distinguishes binding
      language but only advisory signals are present, which suppresses ``found``
      so an advisory-only passage cannot confirm a mandatory classification.

    The object is frozen so a recorded baseline cannot be mutated after the fact.
    """

    found: bool
    matched_keywords: tuple[str, ...] = ()
    matched_mandatory: tuple[str, ...] = ()
    matched_advisory: tuple[str, ...] = ()
    deontic_conflict: bool = False


@dataclass(frozen=True)
class DualPathResult:
    """The complete Layer 3 outcome for one candidate finding.

    Bundles the gate ``verdict`` (PASS / FLAG), the
    :class:`~aegis.models.finding.VerificationPath` recorded on the finding
    (R15.5), the underlying ``baseline`` detail, and ``rerun_recommended`` — set
    when the baseline found supporting terms the LLM missed (keyword-yes /
    LLM-no), which the design resolves by re-running the LLM once with the
    matched passage highlighted.
    """

    verdict: GateResult
    verification_path: VerificationPath
    baseline: KeywordBaselineResult
    rerun_recommended: bool = field(default=False)

    @property
    def paths_agree(self) -> bool:
        """Convenience accessor for ``verification_path.paths_agree``."""
        return self.verification_path.paths_agree

    @property
    def flagged(self) -> bool:
        """True iff the gate flagged the finding for human review (R8.5)."""
        return self.verdict.flagged


def run_keyword_baseline(matchers: KeywordMatchers, text: str) -> KeywordBaselineResult:
    """Run the independent keyword/regex baseline over ``text`` (R8.4).

    Searches ``text`` with the indicator's compiled keyword patterns and deontic
    signal patterns — entirely independent of the LLM. The baseline reports
    ``found = True`` when at least one indicator keyword is present, *unless*
    deontic discrimination applies: if the indicator defines mandatory signals
    (so it distinguishes binding from advisory language) and the text carries
    advisory signals but no mandatory signal, the binding classification is not
    confirmed and ``found`` is suppressed to ``False`` (``deontic_conflict``).

    Pure and deterministic: the same matchers and text always yield the same
    result.
    """
    matched_keywords = tuple(matchers.matched_keywords(text))
    matched_mandatory = tuple(matchers.matched_mandatory(text))
    matched_advisory = tuple(matchers.matched_advisory(text))

    # The indicator distinguishes binding from advisory language only if it
    # defines mandatory deontic signals. When it does, advisory-only phrasing
    # (advisory present, mandatory absent) must not confirm a mandatory finding.
    distinguishes_binding = bool(matchers.mandatory_matches)
    deontic_conflict = (
        distinguishes_binding
        and bool(matched_advisory)
        and not bool(matched_mandatory)
    )

    found = bool(matched_keywords) and not deontic_conflict
    return KeywordBaselineResult(
        found=found,
        matched_keywords=matched_keywords,
        matched_mandatory=matched_mandatory,
        matched_advisory=matched_advisory,
        deontic_conflict=deontic_conflict,
    )


def build_verification_path(
    llm_found: bool, keyword_baseline_found: bool
) -> VerificationPath:
    """Assemble the recorded :class:`VerificationPath` for a finding (R15.5).

    ``paths_agree`` is ``True`` exactly when the two boolean verdicts coincide,
    so the recorded path is a faithful, self-consistent summary of the two
    independent searches.
    """
    return VerificationPath(
        llm_found=llm_found,
        keyword_baseline_found=keyword_baseline_found,
        paths_agree=(llm_found == keyword_baseline_found),
    )


def dual_path_gate(
    cf: CandidateFinding,
    matchers: KeywordMatchers,
    *,
    baseline_text: str | None = None,
) -> DualPathResult:
    """Apply Layer 3 to a candidate finding, returning a :class:`DualPathResult`.

    The LLM path is read from the candidate (``llm_found`` iff the finding is
    ``POSITIVE``); the keyword baseline runs over ``baseline_text`` — the text
    the baseline searches "in the same document" (R8.4) — which defaults to the
    candidate's verbatim quote when not supplied. The recorded
    :class:`VerificationPath` is always produced (Property 26), and the verdict
    follows the disagreement rules:

    * LLM-yes / keyword-no → ``FLAG`` (possible hallucination, R8.5);
    * keyword-yes / LLM-no → ``PASS`` with ``rerun_recommended=True`` (possible
      miss; the design re-runs the LLM once with the matched passage
      highlighted);
    * agreement → ``PASS``.
    """
    text = cf.verbatim_text if baseline_text is None else baseline_text
    baseline = run_keyword_baseline(matchers, text)

    llm_found = cf.finding == FindingType.POSITIVE
    keyword_baseline_found = baseline.found
    path = build_verification_path(llm_found, keyword_baseline_found)

    if llm_found and not keyword_baseline_found:
        verdict = GateResult(
            "FLAG",
            (
                "LLM produced a finding but the keyword baseline found no "
                "supporting terms; flagged for human review (R8.5)"
            ),
        )
        return DualPathResult(verdict, path, baseline, rerun_recommended=False)

    if keyword_baseline_found and not llm_found:
        verdict = GateResult(
            "PASS",
            (
                "keyword baseline found supporting terms the LLM missed; "
                "re-run the LLM with the matched passage highlighted"
            ),
        )
        return DualPathResult(verdict, path, baseline, rerun_recommended=True)

    verdict = GateResult(
        "PASS",
        (
            "LLM and keyword baseline agree "
            f"(both {'found evidence' if llm_found else 'found no evidence'})"
        ),
    )
    return DualPathResult(verdict, path, baseline, rerun_recommended=False)


def verify_dual_path(
    cf: CandidateFinding,
    matchers: KeywordMatchers,
    *,
    baseline_text: str | None = None,
) -> tuple[CandidateFinding, DualPathResult]:
    """Run Layer 3 and stamp the recorded path onto the candidate (R15.5).

    Returns the candidate with its ``verification_path`` populated (a copy — the
    input is never mutated) alongside the full :class:`DualPathResult`. This is
    the convenience entry point the pipeline uses so the dual-path outcome is
    recorded on every finding before it proceeds to Layer 4.
    """
    result = dual_path_gate(cf, matchers, baseline_text=baseline_text)
    recorded = cf.model_copy(update={"verification_path": result.verification_path})
    return recorded, result
