"""5-Layer Anti-Hallucination Framework.

A pipeline of pure verification gates applied to every candidate finding, in
order: (1) context isolation, (2) verbatim locking, (3) dual-path verification,
(4) source authority gate, (5) confidence thresholding. Also enforces the export
gate: a finding is exportable iff it has recorded human sign-off.
(Requirements 8, 15.5)

Implemented so far:

* **Layer 1 — Context Isolation** (R8.1): :func:`build_context` assembles a pure,
  isolated classifier context (clause text + fixed isolation prompt only).
* **Layer 2 — Verbatim Locking** (R8.2, R8.3): :func:`verbatim_ok` /
  :func:`verbatim_gate` enforce the ``>=20 words AND normalized Levenshtein < 5%``
  rule against the stored source, rejecting on mismatch.
* **Layer 3 — Dual-Path Verification** (R8.4, R8.5, R15.5): :func:`dual_path_gate`
  runs an independent keyword/regex baseline alongside the LLM path, records a
  :class:`~aegis.models.finding.VerificationPath` on every finding, and flags
  LLM-yes / keyword-no disagreements for human review.
* **Layer 4 — Source Authority Gate** (R8.6, R8.7): :func:`authority_gate` lets
  Tier-1 findings stand as authoritative, flags Tier-2 findings for
  secondary-source verification, and rejects Tier-3 sources as authoritative —
  downgrading them to a non-binding ``NO_EVIDENCE`` note.
* **Layer 5 — Confidence Thresholding** (R8.8-R8.10): :func:`confidence_gate`
  rejects confidence ``< 0.6``, requires human approval on ``[0.6, 0.8]``, and
  accepts ``> 0.8`` pending sign-off.
* **Export gate** (R8.11, R8.12): :func:`export_gate` / :func:`is_exportable`
  enforce that a finding is exportable iff it carries a recorded human sign-off.
"""

from aegis.antihallucination.authority_gate import (
    AuthorityResult,
    authority_gate,
    downgrade_to_non_binding,
    is_authoritative_tier,
)
from aegis.antihallucination.confidence_gate import (
    APPROVAL_UPPER,
    REJECT_BELOW,
    ConfidenceBand,
    ConfidenceResult,
    classify_confidence,
    confidence_gate,
    export_gate,
    is_exportable,
)
from aegis.antihallucination.context_isolation import (
    ISOLATION_SYSTEM_PROMPT,
    IsolatedContext,
    build_context,
)
from aegis.antihallucination.dual_path import (
    DualPathResult,
    KeywordBaselineResult,
    build_verification_path,
    dual_path_gate,
    run_keyword_baseline,
    verify_dual_path,
)
from aegis.antihallucination.gates import Decision, GateResult
from aegis.antihallucination.verbatim_locking import (
    LEVENSHTEIN_RATIO_THRESHOLD,
    MIN_VERBATIM_WORDS,
    best_window,
    normalize,
    normalized_levenshtein_ratio,
    verbatim_gate,
    verbatim_ok,
    word_count,
)

__all__ = [
    # gate vocabulary
    "Decision",
    "GateResult",
    # Layer 1 — context isolation
    "ISOLATION_SYSTEM_PROMPT",
    "IsolatedContext",
    "build_context",
    # Layer 2 — verbatim locking
    "LEVENSHTEIN_RATIO_THRESHOLD",
    "MIN_VERBATIM_WORDS",
    "normalize",
    "word_count",
    "best_window",
    "normalized_levenshtein_ratio",
    "verbatim_ok",
    "verbatim_gate",
    # Layer 3 — dual-path verification
    "KeywordBaselineResult",
    "DualPathResult",
    "run_keyword_baseline",
    "build_verification_path",
    "dual_path_gate",
    "verify_dual_path",
    # Layer 4 — source authority gate
    "AuthorityResult",
    "is_authoritative_tier",
    "downgrade_to_non_binding",
    "authority_gate",
    # Layer 5 — confidence thresholding bands
    "ConfidenceBand",
    "REJECT_BELOW",
    "APPROVAL_UPPER",
    "ConfidenceResult",
    "classify_confidence",
    "confidence_gate",
    # export gate
    "is_exportable",
    "export_gate",
]
