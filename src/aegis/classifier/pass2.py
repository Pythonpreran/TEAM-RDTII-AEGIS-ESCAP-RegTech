"""Pass-2 Qwen chain-of-thought classification for the Two-Pass Classifier.

Pass 1 (:mod:`aegis.classifier.retrieval`) retrieves the top-``min(10, n)``
candidate clauses per compiled indicator. Pass 2 — implemented here — evaluates
each candidate with the reasoning model (Qwen 2.5 14B via Ollama) under
**deterministic decoding** (``temperature=0``, fixed ``top_p`` and ``seed``) and
turns the model's strict-JSON verdict into a :class:`~aegis.models.finding.CandidateFinding`.

Responsibilities (R3.2-R3.9, R14.2-R14.4, R15.3-R15.4)
-----------------------------------------------------
- **CoT evaluation, strict JSON (R3.2-R3.5).** Each candidate is evaluated with
  the compiled indicator's LLM prompt; the model returns
  ``{finding, confidence, quote, indicator, reasoning}`` which is parsed into an
  :class:`LlmVerdict`.
- **NO_EVIDENCE (R3.8).** When the verdict carries no evidence (explicit
  ``NO_EVIDENCE``/``NO`` or zero confidence) a ``NO_EVIDENCE`` candidate with
  ``confidence == 0.0`` is emitted and *no* positive finding is produced for that
  clause/indicator.
- **Verbatim is sliced, never regenerated (R3.4, R8.2 precondition).** The
  model's quote is *located* inside the candidate clause and the verbatim text is
  taken as the exact source slice via the Citation Engine, so the quote can never
  drift from the stored bytes.
- **Multilingual (R14.2-R14.4).** The original-language verbatim quote is
  preserved unchanged and an English translation (NLLB) is attached alongside for
  non-English clauses.
- **Uniformity (R3.6, R3.7, R3.9).** Indicators 6.1-6.5, 7.1-7.4 and any loaded
  bonus indicators (8.x/9.x/12.x) run this identical path — the compiled
  indicator is just data.
- **Determinism (R15.3, R15.4).** The reasoner is always invoked with
  ``temperature=0`` and a fixed ``seed``/``top_p``; combined with Pass-1's stable
  ordering this makes findings reproducible across runs.

Injectability / laziness
-------------------------
The reasoning backbone, the vector retriever, the citation engine, and the
translator are all injected. The backbone is only typed structurally
(:class:`ReasonerBackbone`), so this module imports no Ollama/ML dependency and
is fully unit-testable with fakes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from aegis.citation import CitationEngine
from aegis.classifier.retrieval import IndicatorQuery, Pass1Retriever
from aegis.classifier.translation import IdentityTranslator, Translator, normalize_lang
from aegis.indicators.compiler import CompiledIndicator
from aegis.learning.corrections import CorrectionExample
from aegis.models.document import Clause, StoredDocument
from aegis.models.finding import CandidateFinding, Citation, FindingType

__all__ = [
    "REASONER_ROLE",
    "ReasonerBackbone",
    "DocumentRef",
    "ClauseContext",
    "ContextProvider",
    "FewShotProvider",
    "LlmVerdict",
    "VerdictParseError",
    "Pass2Classifier",
    "parse_llm_verdict",
    "normalize_finding_type",
]

#: The swappable model role used for chain-of-thought reasoning. Passing the
#: string keeps this module decoupled from :mod:`aegis.llm`; ``LLMBackbone``
#: accepts it directly (``ModelRole("reasoner")``).
REASONER_ROLE = "reasoner"

# Deterministic decoding overrides applied on every reasoner call (R15.3, R15.4).
# top_p/temperature pin the distribution; seed makes sampling reproducible.
_DETERMINISTIC_DECODING: dict[str, Any] = {"temperature": 0.0, "top_p": 1.0}

# Verdict-string vocabulary. The compiled prompt emits ``NO_EVIDENCE`` for the
# no-evidence case, but few-shot examples may train ``YES``/``NO`` style labels,
# so both vocabularies are normalized.
_POSITIVE_TOKENS: frozenset[str] = frozenset(
    {"positive", "yes", "y", "found", "present", "match", "true", "evidence"}
)
_NEGATIVE_TOKENS: frozenset[str] = frozenset(
    {"no_evidence", "no", "n", "none", "negative", "absent", "false", "not_found"}
)


# --------------------------------------------------------------------------- #
# Injected collaborators
# --------------------------------------------------------------------------- #


@runtime_checkable
class ReasonerBackbone(Protocol):
    """Structural type for the reasoning entry point of :class:`~aegis.llm.LLMBackbone`.

    Only ``generate`` is required. Declaring it structurally lets Pass 2 run
    against the real backbone in production and a deterministic fake in tests,
    without importing the Ollama-dependent backbone module.
    """

    def generate(
        self,
        role: Any,
        prompt: str,
        *,
        options: dict[str, Any] | None = ...,
        **kwargs: Any,
    ) -> Any: ...  # pragma: no cover - protocol


@dataclass(frozen=True)
class DocumentRef:
    """The per-document context Pass 2 needs to build a finding's citation.

    Pairs the content-addressed :class:`StoredDocument` (source URL, retrieval
    timestamp, SHA-256, authority tier, jurisdiction) with the human-readable
    ``title`` and optional locally supported ``law_number`` (which live on the
    extraction-time ``StructuredDocument``, not on the stored bytes). Keyed by
    ``document_id`` in the map passed to
    :meth:`Pass2Classifier.classify`.
    """

    stored: StoredDocument
    title: str
    law_number: str | None = None

    @property
    def jurisdiction(self) -> str:
        return self.stored.provenance.jurisdiction


@dataclass(frozen=True)
class ClauseContext:
    """Per-clause enrichment the agents contribute before Pass-2 evaluation.

    Produced by an injected :data:`ContextProvider` (typically driven by the
    Cross-Reference Agent). ``reference_context`` is the resolved referenced-
    provision text appended to the clause as additional classifier context
    (R4.5); ``cross_reference_labels`` are the human-readable citation labels
    recorded on the resulting finding (surfaced in the Audit UI, R10.4).
    """

    reference_context: str = ""
    cross_reference_labels: tuple[str, ...] = ()


#: Supplies per-clause :class:`ClauseContext` (cross-reference text + labels).
#: Returning an empty context (the default) leaves the clause unchanged, so the
#: classifier behaves identically to task 9.1 when no provider is wired (R4.5).
ContextProvider = Callable[[Clause], ClauseContext]

#: Supplies per-clause reviewer-correction few-shots for prompt injection (R13.3).
#: A clause-keyed callable so the Active Learning Module can retrieve the
#: corrections most similar to *this* clause rather than a single batch set.
FewShotProvider = Callable[[Clause], Sequence[CorrectionExample]]


# --------------------------------------------------------------------------- #
# Parsed LLM verdict
# --------------------------------------------------------------------------- #


class VerdictParseError(ValueError):
    """The reasoner response did not contain parseable strict JSON (R3.2)."""


@dataclass(frozen=True)
class LlmVerdict:
    """The parsed, normalized result of one Pass-2 reasoning call (R3.2-R3.5, R3.8).

    ``finding`` is normalized to a :class:`FindingType`; ``confidence`` is clamped
    to ``[0, 1]``; ``quote`` is the model's claimed supporting passage (located
    and re-sliced from the source before it ever reaches a finding); ``reasoning``
    is the one-sentence justification (R3.5); ``matched_indicator`` echoes the
    indicator under evaluation (R3.5).
    """

    finding: FindingType
    confidence: float
    quote: str
    matched_indicator: str
    reasoning: str
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_positive(self) -> bool:
        return self.finding == FindingType.POSITIVE


# --------------------------------------------------------------------------- #
# Strict-JSON parsing
# --------------------------------------------------------------------------- #


def _coerce_confidence(value: Any) -> float:
    """Coerce a raw confidence to a float clamped to ``[0.0, 1.0]`` (R3.3)."""
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.0
    if conf < 0.0:
        return 0.0
    if conf > 1.0:
        return 1.0
    return conf


def normalize_finding_type(raw_finding: Any, confidence: float, quote: str) -> FindingType:
    """Normalize a raw verdict label into a :class:`FindingType` (R3.8).

    A finding is ``POSITIVE`` only when the label denotes presence *and* there is
    non-zero confidence *and* a non-empty supporting quote; otherwise it is
    ``NO_EVIDENCE``. This makes the no-evidence path the safe default and
    guarantees a zero-confidence or quote-less result can never be positive
    (R3.8 — "NO_EVIDENCE with confidence 0.0; never emit a positive finding").
    """
    token = str(raw_finding or "").strip().lower().replace(" ", "_")
    is_positive_label = token in _POSITIVE_TOKENS
    # An explicit negative label always wins; otherwise require a positive label.
    if token in _NEGATIVE_TOKENS:
        return FindingType.NO_EVIDENCE
    if is_positive_label and confidence > 0.0 and quote.strip():
        return FindingType.POSITIVE
    return FindingType.NO_EVIDENCE


def _extract_json_object(text: str) -> str:
    """Return the first balanced ``{...}`` object found in ``text``.

    Tolerates markdown code fences and surrounding prose by scanning for the
    first ``{`` and tracking brace depth while respecting JSON string literals
    (so braces inside quoted text do not unbalance the scan).
    """
    start = text.find("{")
    if start == -1:
        raise VerdictParseError("no JSON object found in reasoner response")
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise VerdictParseError("unbalanced JSON object in reasoner response")


def _loads_verdict_json(text: str) -> dict[str, Any]:
    """Parse the reasoner's strict-JSON verdict, tolerating fences/prose."""
    stripped = text.strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        data = json.loads(_extract_json_object(stripped))
    if not isinstance(data, dict):
        raise VerdictParseError(
            f"reasoner JSON must be an object, got {type(data).__name__}"
        )
    return data


def parse_llm_verdict(text: str, *, indicator_id: str) -> LlmVerdict:
    """Parse a reasoner response string into a normalized :class:`LlmVerdict`.

    Accepts both ``quote``/``verbatim_quote``/``verbatim`` and
    ``indicator``/``matched_indicator`` key spellings. ``indicator_id`` is the
    indicator under evaluation and is used as the fallback matched indicator so
    the verdict is always attributed (R3.5).
    """
    data = _loads_verdict_json(text)
    confidence = _coerce_confidence(data.get("confidence", 0.0))
    quote = str(
        data.get("quote")
        or data.get("verbatim_quote")
        or data.get("verbatim")
        or ""
    )
    matched = str(
        data.get("indicator") or data.get("matched_indicator") or indicator_id
    )
    reasoning = str(data.get("reasoning") or "")
    finding = normalize_finding_type(data.get("finding"), confidence, quote)
    # A no-evidence verdict carries no positive confidence (R3.8).
    if finding != FindingType.POSITIVE:
        confidence = 0.0
    return LlmVerdict(
        finding=finding,
        confidence=confidence,
        quote=quote,
        matched_indicator=matched,
        reasoning=reasoning,
        raw=data,
    )


def _extract_generation_text(response: Any) -> str:
    """Pull the generated text out of an Ollama-style generate/chat response."""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        if "response" in response:
            return str(response["response"])
        message = response.get("message")
        if isinstance(message, dict) and "content" in message:
            return str(message["content"])
    # Object-style responses (e.g. ollama's typed result).
    text = getattr(response, "response", None)
    if text is not None:
        return str(text)
    message = getattr(response, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content is not None:
            return str(content)
    raise VerdictParseError("reasoner response contained no text to parse")


# --------------------------------------------------------------------------- #
# Quote location (verbatim is an exact source slice, never regenerated)
# --------------------------------------------------------------------------- #


def _locate_quote(clause: Clause, quote: str) -> tuple[int, int]:
    """Return absolute ``(start, end)`` offsets of ``quote`` within ``clause``.

    The model's claimed quote is located inside the candidate clause text so the
    verbatim finding is an exact slice of stored source (R3.4) rather than
    regenerated text. Matching is attempted exactly first, then with flexible
    whitespace (newlines/spacing differences are common in extracted legal
    text). When the quote cannot be located the whole clause span is returned, so
    the emitted verbatim is always genuine source text.

    Offsets are absolute (into the document's canonical normalized buffer),
    computed from the clause's own ``char_offset_start`` plus the in-clause
    match position.
    """
    base = clause.char_offset_start
    full_span = (clause.char_offset_start, clause.char_offset_end)
    needle = quote.strip()
    if not needle:
        return full_span

    # 1) Exact substring match.
    idx = clause.text.find(needle)
    if idx != -1:
        return base + idx, base + idx + len(needle)

    # 2) Whitespace-tolerant match: collapse runs of whitespace in the needle to
    #    \s+ so spacing/newline differences still resolve to a real source span.
    pattern = re.escape(needle)
    pattern = re.sub(r"(?:\\\s)+|\s+", r"\\s+", pattern)
    match = re.search(pattern, clause.text, flags=re.UNICODE | re.DOTALL)
    if match is not None:
        return base + match.start(), base + match.end()

    # 3) Could not locate the quote — fall back to the entire clause (still an
    #    exact source slice; the verbatim-locking gate will judge sufficiency).
    return full_span


# --------------------------------------------------------------------------- #
# Pass-2 classifier
# --------------------------------------------------------------------------- #


@dataclass
class Pass2Classifier:
    """Evaluate Pass-1 candidates with the reasoner and emit candidate findings.

    Parameters
    ----------
    reasoner:
        The chain-of-thought backbone (Qwen via :class:`~aegis.llm.LLMBackbone`
        in production; any :class:`ReasonerBackbone` in tests).
    retriever:
        The Pass-1 retriever holding/queried for candidate clauses per indicator.
    citation_engine:
        Builds exact citations and slices verbatim quotes. Defaults to a fresh
        :class:`~aegis.citation.CitationEngine`.
    translator:
        Produces English translations for non-English findings (R14.4). Defaults
        to :class:`~aegis.classifier.translation.IdentityTranslator`; inject an
        ``NllbTranslator`` in production.
    seed:
        Fixed decoding seed for reproducibility (R15.4). When set it is passed on
        every reasoner call; ``None`` defers to the backbone's own fixed default.
    """

    reasoner: ReasonerBackbone
    retriever: Pass1Retriever
    citation_engine: CitationEngine = field(default_factory=CitationEngine)
    translator: Translator = field(default_factory=IdentityTranslator)
    seed: int | None = None

    # -- public API ---------------------------------------------------------- #

    def classify(
        self,
        clauses: Sequence[Clause],
        indicators: Sequence[CompiledIndicator],
        documents: Mapping[str, DocumentRef],
        *,
        few_shots: Sequence[CorrectionExample] = (),
        few_shot_provider: FewShotProvider | None = None,
        context_provider: ContextProvider | None = None,
        seed: int | None = None,
    ) -> list[CandidateFinding]:
        """Run Pass 1 + Pass 2 over ``clauses`` for every compiled ``indicator``.

        Clauses are indexed once, then for each indicator the top-``min(10, n)``
        candidates are evaluated by the reasoner. Every candidate yields exactly
        one :class:`CandidateFinding` (``POSITIVE`` or ``NO_EVIDENCE``), so the
        no-evidence path is explicit and never silently dropped (R3.8, R3.2). The
        identical path runs for mandatory (6.x/7.x) and loaded bonus indicators
        (R3.6, R3.7, R3.9). Output order is deterministic: indicators in input
        order, candidates in Pass-1's stable order (R15.3, R15.4).

        Agent enrichment (task 19.1)
        ----------------------------
        ``context_provider`` supplies per-clause :class:`ClauseContext` so the
        Cross-Reference Agent's resolved-provision text is appended to the clause
        as additional reasoning context (R4.5) and its citation labels are
        recorded on the resulting finding (R10.4). ``few_shot_provider`` supplies
        per-clause reviewer corrections from the Active Learning Module (R13.3);
        when both it and the batch ``few_shots`` are given, the per-clause result
        takes precedence. Both default to the task-9.1 behaviour (no enrichment).
        """
        if clauses:
            self.retriever.index_clauses(clauses)
        run_seed = seed if seed is not None else self.seed

        findings: list[CandidateFinding] = []
        for indicator in indicators:
            query = IndicatorQuery.from_text(
                indicator.indicator_id, indicator.embedding_query
            )
            for candidate in self.retriever.retrieve(query):
                clause = candidate.clause
                clause_few_shots = (
                    few_shot_provider(clause)
                    if few_shot_provider is not None
                    else few_shots
                )
                context = (
                    context_provider(clause)
                    if context_provider is not None
                    else None
                )
                findings.append(
                    self._evaluate(
                        clause,
                        indicator,
                        documents,
                        few_shots=clause_few_shots,
                        context=context,
                        seed=run_seed,
                    )
                )
        return findings

    # -- per-candidate evaluation ------------------------------------------- #

    def _evaluate(
        self,
        clause: Clause,
        indicator: CompiledIndicator,
        documents: Mapping[str, DocumentRef],
        *,
        few_shots: Sequence[CorrectionExample],
        context: ClauseContext | None = None,
        seed: int | None,
    ) -> CandidateFinding:
        """Evaluate one clause against one indicator into a :class:`CandidateFinding`."""
        doc_ref = documents.get(clause.document_id)
        if doc_ref is None:
            raise KeyError(
                f"no DocumentRef supplied for clause document_id "
                f"{clause.document_id!r}; the classifier needs the stored "
                "document to build a citation"
            )

        verdict = self._reason(clause, indicator, few_shots, context, seed)

        cross_reference_labels = list(context.cross_reference_labels) if context else []
        if verdict.finding != FindingType.POSITIVE:
            return self._build_no_evidence(
                clause, indicator, doc_ref, verdict, cross_reference_labels
            )
        return self._build_positive(
            clause, indicator, doc_ref, verdict, cross_reference_labels
        )

    def _reason(
        self,
        clause: Clause,
        indicator: CompiledIndicator,
        few_shots: Sequence[CorrectionExample],
        context: ClauseContext | None,
        seed: int | None,
    ) -> LlmVerdict:
        """Render the prompt, call the reasoner deterministically, parse the verdict."""
        prompt = self._build_prompt(clause, indicator, few_shots, context)
        options = dict(_DETERMINISTIC_DECODING)
        if seed is not None:
            options["seed"] = seed
        response = self.reasoner.generate(REASONER_ROLE, prompt, options=options)
        text = _extract_generation_text(response)
        return parse_llm_verdict(text, indicator_id=indicator.indicator_id)

    # -- prompt assembly ----------------------------------------------------- #

    @staticmethod
    def _build_prompt(
        clause: Clause,
        indicator: CompiledIndicator,
        few_shots: Sequence[CorrectionExample],
        context: ClauseContext | None = None,
    ) -> str:
        """Render the compiled indicator prompt for ``clause`` plus correction shots.

        The compiled prompt already embeds the isolation system prompt, the
        indicator definition, and the indicator's own few-shot examples (R9.4).
        Reviewer corrections retrieved by the Active Learning Module are injected
        as an additional, clearly-labelled block ahead of the clause (R13.3),
        without altering the isolation prompt.

        When a :class:`ClauseContext` carries resolved cross-reference text, the
        clause text rendered into the prompt is augmented with that referenced-
        provision context (R4.5). The augmentation appends a clearly-labelled
        block *after* the clause text; the clause's own offsets are never
        touched, so verbatim locking against the original source is unaffected.
        """
        clause_text = clause.text
        if context is not None and context.reference_context:
            clause_text = f"{clause_text}\n\n{context.reference_context}"
        rendered = indicator.prompt.render(clause_text)
        correction_block = _format_correction_shots(few_shots)
        if not correction_block:
            return rendered
        return f"{rendered}\n\n{correction_block}"

    # -- finding construction ------------------------------------------------ #

    def _build_no_evidence(
        self,
        clause: Clause,
        indicator: CompiledIndicator,
        doc_ref: DocumentRef,
        verdict: LlmVerdict,
        cross_references: list[str] | None = None,
    ) -> CandidateFinding:
        """Build a ``NO_EVIDENCE`` candidate with confidence 0.0 (R3.8).

        No positive finding is emitted; the citation still points at the
        evaluated clause for traceability, and the verbatim text is empty because
        no supporting passage was found.
        """
        citation = self.citation_engine.build_citation(
            clause,
            doc_ref.stored,
            document_title=doc_ref.title,
            law_number=doc_ref.law_number,
            page=clause.page,
        )
        return CandidateFinding(
            jurisdiction=doc_ref.jurisdiction,
            indicator=indicator.indicator_id,
            finding=FindingType.NO_EVIDENCE,
            confidence=0.0,
            citation=citation,
            verbatim_text="",
            verbatim_text_translation=None,
            language=clause.language,
            reasoning=verdict.reasoning,
            cross_references=list(cross_references or []),
        )

    def _build_positive(
        self,
        clause: Clause,
        indicator: CompiledIndicator,
        doc_ref: DocumentRef,
        verdict: LlmVerdict,
        cross_references: list[str] | None = None,
    ) -> CandidateFinding:
        """Build a ``POSITIVE`` candidate with an exact verbatim slice (R3.3-R3.5).

        The model's quote is located in the clause and re-sliced from stored
        source (never regenerated); the original-language quote is preserved and,
        for non-English clauses, an English translation is attached (R14.3,
        R14.4). The citation's character offsets are the located quote's span, so
        a reader can re-derive the exact cited bytes (R15.1). Any cross-reference
        labels resolved for the clause are recorded on the finding (R4.3, R10.4).
        """
        start, end = _locate_quote(clause, verdict.quote)
        rel_start = start - clause.char_offset_start
        rel_end = end - clause.char_offset_start
        verbatim = clause.text[rel_start:rel_end]

        citation = self._citation_for_span(clause, doc_ref, start, end)
        translation = self._translate_if_needed(verbatim, clause.language)

        return CandidateFinding(
            jurisdiction=doc_ref.jurisdiction,
            indicator=indicator.indicator_id,
            finding=FindingType.POSITIVE,
            confidence=verdict.confidence,
            citation=citation,
            verbatim_text=verbatim,
            verbatim_text_translation=translation,
            language=clause.language,
            reasoning=verdict.reasoning,
            cross_references=list(cross_references or []),
        )

    def _citation_for_span(
        self,
        clause: Clause,
        doc_ref: DocumentRef,
        start: int,
        end: int,
    ) -> Citation:
        """Build the clause citation, then pin its offsets to the cited span."""
        base = self.citation_engine.build_citation(
            clause,
            doc_ref.stored,
            document_title=doc_ref.title,
            law_number=doc_ref.law_number,
            page=clause.page,
        )
        return base.model_copy(
            update={"char_offset_start": start, "char_offset_end": end}
        )

    def _translate_if_needed(self, verbatim: str, language: str) -> str | None:
        """Return an English translation for non-English verbatim text (R14.4)."""
        if not verbatim.strip() or normalize_lang(language) == "en":
            return None
        return self.translator.translate(verbatim, source_lang=language, target_lang="en")


# --------------------------------------------------------------------------- #
# Few-shot formatting (reviewer corrections, R13.3)
# --------------------------------------------------------------------------- #


def _format_correction_shots(few_shots: Sequence[CorrectionExample]) -> str:
    """Render reviewer corrections as a labelled few-shot block (R13.3).

    Returns an empty string when there are no corrections so the caller can
    unconditionally concatenate the result.
    """
    if not few_shots:
        return ""
    lines = ["Past reviewer-verified corrections (learn from these labels):"]
    for index, example in enumerate(few_shots, start=1):
        lines.append(
            f"[{index}] CLAUSE: {example.clause_text}\n"
            f"    ORIGINALLY: {example.original_label}\n"
            f"    CORRECTED TO: {example.corrected_label}"
        )
    return "\n".join(lines)


def index_and_classify(
    classifier: Pass2Classifier,
    clauses: Iterable[Clause],
    indicators: Sequence[CompiledIndicator],
    documents: Mapping[str, DocumentRef],
    *,
    few_shots: Sequence[CorrectionExample] = (),
    seed: int | None = None,
) -> list[CandidateFinding]:
    """Convenience wrapper: materialize ``clauses`` and run :meth:`classify`."""
    return classifier.classify(
        list(clauses), indicators, documents, few_shots=few_shots, seed=seed
    )
