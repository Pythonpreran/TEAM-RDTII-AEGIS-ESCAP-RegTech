"""Indicator compiler — turns indicator definitions into runnable artifacts (R9.2-R9.4).

The Indicator Engine keeps frameworks as *data*: a YAML file is parsed losslessly
into an :class:`~aegis.indicators.models.IndicatorDefinition` (task 5.1, R9.1) and
then *compiled* — with zero code changes per framework — into the three concrete
artifacts the rest of the pipeline consumes:

1. an **embedding query** for Pass-1 semantic retrieval (BGE-M3) — R9.2;
2. **keyword/regex matchers** for the dual-path keyword baseline — R9.3;
3. an **LLM classification prompt** built from the definition and every few-shot
   example — R9.4.

Each :class:`Indicator` in a pillar file compiles to one :class:`CompiledIndicator`,
because Pass-1 retrieval, the keyword baseline, and the LLM prompt are all
per-indicator. :meth:`IndicatorEngine.load` therefore returns a *list* of
``CompiledIndicator`` (one per indicator in the file), matching the classifier's
``list[CompiledIndicator]`` input (design §"Two-Pass Classifier").

Design references: design §"Indicator Engine" (the ``IndicatorEngine`` protocol
and ``CompiledIndicator`` shape), Layer 1 context-isolation system prompt, and
Layer 3 dual-path baseline ("built by the Indicator Engine from the indicator's
keywords and deontic signals"). Property 32 (compilation completeness) is the
correctness target: a non-empty embedding query derived from the definition,
matchers that match each defined keyword, and a prompt containing the definition
and every few-shot example.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from aegis.indicators.loader import load_indicator_definition
from aegis.indicators.models import (
    FewShotExample,
    Indicator,
    IndicatorDefinition,
)

__all__ = [
    "CLAUSE_PLACEHOLDER",
    "ISOLATION_SYSTEM_PROMPT",
    "KeywordMatch",
    "KeywordMatchers",
    "PromptTemplate",
    "CompiledIndicator",
    "IndicatorEngine",
    "compile_indicator",
    "compile_definition",
]

#: Sentinel replaced with the clause text when a prompt is rendered. It is
#: deliberately not a ``str.format`` field so the literal JSON braces in the
#: template body never need escaping.
CLAUSE_PLACEHOLDER = "<<CLAUSE_TEXT>>"

#: Fixed, version-controlled context-isolation instruction (Layer 1, R8.1). The
#: compiled prompt embeds it so the classifier may only quote the supplied
#: passage and must emit NO_EVIDENCE when the passage carries no evidence.
ISOLATION_SYSTEM_PROMPT = (
    "You are a legal evidence extractor. You may ONLY identify and quote text "
    "that is present in the provided passage. You may NOT use prior knowledge. "
    "If the passage does not contain evidence for the indicator, output "
    '{"indicator": "<id>", "finding": "NO_EVIDENCE", "confidence": 0.0}.'
)


def _normalize_whitespace(text: str) -> str:
    """Collapse all runs of whitespace to single spaces and trim the ends."""
    return " ".join(text.split())


def _keyword_to_pattern(keyword: str) -> re.Pattern[str]:
    """Compile one defined keyword into a tolerant, multilingual regex (R9.3).

    The keyword is matched case-insensitively with flexible internal whitespace
    (so ``"data centre located in"`` still matches if the source collapses or
    expands spacing/newlines). Word boundaries (``\\b``) are intentionally *not*
    used: they are unreliable for non-Latin scripts (Thai/Hindi/Portuguese
    diacritics), and the system is multilingual (R14). ``re.escape`` neutralizes
    any regex metacharacters in the keyword so it is treated literally.
    """
    normalized = _normalize_whitespace(keyword)
    # re.escape leaves plain spaces intact; turn each into a flexible \s+ run.
    pattern_src = re.escape(normalized).replace("\\ ", r"\s+").replace(" ", r"\s+")
    return re.compile(pattern_src, re.IGNORECASE | re.UNICODE)


@dataclass(frozen=True)
class KeywordMatch:
    """A single phrase plus its compiled, whitespace-tolerant regex."""

    phrase: str
    pattern: re.Pattern[str]

    def found_in(self, text: str) -> bool:
        """True iff this phrase's pattern occurs anywhere in ``text``."""
        return self.pattern.search(text) is not None


@dataclass
class KeywordMatchers:
    """Keyword/regex baseline for one indicator (R9.3, anti-hallucination Layer 3).

    Carries the indicator's seed ``keywords`` and its deontic ``mandatory`` /
    ``advisory`` signal phrases, each compiled to a tolerant regex. The keyword
    matchers drive the independent baseline that runs alongside the LLM
    (dual-path verification); the deontic matchers let the baseline discriminate
    binding ("shall", "must") from advisory ("should consider") language so an
    advisory passage does not produce a false mandatory classification.

    Every defined keyword is guaranteed to match its own text, satisfying
    Property 32 ("matchers that match each defined keyword").
    """

    keyword_matches: tuple[KeywordMatch, ...]
    mandatory_matches: tuple[KeywordMatch, ...]
    advisory_matches: tuple[KeywordMatch, ...]

    @property
    def keywords(self) -> tuple[str, ...]:
        """The original keyword phrases, in definition order."""
        return tuple(m.phrase for m in self.keyword_matches)

    def matched_keywords(self, text: str) -> list[str]:
        """Return the defined keywords whose pattern occurs in ``text``."""
        return [m.phrase for m in self.keyword_matches if m.found_in(text)]

    def matches(self, text: str) -> bool:
        """True iff any defined keyword occurs in ``text`` (baseline 'found')."""
        return any(m.found_in(text) for m in self.keyword_matches)

    def matched_mandatory(self, text: str) -> list[str]:
        """Return the mandatory deontic signals present in ``text``."""
        return [m.phrase for m in self.mandatory_matches if m.found_in(text)]

    def matched_advisory(self, text: str) -> list[str]:
        """Return the advisory deontic signals present in ``text``."""
        return [m.phrase for m in self.advisory_matches if m.found_in(text)]


@dataclass(frozen=True)
class PromptTemplate:
    """The LLM classification prompt for one indicator (R9.4).

    ``template`` is the fully assembled prompt with a single
    :data:`CLAUSE_PLACEHOLDER` slot for the passage under evaluation; it embeds
    the fixed isolation system prompt, the indicator id/name/definition, and
    every few-shot example. :meth:`render` substitutes a clause to produce the
    final prompt sent to the model. ``template`` contains the definition and all
    examples verbatim, satisfying Property 32.
    """

    indicator_id: str
    system_prompt: str
    definition: str
    few_shots: tuple[FewShotExample, ...]
    template: str

    def render(self, clause_text: str) -> str:
        """Return the prompt for ``clause_text`` by filling the clause slot."""
        return self.template.replace(CLAUSE_PLACEHOLDER, clause_text)


@dataclass
class CompiledIndicator:
    """One indicator compiled into its runnable artifacts (R9.2-R9.4).

    Preserves the full source context — ``framework``, ``pillar``, and the
    original :class:`Indicator` (id, name, definition, keywords, deontic signals,
    few-shot examples) — alongside the three compiled artifacts, so a finding can
    always be traced back to the framework/pillar that produced it (Property 31).
    """

    framework: str
    pillar: int
    indicator: Indicator
    embedding_query: str
    matchers: KeywordMatchers
    prompt: PromptTemplate

    @property
    def indicator_id(self) -> str:
        """Convenience accessor for the compiled indicator's identifier."""
        return self.indicator.id


class IndicatorEngine:
    """Compiles indicator definitions into :class:`CompiledIndicator` artifacts.

    Stateless and framework-agnostic: the same code compiles RDTII Pillar 6, a
    bonus pillar, or any future framework loaded from YAML (R9). :meth:`load`
    reads a file (delegating parsing/validation to the loader, R9.1/R9.6) and
    returns one :class:`CompiledIndicator` per indicator in the file.
    """

    def load(self, yaml_path: str | Path) -> list[CompiledIndicator]:
        """Load and compile an indicator YAML file into per-indicator artifacts.

        Validation (including missing-required-field rejection, R9.6) happens in
        :func:`~aegis.indicators.loader.load_indicator_definition`; this method
        compiles the validated definition.
        """
        return self.compile_definition(load_indicator_definition(yaml_path))

    def compile_definition(
        self, definition: IndicatorDefinition
    ) -> list[CompiledIndicator]:
        """Compile every indicator in a pillar definition (R9.2-R9.4)."""
        return [
            self.compile_indicator(definition.framework, definition.pillar, indicator)
            for indicator in definition.indicators
        ]

    def compile_indicator(
        self, framework: str, pillar: int, indicator: Indicator
    ) -> CompiledIndicator:
        """Compile a single indicator into its three artifacts."""
        return CompiledIndicator(
            framework=framework,
            pillar=pillar,
            indicator=indicator,
            embedding_query=self._build_embedding_query(indicator),
            matchers=self._build_matchers(indicator),
            prompt=self._build_prompt(indicator),
        )

    # -- artifact builders --------------------------------------------------- #

    def _build_embedding_query(self, indicator: Indicator) -> str:
        """Build the Pass-1 semantic retrieval query from the definition (R9.2).

        The query is derived primarily from the human-authored definition and
        enriched with the indicator name and seed keywords, giving BGE-M3 a
        semantically rich, non-empty target to match clauses against. The result
        is whitespace-normalized for deterministic, reproducible embeddings
        (R15.3).
        """
        parts = [indicator.name, indicator.definition]
        if indicator.keywords:
            parts.append("Relevant terms: " + ", ".join(indicator.keywords))
        query = _normalize_whitespace(". ".join(p for p in parts if p and p.strip()))
        if not query:
            # Definition/name/keywords were all blank — fall back to the id so the
            # query is never empty (Property 32). Validation makes this unlikely.
            query = f"RDTII indicator {indicator.id}"
        return query

    def _build_matchers(self, indicator: Indicator) -> KeywordMatchers:
        """Compile keyword and deontic regex patterns from the definition (R9.3)."""
        return KeywordMatchers(
            keyword_matches=tuple(
                KeywordMatch(phrase=kw, pattern=_keyword_to_pattern(kw))
                for kw in indicator.keywords
            ),
            mandatory_matches=tuple(
                KeywordMatch(phrase=sig, pattern=_keyword_to_pattern(sig))
                for sig in indicator.deontic_signals.mandatory
            ),
            advisory_matches=tuple(
                KeywordMatch(phrase=sig, pattern=_keyword_to_pattern(sig))
                for sig in indicator.deontic_signals.advisory
            ),
        )

    def _build_prompt(self, indicator: Indicator) -> PromptTemplate:
        """Assemble the LLM classification prompt from definition + examples (R9.4)."""
        system_prompt = ISOLATION_SYSTEM_PROMPT.replace("<id>", indicator.id)
        few_shots = tuple(indicator.few_shot_examples)
        template = self._assemble_prompt_text(indicator, system_prompt, few_shots)
        return PromptTemplate(
            indicator_id=indicator.id,
            system_prompt=system_prompt,
            definition=indicator.definition,
            few_shots=few_shots,
            template=template,
        )

    @staticmethod
    def _assemble_prompt_text(
        indicator: Indicator,
        system_prompt: str,
        few_shots: tuple[FewShotExample, ...],
    ) -> str:
        """Render the static prompt body (everything but the clause slot)."""
        lines: list[str] = [
            system_prompt,
            "",
            f"RDTII Indicator {indicator.id}: {indicator.name}",
            f"Definition: {indicator.definition}",
            "",
            "Examples:",
        ]
        for n, example in enumerate(few_shots, start=1):
            lines.extend(
                [
                    f"[{n}] PASSAGE: {example.text}",
                    f"    FINDING: {example.finding}",
                    f"    REASONING: {example.reasoning}",
                ]
            )
        lines.extend(
            [
                "",
                f"Now classify the following passage against indicator "
                f"{indicator.id}.",
                "PASSAGE:",
                CLAUSE_PLACEHOLDER,
                "",
                "Respond with strict JSON containing the keys: indicator, "
                "finding, confidence, quote, reasoning.",
            ]
        )
        return "\n".join(lines)


#: A module-level engine reused by the convenience functions below.
_DEFAULT_ENGINE = IndicatorEngine()


def compile_definition(definition: IndicatorDefinition) -> list[CompiledIndicator]:
    """Compile every indicator in a pillar definition (convenience wrapper)."""
    return _DEFAULT_ENGINE.compile_definition(definition)


def compile_indicator(
    framework: str, pillar: int, indicator: Indicator
) -> CompiledIndicator:
    """Compile a single indicator into its artifacts (convenience wrapper)."""
    return _DEFAULT_ENGINE.compile_indicator(framework, pillar, indicator)


def compile_definitions(
    definitions: list[IndicatorDefinition],
) -> list[CompiledIndicator]:
    """Compile several pillar definitions into a flat list of compiled indicators."""
    compiled: list[CompiledIndicator] = []
    for definition in definitions:
        compiled.extend(_DEFAULT_ENGINE.compile_definition(definition))
    return compiled


# --------------------------------------------------------------------------- #
# Backwards-compatible aliases
# --------------------------------------------------------------------------- #
#: Singular spelling kept as an alias for :class:`KeywordMatch` so callers using
#: either name resolve to the same type.
KeywordMatcher = KeywordMatch

#: Alias for :data:`ISOLATION_SYSTEM_PROMPT` — the fixed classification system
#: prompt — under its descriptive name.
CLASSIFICATION_SYSTEM_PROMPT = ISOLATION_SYSTEM_PROMPT
