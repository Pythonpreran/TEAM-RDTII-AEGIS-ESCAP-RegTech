"""Pydantic models for framework-agnostic indicator definitions (R9.1, R9.6).

A YAML indicator file (see ``indicators/README.md``) describes one pillar of a
framework — e.g. RDTII Pillar 6 — and is parsed losslessly into an
:class:`IndicatorDefinition`. Every field documented as *required* in the schema
is enforced here. The loader (:mod:`aegis.indicators.loader`) translates a
missing required field into :class:`MissingFieldError`, which names the offending
field so a non-coding analyst can correct the file (R9.6).

These models intentionally carry data only: compilation into an embedding query,
keyword/regex matchers, and an LLM prompt happens later in the indicator
compiler (task 5.4), keeping the schema independent of any framework.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = [
    "IndicatorSchemaError",
    "MissingFieldError",
    "DeonticSignals",
    "FewShotExample",
    "Indicator",
    "IndicatorDefinition",
]


class IndicatorSchemaError(ValueError):
    """Base error for a malformed/rejected indicator definition file (R9.6)."""


class MissingFieldError(IndicatorSchemaError):
    """A required indicator field is absent (or carries no required content).

    The file is rejected and the missing field is named (R9.6). ``field_name``
    uses a dotted/indexed path so nested fields are unambiguous, e.g.
    ``"framework"`` or ``"indicators[0].keywords"``.
    """

    def __init__(self, field_name: str) -> None:
        self.field_name = field_name
        super().__init__(f"Missing required indicator field: {field_name}")


class DeonticSignals(BaseModel):
    """Mandatory vs. advisory signal phrases for the dual-path keyword baseline.

    The ``deontic_signals`` block is required on every indicator (R9.1); its
    presence is enforced on :class:`Indicator`. Each sub-list defaults to empty
    because an indicator may legitimately carry only mandatory or only advisory
    phrasing — what matters downstream is that advisory signals can override a
    mandatory classification when mandatory signals are absent (design §5,
    anti-hallucination Layer 3).
    """

    mandatory: list[str] = Field(default_factory=list)
    advisory: list[str] = Field(default_factory=list)


class FewShotExample(BaseModel):
    """A labeled example used to construct the LLM classification prompt (R9.4)."""

    text: str
    finding: str  # e.g. "YES" / "NO" per the indicator schema
    reasoning: str


class Indicator(BaseModel):
    """A single RDTII indicator definition (e.g. 6.2).

    All fields are required (R9.1). ``keywords`` and ``few_shot_examples`` must
    be non-empty: an indicator with no seed keywords cannot build a matcher and
    one with no examples cannot construct a prompt.
    """

    id: str
    name: str
    definition: str
    keywords: list[str] = Field(min_length=1)
    deontic_signals: DeonticSignals
    few_shot_examples: list[FewShotExample] = Field(min_length=1)


class IndicatorDefinition(BaseModel):
    """A pillar's worth of indicator definitions loaded from one YAML file (R9.1).

    ``indicators`` must be non-empty: a pillar file with no indicators describes
    nothing to classify against.
    """

    framework: str
    pillar: int
    name: str
    indicators: list[Indicator] = Field(min_length=1)
