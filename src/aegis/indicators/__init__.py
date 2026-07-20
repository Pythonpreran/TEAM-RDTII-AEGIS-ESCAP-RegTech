"""Framework-agnostic Indicator Engine.

Loads YAML indicator/framework definitions and compiles each into an embedding
query, keyword/regex matchers, and an LLM classification prompt with zero code
changes, validating required fields. (Requirement 9)

This module exposes the loader/validation layer (task 5.1) and the compiler
(task 5.4): YAML files are parsed losslessly into :class:`IndicatorDefinition`
models (any missing required field rejected with :class:`MissingFieldError`
naming the field — R9.1, R9.6), and each indicator is compiled into a
:class:`CompiledIndicator` carrying an embedding query, keyword/regex matchers,
and an LLM classification prompt (R9.2, R9.3, R9.4).
"""

from aegis.indicators.compiler import (
    CLAUSE_PLACEHOLDER,
    ISOLATION_SYSTEM_PROMPT,
    CompiledIndicator,
    IndicatorEngine,
    KeywordMatch,
    KeywordMatchers,
    PromptTemplate,
    compile_definition,
    compile_indicator,
)
from aegis.indicators.loader import (
    load_indicator_definition,
    parse_indicator_definition,
)
from aegis.indicators.models import (
    DeonticSignals,
    FewShotExample,
    Indicator,
    IndicatorDefinition,
    IndicatorSchemaError,
    MissingFieldError,
)

__all__ = [
    # models
    "IndicatorDefinition",
    "Indicator",
    "DeonticSignals",
    "FewShotExample",
    # errors
    "IndicatorSchemaError",
    "MissingFieldError",
    # loader
    "load_indicator_definition",
    "parse_indicator_definition",
    # compiler
    "IndicatorEngine",
    "CompiledIndicator",
    "KeywordMatch",
    "KeywordMatchers",
    "PromptTemplate",
    "ISOLATION_SYSTEM_PROMPT",
    "CLAUSE_PLACEHOLDER",
    "compile_indicator",
    "compile_definition",
]
