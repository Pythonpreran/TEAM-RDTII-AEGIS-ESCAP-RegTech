"""Property test for indicator compilation completeness.

Feature: rdtii-aegis, Property 32

Property 32: Indicator compilation is complete.
*For any* loaded indicator definition, the compiler produces a non-empty
embedding query derived from the definition, keyword/regex matchers that match
each defined keyword, and an LLM prompt containing the definition and every
few-shot example.

**Validates: Requirements 9.2, 9.3, 9.4**

Strategy: generate schema-complete indicator definitions as plain Python data,
load them through the real loader (``parse_indicator_definition``) and compile
them with the real :class:`~aegis.indicators.IndicatorEngine` (via
``compile_definition``). For every resulting :class:`CompiledIndicator` assert
the three compiled artifacts are *complete*:

* **R9.2 (embedding query):** non-empty and derived from the definition -- the
  whitespace-normalized definition text appears inside the query.
* **R9.3 (keyword/regex matchers):** every defined keyword has a matcher (in
  order) and each matcher matches its own keyword, including under
  case-folding and expanded whitespace (the matcher's documented tolerance).
* **R9.4 (LLM prompt):** the prompt template contains the indicator definition
  and every few-shot example (text, finding, and reasoning) verbatim.

The keyword generator deliberately includes regex metacharacters so the test
proves the compiler treats keywords literally (``re.escape``) rather than as
patterns, and the free-text generator includes YAML/whitespace-ambiguous text so
the "derived from the definition" and "contains every example" checks are
exercised across realistic, varied inputs.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.indicators import CompiledIndicator, compile_definition
from aegis.indicators.loader import parse_indicator_definition

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100


def _norm(text: str) -> str:
    """Mirror the compiler's whitespace normalization without importing internals.

    Identical to ``aegis.indicators.compiler._normalize_whitespace``: collapse
    every run of whitespace to a single space and trim the ends.
    """
    return " ".join(text.split())


# Printable, multi-script free text (no control chars/newlines, no surrogates),
# matching the convention used by the sibling indicator property tests.
def _free_text(min_size: int = 1, max_size: int = 48) -> st.SearchStrategy[str]:
    return st.text(
        alphabet=st.characters(
            min_codepoint=32,
            max_codepoint=0x2FFF,
            blacklist_categories=("Cs",),
        ),
        min_size=min_size,
        max_size=max_size,
    )


# Definitions must carry real (non-whitespace) content so "derived from the
# definition" is a meaningful check; the compiler skips blank parts.
def _content_text(min_size: int = 1, max_size: int = 80) -> st.SearchStrategy[str]:
    return _free_text(min_size=min_size, max_size=max_size).filter(
        lambda s: bool(_norm(s))
    )


# Keyword phrases use a constrained alphabet (ASCII letters/digits, spaces, and a
# spread of regex metacharacters) so the case-fold/whitespace transforms applied
# below behave deterministically while still exercising ``re.escape``.
_KEYWORD_TOKEN = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789()[].*+?-|^$",
    min_size=1,
    max_size=8,
)


@st.composite
def _keyword(draw: st.DrawFn) -> str:
    """A non-empty keyword phrase: 1-4 tokens joined by single spaces."""
    tokens = draw(st.lists(_KEYWORD_TOKEN, min_size=1, max_size=4))
    return " ".join(tokens)


@st.composite
def _few_shot_examples(draw: st.DrawFn) -> list[dict[str, str]]:
    return draw(
        st.lists(
            st.fixed_dictionaries(
                {
                    "text": _content_text(),
                    "finding": st.sampled_from(["YES", "NO", "UNCLEAR"]),
                    "reasoning": _content_text(),
                }
            ),
            min_size=1,
            max_size=3,
        )
    )


@st.composite
def _indicators(draw: st.DrawFn) -> dict[str, Any]:
    return {
        "id": draw(_content_text(min_size=1, max_size=12)),
        "name": draw(_content_text(min_size=1, max_size=40)),
        "definition": draw(_content_text(min_size=1, max_size=80)),
        "keywords": draw(st.lists(_keyword(), min_size=1, max_size=5)),
        "deontic_signals": {
            "mandatory": draw(st.lists(_keyword(), max_size=3)),
            "advisory": draw(st.lists(_keyword(), max_size=3)),
        },
        "few_shot_examples": draw(_few_shot_examples()),
    }


@st.composite
def _indicator_definitions(draw: st.DrawFn) -> dict[str, Any]:
    """A complete pillar definition: every required field present and valid."""
    return {
        "framework": draw(_content_text(min_size=1, max_size=40)),
        "pillar": draw(st.integers(min_value=0, max_value=1_000_000)),
        "name": draw(_content_text(min_size=1, max_size=40)),
        "indicators": draw(st.lists(_indicators(), min_size=1, max_size=3)),
    }


def _expand_whitespace(phrase: str) -> str:
    """Replace each single space with a varied whitespace run (tabs/spaces)."""
    return phrase.replace(" ", " \t  ")


def _assert_embedding_query_complete(compiled: CompiledIndicator) -> None:
    """R9.2: non-empty embedding query derived from the definition."""
    query = compiled.embedding_query
    assert query, "embedding query must be non-empty"
    assert query.strip() == query, "embedding query must be whitespace-normalized"
    # Derived from the human-authored definition: its normalized text is present.
    assert _norm(compiled.indicator.definition) in query
    # The indicator name also feeds the query (focuses retrieval).
    assert _norm(compiled.indicator.name) in query


def _assert_matchers_complete(compiled: CompiledIndicator) -> None:
    """R9.3: a keyword/regex matcher per keyword that matches that keyword."""
    keywords = compiled.indicator.keywords
    # Every defined keyword has a matcher, preserved in definition order.
    assert list(compiled.matchers.keywords) == keywords

    for match in compiled.matchers.keyword_matches:
        phrase = match.phrase
        # Each compiled matcher matches its own keyword text.
        assert match.found_in(phrase), f"keyword did not match itself: {phrase!r}"
        # ...and remains tolerant to case folding and expanded whitespace
        # (the documented behaviour of the generated regexes).
        assert match.found_in(phrase.upper())
        assert match.found_in(phrase.lower())
        assert match.found_in(_expand_whitespace(phrase))

    # The aggregate baseline reports every keyword as matched when each keyword
    # text is supplied, and never silently drops one.
    for kw in keywords:
        assert kw in compiled.matchers.matched_keywords(kw)
        assert compiled.matchers.matches(kw)


def _assert_prompt_complete(compiled: CompiledIndicator) -> None:
    """R9.4: prompt contains the definition and every few-shot example."""
    template = compiled.prompt.template
    assert template, "prompt template must be non-empty"
    # The definition is embedded verbatim.
    assert compiled.indicator.definition in template
    assert compiled.prompt.definition == compiled.indicator.definition
    # Every few-shot example contributes its text, finding, and reasoning.
    assert len(compiled.prompt.few_shots) == len(
        compiled.indicator.few_shot_examples
    )
    for example in compiled.indicator.few_shot_examples:
        assert example.text in template
        assert example.finding in template
        assert example.reasoning in template


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(source=_indicator_definitions())
def test_indicator_compilation_is_complete(source: dict[str, Any]) -> None:
    """Every compiled indicator carries all three required artifacts.

    Feature: rdtii-aegis, Property 32
    **Validates: Requirements 9.2, 9.3, 9.4**
    """
    definition = parse_indicator_definition(source)
    compiled = compile_definition(definition)

    # One CompiledIndicator per source indicator -- none dropped.
    assert len(compiled) == len(definition.indicators)
    assert [c.indicator_id for c in compiled] == [i.id for i in definition.indicators]

    for c in compiled:
        _assert_embedding_query_complete(c)  # R9.2
        _assert_matchers_complete(c)  # R9.3
        _assert_prompt_complete(c)  # R9.4
