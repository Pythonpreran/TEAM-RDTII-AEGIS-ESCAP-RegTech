"""Property test for lossless indicator YAML loading.

Feature: rdtii-aegis, Property 31

Property 31: Indicator YAML loads losslessly.
*For any* valid indicator YAML definition, loading preserves the framework,
pillar, indicator identifiers, definitions, keywords, deontic signals, and
few-shot examples -- no field is lost or altered.

**Validates: Requirements 9.1**

Strategy: generate a schema-complete indicator definition as plain Python data
(the canonical source of truth), serialize it to YAML, then load it back through
both public entry points -- the in-memory ``parse_indicator_definition`` and the
file-based ``load_indicator_definition`` -- and assert the resulting
:class:`IndicatorDefinition` reproduces every field exactly. The generators
deliberately include YAML-ambiguous tokens (``yes``/``no``/``true``/``null``/
numeric-looking strings) so that round-tripping is proven to preserve declared
string types, not just plain prose.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.indicators import (
    IndicatorDefinition,
    load_indicator_definition,
    parse_indicator_definition,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Tokens that are scalar-ambiguous under YAML 1.1 (booleans, null, numbers,
# structural punctuation). PyYAML's safe dumper must quote these so that a
# declared string field survives a dump/load round-trip as a string.
_TRICKY_TOKENS = [
    "yes", "no", "YES", "NO", "Yes", "No",
    "true", "false", "True", "False",
    "on", "off", "null", "Null", "NULL", "~",
    "0", "1", "123", "1.5", "-7", "0x1F", "1e3",
    "", " ", "  leading", "trailing  ", "with: colon", "- dash",
    "#hash", "@at", "*star", "&amp", "key: value", "multi\nline",
]


def _safe_text(min_size: int = 0, max_size: int = 32) -> st.SearchStrategy[str]:
    """Realistic-yet-varied text that PyYAML can round-trip losslessly.

    Combines arbitrary printable text (no surrogates/control chars) with the
    YAML-ambiguous token set so type preservation is exercised on every field.
    """
    free_text = st.text(
        alphabet=st.characters(
            min_codepoint=32,
            max_codepoint=0x2FFF,
            blacklist_categories=("Cs",),
        ),
        min_size=min_size,
        max_size=max_size,
    )
    if min_size == 0:
        return st.one_of(free_text, st.sampled_from(_TRICKY_TOKENS))
    # For non-empty fields, drop the empty-string token from the tricky set.
    return st.one_of(free_text, st.sampled_from([t for t in _TRICKY_TOKENS if t]))


@st.composite
def few_shot_examples(draw: st.DrawFn) -> dict[str, str]:
    """A single labeled few-shot example (all fields required strings)."""
    return {
        "text": draw(_safe_text()),
        "finding": draw(st.sampled_from(["YES", "NO", "yes", "no", "UNCLEAR"])),
        "reasoning": draw(_safe_text()),
    }


@st.composite
def indicators(draw: st.DrawFn) -> dict[str, Any]:
    """A single indicator with every required field populated.

    ``keywords`` and ``few_shot_examples`` are non-empty (schema ``min_length=1``);
    ``deontic_signals`` sub-lists may be empty (they default to empty lists).
    """
    return {
        "id": draw(_safe_text(min_size=1, max_size=12)),
        "name": draw(_safe_text(min_size=1)),
        "definition": draw(_safe_text(min_size=1, max_size=80)),
        "keywords": draw(st.lists(_safe_text(min_size=1), min_size=1, max_size=5)),
        "deontic_signals": {
            "mandatory": draw(st.lists(_safe_text(min_size=1), max_size=4)),
            "advisory": draw(st.lists(_safe_text(min_size=1), max_size=4)),
        },
        "few_shot_examples": draw(
            st.lists(few_shot_examples(), min_size=1, max_size=3)
        ),
    }


@st.composite
def indicator_definitions(draw: st.DrawFn) -> dict[str, Any]:
    """A complete pillar definition: every required field present and valid."""
    return {
        "framework": draw(_safe_text(min_size=1)),
        "pillar": draw(st.integers(min_value=0, max_value=1_000_000)),
        "name": draw(_safe_text(min_size=1)),
        "indicators": draw(st.lists(indicators(), min_size=1, max_size=3)),
    }


def _assert_lossless(source: dict[str, Any], loaded: IndicatorDefinition) -> None:
    """Every field in the source survives loading unchanged (R9.1)."""
    # Whole-structure equality is the strongest "no field lost" check: the
    # round-tripped model serialized back to data must equal the source exactly.
    assert loaded.model_dump() == source

    # Targeted assertions spell out the fields Property 31 enumerates by name.
    assert loaded.framework == source["framework"]
    assert loaded.pillar == source["pillar"]
    assert loaded.name == source["name"]
    assert len(loaded.indicators) == len(source["indicators"])
    for got, want in zip(loaded.indicators, source["indicators"], strict=True):
        assert got.id == want["id"]
        assert got.name == want["name"]
        assert got.definition == want["definition"]
        assert got.keywords == want["keywords"]
        assert got.deontic_signals.mandatory == want["deontic_signals"]["mandatory"]
        assert got.deontic_signals.advisory == want["deontic_signals"]["advisory"]
        assert len(got.few_shot_examples) == len(want["few_shot_examples"])
        for ex_got, ex_want in zip(
            got.few_shot_examples, want["few_shot_examples"], strict=True
        ):
            assert ex_got.text == ex_want["text"]
            assert ex_got.finding == ex_want["finding"]
            assert ex_got.reasoning == ex_want["reasoning"]


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(source=indicator_definitions())
def test_indicator_yaml_loads_losslessly(source: dict[str, Any]) -> None:
    """Serializing a valid definition to YAML and loading it loses no field.

    Feature: rdtii-aegis, Property 31
    **Validates: Requirements 9.1**
    """
    yaml_text = yaml.safe_dump(source, allow_unicode=False, sort_keys=False)

    # (a) In-memory parse path (also used by the API upload endpoint).
    parsed = parse_indicator_definition(yaml.safe_load(yaml_text))
    _assert_lossless(source, parsed)

    # (b) File loader path: write the YAML to disk and read it back end to end.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pillar.yaml"
        path.write_text(yaml_text, encoding="utf-8")
        loaded = load_indicator_definition(path)
    _assert_lossless(source, loaded)
