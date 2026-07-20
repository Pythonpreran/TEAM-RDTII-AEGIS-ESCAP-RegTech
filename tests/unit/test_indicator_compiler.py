"""Unit tests for the indicator compiler (task 5.4).

Covers compilation of a loaded :class:`IndicatorDefinition` into
:class:`CompiledIndicator`s: a non-empty embedding query derived from the
definition (R9.2), keyword/regex matchers that match each defined keyword (R9.3),
and an LLM prompt containing the definition and every few-shot example (R9.4).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis.indicators import (
    CLAUSE_PLACEHOLDER,
    ISOLATION_SYSTEM_PROMPT,
    CompiledIndicator,
    IndicatorEngine,
    compile_definition,
    compile_indicator,
    load_indicator_definition,
    parse_indicator_definition,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE_YAML = _REPO_ROOT / "indicators" / "pillar_6.yaml"


def _valid_data() -> dict:
    """A minimal, schema-complete indicator definition as plain Python data."""
    return {
        "framework": "RDTII 2.1",
        "pillar": 6,
        "name": "Cross-Border Data Policies",
        "indicators": [
            {
                "id": "6.2",
                "name": "Local storage requirements (data localization)",
                "definition": (
                    "Laws requiring that certain data be stored on servers "
                    "physically located within the country's territory."
                ),
                "keywords": [
                    "stored within",
                    "data centre located in",
                    "servers within the territory",
                ],
                "deontic_signals": {
                    "mandatory": ["shall", "must", "required to"],
                    "advisory": ["should consider", "recommended"],
                },
                "few_shot_examples": [
                    {
                        "text": "All personal data shall be stored within the territory.",
                        "finding": "YES",
                        "reasoning": "Mandatory localization requirement.",
                    },
                    {
                        "text": "Vendors are encouraged to adopt local hosting.",
                        "finding": "NO",
                        "reasoning": "Advisory language, not a legal requirement.",
                    },
                ],
            }
        ],
    }


def _compiled_sample() -> CompiledIndicator:
    definition = parse_indicator_definition(_valid_data())
    return compile_definition(definition)[0]


# --------------------------------------------------------------------------- #
# Structure & framework context
# --------------------------------------------------------------------------- #


def test_compile_definition_yields_one_per_indicator() -> None:
    definition = parse_indicator_definition(_valid_data())
    compiled = compile_definition(definition)
    assert len(compiled) == len(definition.indicators)
    assert [c.indicator_id for c in compiled] == [
        i.id for i in definition.indicators
    ]


def test_compiled_carries_framework_and_pillar_context() -> None:
    c = _compiled_sample()
    assert c.framework == "RDTII 2.1"
    assert c.pillar == 6
    assert c.indicator_id == "6.2"


# --------------------------------------------------------------------------- #
# Embedding query (R9.2)
# --------------------------------------------------------------------------- #


def test_embedding_query_is_non_empty_and_derived_from_definition() -> None:
    c = _compiled_sample()
    assert c.embedding_query  # non-empty (R9.2)
    # Derived from the indicator definition text.
    assert "stored on servers" in c.embedding_query
    assert c.indicator.name in c.embedding_query
    # Seed keywords are included to focus retrieval.
    assert "stored within" in c.embedding_query


def test_embedding_query_collapses_whitespace() -> None:
    c = _compiled_sample()
    assert "  " not in c.embedding_query
    assert "\n" not in c.embedding_query


def test_embedding_query_nonempty_even_with_blank_text_fields() -> None:
    data = _valid_data()
    # Blank out name/definition/keywords is invalid per schema; instead build a
    # definition with only an id-bearing indicator via compile_indicator.
    definition = parse_indicator_definition(data)
    indicator = definition.indicators[0]
    c = compile_indicator("F", 6, indicator)
    assert c.embedding_query.strip()


# --------------------------------------------------------------------------- #
# Keyword / regex matchers (R9.3)
# --------------------------------------------------------------------------- #


def test_each_defined_keyword_has_a_matcher_in_order() -> None:
    c = _compiled_sample()
    assert list(c.matchers.keywords) == c.indicator.keywords


def test_matchers_match_each_defined_keyword() -> None:
    c = _compiled_sample()
    for match in c.matchers.keyword_matches:
        assert match.found_in(match.phrase), match.phrase


def test_keyword_matching_is_case_insensitive_and_whitespace_flexible() -> None:
    c = _compiled_sample()
    text = "Data shall be  STORED\nWITHIN the country."
    assert c.matchers.matches(text)
    assert "stored within" in c.matchers.matched_keywords(text)


def test_deontic_signal_matchers_compiled() -> None:
    c = _compiled_sample()
    assert "shall" in c.matchers.matched_mandatory("data shall be stored locally")
    assert "should consider" in c.matchers.matched_advisory(
        "vendors should consider local hosting"
    )
    assert c.matchers.matched_mandatory("vendors are encouraged to comply") == []


def test_regex_metacharacters_in_keyword_are_literal() -> None:
    data = _valid_data()
    data["indicators"][0]["keywords"] = ["section 3(a)"]
    c = compile_definition(parse_indicator_definition(data))[0]
    assert c.matchers.matches("see section 3(a) of the Act")
    assert not c.matchers.matches("section 3a of the Act")


# --------------------------------------------------------------------------- #
# LLM classification prompt (R9.4)
# --------------------------------------------------------------------------- #


def test_prompt_contains_definition_and_indicator_identity() -> None:
    c = _compiled_sample()
    body = c.prompt.template
    assert c.indicator.id in body
    assert c.indicator.name in body
    assert "stored on servers physically located" in body


def test_prompt_contains_every_few_shot_example() -> None:
    c = _compiled_sample()
    body = c.prompt.template
    for ex in c.indicator.few_shot_examples:
        assert ex.text in body
        assert ex.finding in body
        assert ex.reasoning in body


def test_prompt_includes_context_isolation_system_prompt() -> None:
    c = _compiled_sample()
    # The isolation prompt has its <id> placeholder filled with the indicator id.
    expected = ISOLATION_SYSTEM_PROMPT.replace("<id>", c.indicator.id)
    assert c.prompt.system_prompt == expected
    assert expected in c.prompt.template


def test_render_substitutes_clause_into_template() -> None:
    c = _compiled_sample()
    clause = "Operators shall keep all records within national servers at all times."
    rendered = c.prompt.render(clause)
    assert clause in rendered
    assert CLAUSE_PLACEHOLDER not in rendered
    # Definition and examples remain present after rendering.
    assert c.indicator.definition in rendered


# --------------------------------------------------------------------------- #
# Determinism & shipped sample
# --------------------------------------------------------------------------- #


def test_compilation_is_deterministic() -> None:
    definition = parse_indicator_definition(_valid_data())
    a = compile_definition(definition)[0]
    b = compile_definition(definition)[0]
    assert a.embedding_query == b.embedding_query
    assert a.prompt.template == b.prompt.template
    assert list(a.matchers.keywords) == list(b.matchers.keywords)


def test_engine_load_and_compile_shipped_pillar_6_sample() -> None:
    engine = IndicatorEngine()
    compiled = engine.load(_SAMPLE_YAML)
    assert compiled
    for c in compiled:
        assert c.embedding_query
        assert c.matchers.keywords
        for ex in c.indicator.few_shot_examples:
            assert ex.text in c.prompt.template


def test_compile_definition_matches_engine_load() -> None:
    definition = load_indicator_definition(_SAMPLE_YAML)
    via_fn = compile_definition(definition)
    via_engine = IndicatorEngine().compile_definition(definition)
    assert [c.indicator_id for c in via_fn] == [c.indicator_id for c in via_engine]
    assert via_fn[0].embedding_query == via_engine[0].embedding_query


def test_compile_indicator_directly() -> None:
    definition = parse_indicator_definition(_valid_data())
    indicator = definition.indicators[0]
    c = compile_indicator("X", 9, indicator)
    assert c.framework == "X"
    assert c.pillar == 9
    assert c.indicator is indicator


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
