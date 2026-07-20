"""Property test for missing-field rejection in the indicator loader.

Feature: rdtii-aegis, Property 33

Property 33: Missing required fields are rejected and named.
*For any* indicator YAML missing a required field, the loader rejects the file
and reports the name of the missing field.

**Validates: Requirements 9.6**

The test generates schema-complete indicator definitions, drops exactly one
required field at random (either a top-level field or a field on a randomly
chosen indicator), and asserts the loader's validation core
(:func:`aegis.indicators.loader.parse_indicator_definition`) raises
:class:`MissingFieldError` whose ``field_name`` is precisely the dropped field.
Because the base definition is otherwise valid, removing a single required key
leaves exactly one missing field, so the named field must match the one dropped.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.indicators.loader import parse_indicator_definition
from aegis.indicators.models import MissingFieldError

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Required fields whose absence must be rejected and named (R9.6). Optional
# fields (``deontic_signals.mandatory`` / ``.advisory`` default to empty) are
# intentionally excluded -- dropping them is not a missing-required-field event.
_REQUIRED_TOP_LEVEL = ("framework", "pillar", "name", "indicators")
_REQUIRED_INDICATOR = (
    "id",
    "name",
    "definition",
    "keywords",
    "deontic_signals",
    "few_shot_examples",
)

# Non-empty text keeps generated values realistic; required string fields carry
# content and required lists satisfy their ``min_length=1`` constraint.
_text = st.text(min_size=1, max_size=30)


@st.composite
def _few_shot_examples(draw: st.DrawFn) -> list[dict]:
    return draw(
        st.lists(
            st.fixed_dictionaries(
                {"text": _text, "finding": _text, "reasoning": _text}
            ),
            min_size=1,
            max_size=3,
        )
    )


@st.composite
def _indicators(draw: st.DrawFn) -> dict:
    return {
        "id": draw(_text),
        "name": draw(_text),
        "definition": draw(_text),
        "keywords": draw(st.lists(_text, min_size=1, max_size=4)),
        "deontic_signals": {
            "mandatory": draw(st.lists(_text, max_size=3)),
            "advisory": draw(st.lists(_text, max_size=3)),
        },
        "few_shot_examples": draw(_few_shot_examples()),
    }


@st.composite
def _valid_definitions(draw: st.DrawFn) -> dict:
    """Generate a schema-complete indicator definition as plain Python data."""
    return {
        "framework": draw(_text),
        "pillar": draw(st.integers(min_value=0, max_value=20)),
        "name": draw(_text),
        "indicators": draw(st.lists(_indicators(), min_size=1, max_size=3)),
    }


@st.composite
def _definition_missing_one_required_field(draw: st.DrawFn) -> tuple[dict, str]:
    """A valid definition with one required field removed, plus its field path.

    Returns ``(data, expected_field_name)`` where ``expected_field_name`` is the
    dotted/indexed path the loader is expected to report for the dropped field,
    e.g. ``"framework"`` or ``"indicators[1].keywords"``.
    """
    data = draw(_valid_definitions())
    n = len(data["indicators"])

    # Enumerate every droppable required field with the path the loader names.
    targets: list[tuple[str, object, str]] = [
        ("top", field, field) for field in _REQUIRED_TOP_LEVEL
    ]
    for i in range(n):
        for field in _REQUIRED_INDICATOR:
            targets.append(("ind", (i, field), f"indicators[{i}].{field}"))

    kind, key, expected = draw(st.sampled_from(targets))
    if kind == "top":
        del data[key]  # type: ignore[arg-type]
    else:
        i, field = key  # type: ignore[misc]
        del data["indicators"][i][field]
    return data, expected


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(_definition_missing_one_required_field())
def test_missing_required_field_is_rejected_and_named(
    case: tuple[dict, str],
) -> None:
    """Dropping any single required field is rejected, naming that field.

    Feature: rdtii-aegis, Property 33
    **Validates: Requirements 9.6**
    """
    data, expected_field = case

    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(data)

    assert excinfo.value.field_name == expected_field
