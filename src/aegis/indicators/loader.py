"""YAML indicator loader and validation (R9.1, R9.6).

Loads a framework-agnostic indicator definition file and parses it losslessly
into an :class:`~aegis.indicators.models.IndicatorDefinition`. Any missing
required field — including a required list that is present but empty (e.g.
``indicators``, ``keywords``, ``few_shot_examples``) — causes the file to be
rejected with :class:`~aegis.indicators.models.MissingFieldError`, which names
the offending field (R9.6).

Parsing is split in two deliberate steps so that the *engine* never has to know
the framework: PyYAML turns the file into plain Python data, then the Pydantic
model validates it. Pydantic's structured validation errors are translated into
the analyst-facing :class:`MissingFieldError` / :class:`IndicatorSchemaError`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from aegis.indicators.models import (
    IndicatorDefinition,
    IndicatorSchemaError,
    MissingFieldError,
)

__all__ = ["load_indicator_definition", "parse_indicator_definition"]

# Pydantic error types that mean "a required field/value is absent". ``missing``
# is a wholly absent key; ``too_short`` is a required list present but empty
# (our non-empty ``min_length=1`` constraints) — both are "missing required
# field" from an analyst's point of view (R9.6).
_MISSING_ERROR_TYPES = frozenset({"missing", "too_short"})


def _format_field_path(loc: tuple[Any, ...]) -> str:
    """Render a Pydantic error location as a dotted/indexed field path.

    ``("indicators", 0, "keywords")`` becomes ``"indicators[0].keywords"`` so the
    reported field name is unambiguous even for nested list items.
    """
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            # Attach the index to the most recent field segment.
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    return ".".join(parts)


def parse_indicator_definition(data: Any) -> IndicatorDefinition:
    """Validate already-parsed YAML data into an :class:`IndicatorDefinition`.

    Raises :class:`MissingFieldError` naming the first missing required field, or
    :class:`IndicatorSchemaError` for any other schema violation (e.g. a wrong
    type). Kept separate from file I/O so it can be unit-tested directly and
    reused by the API upload path (``POST /api/v1/indicators``).
    """
    if data is None:
        # An empty document has every required field missing; report the first.
        raise MissingFieldError("framework")
    if not isinstance(data, dict):
        raise IndicatorSchemaError(
            "Indicator definition must be a YAML mapping, got "
            f"{type(data).__name__}"
        )

    try:
        return IndicatorDefinition.model_validate(data)
    except ValidationError as exc:
        # Prefer reporting a missing/empty required field (R9.6). Pydantic lists
        # errors in document order, so the first missing one is the most useful.
        for error in exc.errors():
            if error["type"] in _MISSING_ERROR_TYPES:
                raise MissingFieldError(
                    _format_field_path(error["loc"])
                ) from exc
        # No missing-field error: surface the first violation with its location.
        first = exc.errors()[0]
        field = _format_field_path(first["loc"]) or "<root>"
        raise IndicatorSchemaError(
            f"Invalid indicator field '{field}': {first['msg']}"
        ) from exc


def load_indicator_definition(yaml_path: str | Path) -> IndicatorDefinition:
    """Load and validate an indicator YAML file (R9.1, R9.6).

    The file is read as UTF-8 and parsed with a safe loader (no arbitrary Python
    object construction). On any missing required field the file is rejected with
    :class:`MissingFieldError` naming the field.
    """
    path = Path(yaml_path)
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise IndicatorSchemaError(
            f"Could not parse indicator YAML at {path}: {exc}"
        ) from exc
    return parse_indicator_definition(data)
