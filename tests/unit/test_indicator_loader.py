"""Unit tests for the YAML indicator loader and validation (task 5.1).

Covers lossless parsing of a well-formed indicator file into an
:class:`IndicatorDefinition` (R9.1) and rejection-with-named-field on any missing
required field (R9.6), exercising both the file loader and the in-memory parser.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from aegis.indicators import (
    IndicatorDefinition,
    IndicatorSchemaError,
    MissingFieldError,
    load_indicator_definition,
    parse_indicator_definition,
)

# The shipped sample lives at the repo root: <root>/indicators/pillar_6.yaml.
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
                "definition": "Laws requiring local data storage.",
                "keywords": ["stored within", "data centre located in"],
                "deontic_signals": {
                    "mandatory": ["shall", "must"],
                    "advisory": ["should consider"],
                },
                "few_shot_examples": [
                    {
                        "text": "Data shall be stored within the territory.",
                        "finding": "YES",
                        "reasoning": "Mandatory localization.",
                    }
                ],
            }
        ],
    }


# --------------------------------------------------------------------------- #
# Lossless loading (R9.1)
# --------------------------------------------------------------------------- #


def test_loads_shipped_sample_pillar_6() -> None:
    definition = load_indicator_definition(_SAMPLE_YAML)
    assert isinstance(definition, IndicatorDefinition)
    assert definition.framework == "RDTII 2.1"
    assert definition.pillar == 6
    assert definition.name == "Cross-Border Data Policies"
    # RDTII 2.1 Pillar 6 has four indicators (P6-I1..P6-I4).
    assert [i.id for i in definition.indicators] == [
        "P6-I1",
        "P6-I2",
        "P6-I3",
        "P6-I4",
    ]
    # P6-I2 is the local-storage (data localization) indicator.
    local_storage = definition.indicators[1]
    assert local_storage.id == "P6-I2"
    assert local_storage.name == "Local storage requirements"
    assert "shall" in local_storage.deontic_signals.mandatory
    assert "encouraged" in local_storage.deontic_signals.advisory
    assert len(local_storage.few_shot_examples) == 2
    assert local_storage.few_shot_examples[0].finding == "YES"
    assert local_storage.few_shot_examples[1].finding == "NO"


def test_parse_preserves_all_fields_losslessly() -> None:
    data = _valid_data()
    definition = parse_indicator_definition(data)
    ind = definition.indicators[0]
    src = data["indicators"][0]
    assert ind.id == src["id"]
    assert ind.name == src["name"]
    assert ind.definition == src["definition"]
    assert ind.keywords == src["keywords"]
    assert ind.deontic_signals.mandatory == src["deontic_signals"]["mandatory"]
    assert ind.deontic_signals.advisory == src["deontic_signals"]["advisory"]
    assert ind.few_shot_examples[0].text == src["few_shot_examples"][0]["text"]


# --------------------------------------------------------------------------- #
# Missing-field rejection, named (R9.6)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("field", ["framework", "pillar", "name", "indicators"])
def test_missing_top_level_field_is_rejected_and_named(field: str) -> None:
    data = _valid_data()
    del data[field]
    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(data)
    assert excinfo.value.field_name == field


@pytest.mark.parametrize(
    "field",
    ["id", "name", "definition", "keywords", "deontic_signals", "few_shot_examples"],
)
def test_missing_indicator_field_is_rejected_and_named(field: str) -> None:
    data = _valid_data()
    del data["indicators"][0][field]
    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(data)
    assert excinfo.value.field_name == f"indicators[0].{field}"


def test_empty_indicators_list_is_rejected_as_missing() -> None:
    data = _valid_data()
    data["indicators"] = []
    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(data)
    assert excinfo.value.field_name == "indicators"


def test_empty_keywords_list_is_rejected_as_missing() -> None:
    data = _valid_data()
    data["indicators"][0]["keywords"] = []
    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(data)
    assert excinfo.value.field_name == "indicators[0].keywords"


def test_empty_few_shot_examples_is_rejected_as_missing() -> None:
    data = _valid_data()
    data["indicators"][0]["few_shot_examples"] = []
    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(data)
    assert excinfo.value.field_name == "indicators[0].few_shot_examples"


def test_missing_field_error_is_an_indicator_schema_error() -> None:
    assert issubclass(MissingFieldError, IndicatorSchemaError)


def test_empty_document_reports_first_required_field() -> None:
    with pytest.raises(MissingFieldError) as excinfo:
        parse_indicator_definition(None)
    assert excinfo.value.field_name == "framework"


def test_non_mapping_document_is_rejected() -> None:
    with pytest.raises(IndicatorSchemaError):
        parse_indicator_definition(["not", "a", "mapping"])


def test_load_missing_field_from_file(tmp_path: Path) -> None:
    data = _valid_data()
    del data["framework"]
    bad = tmp_path / "pillar_bad.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(MissingFieldError) as excinfo:
        load_indicator_definition(bad)
    assert excinfo.value.field_name == "framework"


def test_malformed_yaml_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "broken.yaml"
    bad.write_text("framework: 'unterminated\n  pillar: 6\n", encoding="utf-8")
    with pytest.raises(IndicatorSchemaError):
        load_indicator_definition(bad)


def test_roundtrip_through_yaml_dump(tmp_path: Path) -> None:
    """Dumping a valid definition and reloading yields an equivalent model."""
    data = _valid_data()
    path = tmp_path / "pillar_roundtrip.yaml"
    path.write_text(yaml.safe_dump(copy.deepcopy(data)), encoding="utf-8")
    definition = load_indicator_definition(path)
    assert definition.model_dump()["indicators"][0]["id"] == "6.2"
