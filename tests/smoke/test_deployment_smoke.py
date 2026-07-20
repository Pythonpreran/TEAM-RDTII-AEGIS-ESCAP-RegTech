"""Deployment and configuration smoke tests (task 19.3).

These are *static-artifact* smoke checks: each test asserts on a configuration
file, a shipped artifact, or a pure config object — no live Ollama / Neo4j /
Qdrant / PostgreSQL backend is required. They guard the self-hosted-deployment
guarantees end to end:

- Portal-registry coverage of the Round-1 jurisdictions (R1.2).
- Mandatory Pillar 6.x / 7.x indicator YAMLs load + compile (R3.6, R3.7).
- Ollama serves the configured open-weight models (R12.1).
- One-command docker-compose bring-up of the full topology (R12.2, R12.7).
- No outbound proprietary/paid inference API reachable at classification
  time — the config refuses non-local endpoints (R12.3, R12.4).
- An Apache-2.0 LICENSE is shipped (R12.6).
- The 8B classifier model fits a single 8 GB GPU (one resident model) (R12.7).
- No model fine-tuning / weight-retraining step exists anywhere — active
  learning is prompt-only (R13.5).

Run on Windows/PowerShell with::

    python -m pytest tests/smoke/test_deployment_smoke.py -q
"""

from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

import pytest
import yaml

from aegis.config import (
    AegisSettings,
    ProprietaryEndpointError,
    is_local_endpoint,
)
from aegis.discovery.registry import DEFAULT_PORTALS, default_portal_registry
from aegis.indicators import CompiledIndicator, IndicatorEngine
from aegis.llm import LLMBackbone, ModelRole

pytestmark = pytest.mark.smoke

# Repo root: tests/smoke/<this file> -> parents[2].
_REPO_ROOT = Path(__file__).resolve().parents[2]
_INDICATORS_DIR = _REPO_ROOT / "indicators"
_COMPOSE_FILE = _REPO_ROOT / "docker-compose.yml"
_LICENSE_FILE = _REPO_ROOT / "LICENSE"
_SRC_DIR = _REPO_ROOT / "src" / "aegis"

# Round-1 (primary) jurisdictions per the Discovery registry docstring (R1.2).
_ROUND_1_JURISDICTIONS = ("Singapore", "Australia", "Malaysia")

# Open-weight models that must be served via Ollama (R12.1, design.md).
_EXPECTED_MODELS = {
    ModelRole.CLASSIFIER: "llama3.1:8b",
    ModelRole.REASONER: "qwen2.5:14b",
    ModelRole.EMBEDDING: "bge-m3",
}


def _isolated_settings(**overrides) -> AegisSettings:
    """Settings built without reading any local .env file (deterministic)."""
    return AegisSettings(_env_file=None, **overrides)


@pytest.fixture(scope="module")
def compose_config() -> dict:
    """Parse docker-compose.yml once for the bring-up smoke checks."""
    assert _COMPOSE_FILE.is_file(), f"missing docker-compose.yml at {_COMPOSE_FILE}"
    return yaml.safe_load(_COMPOSE_FILE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 1. Portal-registry coverage (R1.2)
# --------------------------------------------------------------------------- #


def test_portal_registry_covers_round_1_jurisdictions() -> None:
    """The default registry resolves every Round-1 jurisdiction to a portal."""
    registry = default_portal_registry()
    for jurisdiction in _ROUND_1_JURISDICTIONS:
        portals = registry.portals_for(jurisdiction)
        assert portals, f"no registered portal for Round-1 jurisdiction {jurisdiction!r}"
        for portal in portals:
            assert portal.base_url.startswith("http"), (
                f"portal {portal.portal_id} has a non-URL base_url {portal.base_url!r}"
            )
            assert portal.jurisdiction.casefold() == jurisdiction.casefold()

    # Lookup is case-insensitive (an analyst typing "singapore" still resolves).
    assert registry.portals_for("singapore") == registry.portals_for("Singapore")


def test_default_portals_are_well_formed() -> None:
    """Every seeded portal carries a stable id, name, jurisdiction, and base URL."""
    assert DEFAULT_PORTALS, "the default portal registry is empty"
    seen_ids: set[str] = set()
    for portal in DEFAULT_PORTALS:
        assert portal.portal_id and portal.portal_id not in seen_ids, (
            f"duplicate or empty portal_id: {portal.portal_id!r}"
        )
        seen_ids.add(portal.portal_id)
        assert portal.name.strip()
        assert portal.jurisdiction.strip()
        assert portal.base_url.startswith("http")


# --------------------------------------------------------------------------- #
# 2. Mandatory Pillar 6.x / 7.x indicators load + compile (R3.6, R3.7)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("yaml_name", "expected_pillar"),
    [("pillar_6.yaml", 6), ("pillar_7.yaml", 7)],
)
def test_mandatory_pillar_indicators_load_and_compile(
    yaml_name: str, expected_pillar: int
) -> None:
    """Each mandatory pillar YAML loads via the engine and compiles fully."""
    path = _INDICATORS_DIR / yaml_name
    assert path.is_file(), f"missing mandatory indicator file {path}"

    compiled = IndicatorEngine().load(path)
    assert compiled, f"{yaml_name} compiled to zero indicators"

    for ci in compiled:
        assert isinstance(ci, CompiledIndicator)
        assert ci.pillar == expected_pillar
        assert ci.indicator.id, "compiled indicator is missing an id"
        # Each indicator yields its three artifacts (R9.2-R9.4) — proving the
        # mandatory pillar is fully loadable, not just parseable.
        assert ci.embedding_query.strip(), f"{ci.indicator.id} has an empty query"
        assert ci.matchers.keyword_matches, f"{ci.indicator.id} has no keyword matchers"
        assert ci.prompt.template.strip(), f"{ci.indicator.id} has an empty prompt"


def test_pillar_6_and_7_indicator_ids_are_present() -> None:
    """The 6.x and 7.x indicator series are both represented (R3.6, R3.7)."""
    engine = IndicatorEngine()
    p6_ids = {ci.indicator.id for ci in engine.load(_INDICATORS_DIR / "pillar_6.yaml")}
    p7_ids = {ci.indicator.id for ci in engine.load(_INDICATORS_DIR / "pillar_7.yaml")}

    # The shipped RDTII 2.1 pillars use the P<pillar>-I<n> id convention.
    assert any(i.startswith("P6-I") for i in p6_ids), f"no 6.x indicators: {p6_ids}"
    assert any(i.startswith("P7-I") for i in p7_ids), f"no 7.x indicators: {p7_ids}"
    assert len(p6_ids) >= 4, f"expected the 6.x series, got {sorted(p6_ids)}"
    assert len(p7_ids) >= 4, f"expected the 7.x series, got {sorted(p7_ids)}"


# --------------------------------------------------------------------------- #
# 3. Ollama serves the configured open-weight models (R12.1)
# --------------------------------------------------------------------------- #


def test_configured_models_are_open_weight_and_ollama_served() -> None:
    """Default model identifiers are the open-weight set resolved via the backbone."""
    backbone = LLMBackbone(
        _isolated_settings(), client_factory=lambda host: _UnusedClient()
    )
    assert backbone.models == _EXPECTED_MODELS


def test_compose_runs_ollama_for_model_serving(compose_config: dict) -> None:
    """The deployment serves models through an Ollama service (R12.1)."""
    ollama = compose_config["services"]["ollama"]
    assert str(ollama["image"]).startswith("ollama/ollama"), ollama.get("image")
    # The init container pulls the configured models from the local Ollama host.
    init_script = (_REPO_ROOT / "deploy" / "init" / "entrypoint.sh").read_text(
        encoding="utf-8"
    )
    assert "/api/pull" in init_script and "OLLAMA_HOST" in init_script


# --------------------------------------------------------------------------- #
# 4. One-command docker-compose bring-up of the full topology (R12.2, R12.7)
# --------------------------------------------------------------------------- #


def test_compose_defines_full_topology_and_volumes(compose_config: dict) -> None:
    """docker-compose declares every service and the persistent volumes (R12.2)."""
    services = compose_config["services"]
    expected_services = {
        "ollama",
        "neo4j",
        "qdrant",
        "postgres",
        "aegis-init",
        "aegis-app",
        "aegis-frontend",
    }
    assert expected_services <= set(services), (
        f"missing services: {expected_services - set(services)}"
    )

    expected_volumes = {"ollama-models", "neo4j-data", "qdrant-data", "postgres-data"}
    assert expected_volumes <= set(compose_config.get("volumes") or {}), (
        "named volumes for one-command persistence are incomplete"
    )

    # The one-shot init container bootstraps the topology before the app starts.
    assert services["aegis-app"]["depends_on"]["aegis-init"]["condition"] == (
        "service_completed_successfully"
    )


# --------------------------------------------------------------------------- #
# 5. No proprietary/paid inference API reachable at classification time
#    (R12.3, R12.4)
# --------------------------------------------------------------------------- #


def test_default_inference_endpoint_is_local() -> None:
    """Out of the box, inference targets a local Ollama host (R12.3, R12.4)."""
    settings = _isolated_settings()
    assert settings.is_local_inference is True
    settings.assert_local_inference()  # must not raise


@pytest.mark.parametrize(
    "proprietary_host",
    [
        "https://api.openai.com",
        "https://api.anthropic.com",
        "https://generativelanguage.googleapis.com",
        "https://api.mistral.ai",
    ],
)
def test_config_refuses_proprietary_inference_endpoints(proprietary_host: str) -> None:
    """A proprietary endpoint is refused before any client/network call."""
    assert is_local_endpoint(proprietary_host) is False

    settings = _isolated_settings(ollama_host=proprietary_host)
    assert settings.is_local_inference is False
    with pytest.raises(ProprietaryEndpointError):
        settings.assert_local_inference()

    # The backbone enforces the same gate and never constructs a client.
    created: list[str] = []

    def factory(host: str) -> "_UnusedClient":
        created.append(host)
        return _UnusedClient()

    backbone = LLMBackbone(settings, client_factory=factory)
    with pytest.raises(ProprietaryEndpointError):
        _ = backbone.client
    assert created == [], "a client was built for a proprietary endpoint"


# --------------------------------------------------------------------------- #
# 6. Apache-2.0 LICENSE is shipped (R12.6)
# --------------------------------------------------------------------------- #


def test_apache_2_license_present() -> None:
    """An Apache-2.0 LICENSE is present at the repo root (R12.6)."""
    assert _LICENSE_FILE.is_file(), f"missing LICENSE at {_LICENSE_FILE}"
    text = _LICENSE_FILE.read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0" in text

    # The package metadata declares the same license.
    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Apache-2.0" in pyproject


# --------------------------------------------------------------------------- #
# 7. 8B classifier model fits a single 8 GB GPU (R12.7)
# --------------------------------------------------------------------------- #


def test_classifier_model_is_8b_and_single_resident_model() -> None:
    """The classifier is an 8B open-weight model with one model resident (R12.7)."""
    settings = _isolated_settings()
    assert "8b" in settings.classifier_model.lower(), settings.classifier_model
    # 8 GB VRAM => keep exactly one model on the GPU at a time.
    assert settings.ollama_max_loaded_models == 1


def test_compose_caps_loaded_models_for_8gb_gpu(compose_config: dict) -> None:
    """docker-compose pins OLLAMA_MAX_LOADED_MODELS=1 for the 8 GB GPU (R12.7)."""
    ollama_env = compose_config["services"]["ollama"]["environment"]
    assert str(ollama_env["OLLAMA_MAX_LOADED_MODELS"]) == "1"


# --------------------------------------------------------------------------- #
# 8. No fine-tuning / weight-retraining step anywhere (R13.5)
# --------------------------------------------------------------------------- #

# Markers of a model-training / fine-tuning step. Active learning improves
# classification purely through prompt construction (R13.5), so none of these
# should appear in the production source tree.
_FINE_TUNING_PATTERNS = (
    r"\bfine[-_ ]?tun",
    r"\.train\(",
    r"\bretrain",
    r"\bTrainer\b",
    r"\bTrainingArguments\b",
    r"\.backward\(",
    r"\boptimizer\b",
    r"\bLoraConfig\b",
    r"\bget_peft_model\b",
    r"\.fit\(",
)


def _strip_comments_and_strings(source: str) -> str:
    """Return ``source`` with comments and string literals blanked out.

    Uses Python's tokenizer so prose inside docstrings/comments (e.g. "no model
    weight retraining") cannot trip the fine-tuning scan — only real executable
    tokens survive. Line numbers are preserved for useful failure messages.
    Falls back to the raw source if tokenization fails (e.g. Python 2-only code,
    which the tree does not contain).
    """
    lines = source.splitlines()
    out = [list(line) for line in lines]

    def _blank(start: tuple[int, int], end: tuple[int, int]) -> None:
        (s_row, s_col), (e_row, e_col) = start, end
        for row in range(s_row, e_row + 1):
            idx = row - 1
            if idx < 0 or idx >= len(out):
                continue
            begin = s_col if row == s_row else 0
            finish = e_col if row == e_row else len(out[idx])
            for col in range(begin, min(finish, len(out[idx]))):
                out[idx][col] = " "

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                _blank(tok.start, tok.end)
    except (tokenize.TokenError, IndentationError):  # pragma: no cover - defensive
        return source

    return "\n".join("".join(row) for row in out)


def test_no_fine_tuning_step_in_source() -> None:
    """The source tree contains no model fine-tuning / retraining code (R13.5).

    Comments and string/docstring literals are stripped before matching, so
    prose like "no model weight retraining" never trips the check — only
    executable code that performs training would.
    """
    compiled = [re.compile(p) for p in _FINE_TUNING_PATTERNS]
    offenders: list[str] = []

    for py_file in _SRC_DIR.rglob("*.py"):
        code_only = _strip_comments_and_strings(
            py_file.read_text(encoding="utf-8")
        )
        for line_no, line in enumerate(code_only.splitlines(), start=1):
            for pattern in compiled:
                if pattern.search(line):
                    rel = py_file.relative_to(_REPO_ROOT)
                    offenders.append(f"{rel}:{line_no}: {line.strip()}")

    assert not offenders, "found possible fine-tuning/training code:\n" + "\n".join(
        offenders
    )


def test_active_learning_module_has_no_retraining_api() -> None:
    """The Active Learning Module exposes no weight-update / training entry point."""
    from aegis.learning import ActiveLearningModule

    public = {name for name in dir(ActiveLearningModule) if not name.startswith("_")}
    forbidden = {"train", "fit", "retrain", "fine_tune", "finetune", "update_weights"}
    assert not (public & forbidden), public & forbidden


class _UnusedClient:
    """A client factory result that must never be exercised by these smoke tests.

    Any call would mean the local-inference gate failed to short-circuit, so all
    methods raise to make such a regression loud.
    """

    def __getattr__(self, name: str):  # pragma: no cover - defensive
        raise AssertionError(f"Ollama client method {name!r} was called in a smoke test")
