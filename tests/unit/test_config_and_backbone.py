"""Unit tests for the configuration module and the swappable LLM backbone.

Covers task 1.2: env-driven model resolution through the ``LLMBackbone`` adapter
and the local-only inference guard that keeps proprietary/paid endpoints
unreachable at classification time (Requirements 12.1, 12.3, 12.4, 12.5).

These are example/edge-case unit tests; the universal config-driven-selection
property (Property 37) is implemented separately in task 1.3.
"""

from __future__ import annotations

import pytest

from aegis.config import (
    AegisSettings,
    ProprietaryEndpointError,
    is_local_endpoint,
)
from aegis.llm import LLMBackbone, ModelRole


class _FakeOllamaClient:
    """Minimal in-memory stand-in for ``ollama.Client`` used in tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.pulled: list[str] = []
        self._present: list[str] = []

    def generate(self, **kwargs):
        self.calls.append(("generate", kwargs))
        return {"response": "ok", "model": kwargs["model"]}

    def chat(self, **kwargs):
        self.calls.append(("chat", kwargs))
        return {"message": {"content": "ok"}, "model": kwargs["model"]}

    def embed(self, **kwargs):
        self.calls.append(("embed", kwargs))
        return {"embeddings": [[0.0, 1.0]], "model": kwargs["model"]}

    def list(self, **kwargs):
        return {"models": [{"model": name} for name in self._present]}

    def pull(self, name, **kwargs):
        self.pulled.append(name)
        self._present.append(name)
        return {"status": "success"}


def _settings(**overrides) -> AegisSettings:
    base = {
        "classifier_model": "llama3.1:8b",
        "reasoner_model": "qwen2.5:14b",
        "embedding_model": "bge-m3",
        "ollama_host": "http://localhost:11434",
    }
    base.update(overrides)
    # _env_file=None isolates the test from any local .env file.
    return AegisSettings(_env_file=None, **base)


# --- configuration: defaults & env keys -------------------------------------


def test_settings_default_models_match_design():
    s = _settings()
    assert s.classifier_model == "llama3.1:8b"
    assert s.reasoner_model == "qwen2.5:14b"
    assert s.embedding_model == "bge-m3"


def test_settings_read_model_keys_from_environment(monkeypatch):
    monkeypatch.setenv("AEGIS_CLASSIFIER_MODEL", "mistral:7b")
    monkeypatch.setenv("AEGIS_REASONER_MODEL", "llama3.1:70b")
    monkeypatch.setenv("AEGIS_EMBEDDING_MODEL", "nomic-embed-text")
    s = AegisSettings(_env_file=None)
    assert s.classifier_model == "mistral:7b"
    assert s.reasoner_model == "llama3.1:70b"
    assert s.embedding_model == "nomic-embed-text"


# --- local-endpoint detection (R12.3, R12.4) --------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
        "http://0.0.0.0:11434",
        "http://ollama:11434",  # docker-compose service name
        "http://10.0.0.5:11434",  # RFC-1918 private
        "http://192.168.1.10:11434",
        "http://ollama.svc.cluster.local:11434",
    ],
)
def test_local_endpoints_are_local(url):
    assert is_local_endpoint(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://generativelanguage.googleapis.com",
        "https://api.anthropic.com",
        "https://api.mistral.ai",
        "https://8.8.8.8:11434",  # public IP
    ],
)
def test_proprietary_or_public_endpoints_are_not_local(url):
    assert is_local_endpoint(url) is False


def test_configured_local_registry_is_allowlisted():
    assert is_local_endpoint(
        "http://registry.corp.example:5000",
        allowlist=("registry.corp.example",),
    )


def test_allowlist_parsed_from_comma_separated_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://registry.corp.example:11434")
    monkeypatch.setenv(
        "AEGIS_LOCAL_REGISTRY_ALLOWLIST", "registry.corp.example, other.host"
    )
    s = AegisSettings(_env_file=None)
    assert s.local_registry_allowlist == ("registry.corp.example", "other.host")
    assert s.is_local_inference is True


# --- backbone: config-driven model resolution (R12.5) -----------------------


def test_backbone_resolves_models_from_config():
    backbone = LLMBackbone(_settings(), client_factory=lambda host: _FakeOllamaClient())
    assert backbone.model_for(ModelRole.CLASSIFIER) == "llama3.1:8b"
    assert backbone.model_for(ModelRole.REASONER) == "qwen2.5:14b"
    assert backbone.model_for(ModelRole.EMBEDDING) == "bge-m3"
    assert backbone.model_for("classifier") == "llama3.1:8b"


def test_backbone_swaps_model_via_config_without_code_change():
    swapped = _settings(classifier_model="phi3:mini")
    backbone = LLMBackbone(swapped, client_factory=lambda host: _FakeOllamaClient())
    assert backbone.model_for(ModelRole.CLASSIFIER) == "phi3:mini"


def test_generate_uses_configured_classifier_and_deterministic_options():
    fake = _FakeOllamaClient()
    backbone = LLMBackbone(_settings(), client_factory=lambda host: fake)
    backbone.generate(ModelRole.CLASSIFIER, "hello")
    kind, kwargs = fake.calls[-1]
    assert kind == "generate"
    assert kwargs["model"] == "llama3.1:8b"
    assert kwargs["options"]["temperature"] == 0.0
    assert kwargs["options"]["seed"] == 0


def test_embed_uses_configured_embedding_model():
    fake = _FakeOllamaClient()
    backbone = LLMBackbone(_settings(), client_factory=lambda host: fake)
    backbone.embed(["a", "b"])
    kind, kwargs = fake.calls[-1]
    assert kind == "embed"
    assert kwargs["model"] == "bge-m3"
    assert kwargs["input"] == ["a", "b"]


# --- backbone: local-only inference guard (R12.1, R12.3, R12.4) -------------


def test_backbone_blocks_proprietary_host_before_any_call():
    proprietary = _settings(ollama_host="https://api.openai.com")
    created: list[str] = []

    def factory(host: str):
        created.append(host)
        return _FakeOllamaClient()

    backbone = LLMBackbone(proprietary, client_factory=factory)
    with pytest.raises(ProprietaryEndpointError):
        _ = backbone.client
    assert created == []  # no client constructed for a proprietary endpoint


def test_ensure_models_pulls_missing_from_local_registry():
    fake = _FakeOllamaClient()
    backbone = LLMBackbone(_settings(), client_factory=lambda host: fake)
    backbone.ensure_models()
    assert set(fake.pulled) == {"llama3.1:8b", "qwen2.5:14b", "bge-m3"}
    # A second call is a no-op because the models are now present locally.
    fake.pulled.clear()
    backbone.ensure_models()
    assert fake.pulled == []
