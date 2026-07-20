"""Property test for configuration-driven model selection.

Feature: rdtii-aegis, Property 37

Property 37: Model selection is configuration-driven.
*For any* valid model identifier set in configuration, the LLM backbone resolves
and uses that model without any code change.

**Validates: Requirements 12.5**

The single ``LLMBackbone`` code path is exercised against arbitrary configured
model identifiers. Selection is proven config-driven by checking that (a) the
backbone *resolves* each role to exactly the configured identifier and (b) it
*uses* that identifier when routing generate/chat/embed calls to the underlying
Ollama client -- with no model name ever hardcoded in the adapter.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.config import AegisSettings
from aegis.llm import LLMBackbone, ModelRole

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Characters that make up a realistic Ollama model identifier (``family:tag``,
# optionally namespaced like ``registry/family:tag``).
_NAME_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/"
_TAG_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"


@st.composite
def ollama_model_identifiers(draw: st.DrawFn) -> str:
    """Generate valid, non-empty Ollama-style model identifiers.

    Produces either a bare model name (``llama3.1``) or a name with an explicit
    tag (``llama3.1:8b``), constrained to the identifier character set so the
    generated value is a plausible model the administrator could configure.
    """
    name = draw(st.text(alphabet=_NAME_CHARS, min_size=1, max_size=24))
    tag = draw(st.one_of(st.none(), st.text(alphabet=_TAG_CHARS, min_size=1, max_size=16)))
    return name if tag is None else f"{name}:{tag}"


class _RecordingOllamaClient:
    """In-memory Ollama stand-in that records the model used for each call."""

    def __init__(self) -> None:
        self.used_models: list[tuple[str, str]] = []

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        self.used_models.append(("generate", kwargs["model"]))
        return {"response": "ok", "model": kwargs["model"]}

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.used_models.append(("chat", kwargs["model"]))
        return {"message": {"content": "ok"}, "model": kwargs["model"]}

    def embed(self, **kwargs: Any) -> dict[str, Any]:
        self.used_models.append(("embed", kwargs["model"]))
        return {"embeddings": [[0.0]], "model": kwargs["model"]}

    def list(self, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover - unused here
        return {"models": []}

    def pull(self, name: str, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        return {"status": "success"}


def _backbone_for(
    classifier: str, reasoner: str, embedding: str
) -> tuple[LLMBackbone, _RecordingOllamaClient]:
    """Build a backbone whose only model knowledge comes from configuration."""
    settings_obj = AegisSettings(
        _env_file=None,
        classifier_model=classifier,
        reasoner_model=reasoner,
        embedding_model=embedding,
        ollama_host="http://localhost:11434",
    )
    client = _RecordingOllamaClient()
    backbone = LLMBackbone(settings_obj, client_factory=lambda host: client)
    return backbone, client


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    classifier=ollama_model_identifiers(),
    reasoner=ollama_model_identifiers(),
    embedding=ollama_model_identifiers(),
)
def test_model_selection_is_configuration_driven(
    classifier: str, reasoner: str, embedding: str
) -> None:
    """The backbone resolves and uses exactly the configured model per role.

    Feature: rdtii-aegis, Property 37
    **Validates: Requirements 12.5**
    """
    backbone, client = _backbone_for(classifier, reasoner, embedding)

    # (a) Resolution: each role maps to exactly the configured identifier, with
    #     no hardcoded fallback substituted by the adapter.
    assert backbone.model_for(ModelRole.CLASSIFIER) == classifier
    assert backbone.model_for(ModelRole.REASONER) == reasoner
    assert backbone.model_for(ModelRole.EMBEDDING) == embedding
    assert backbone.models == {
        ModelRole.CLASSIFIER: classifier,
        ModelRole.REASONER: reasoner,
        ModelRole.EMBEDDING: embedding,
    }

    # (b) Usage: the resolved identifier is what actually reaches the client for
    #     every inference path -- the same code routes whatever was configured.
    backbone.generate(ModelRole.CLASSIFIER, "prompt")
    backbone.chat(ModelRole.REASONER, [{"role": "user", "content": "hi"}])
    backbone.embed(["text"])

    assert client.used_models == [
        ("generate", classifier),
        ("chat", reasoner),
        ("embed", embedding),
    ]
