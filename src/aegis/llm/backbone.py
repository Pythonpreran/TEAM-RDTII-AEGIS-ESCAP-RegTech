"""Swappable LLM backbone adapter over Ollama.

:class:`LLMBackbone` resolves the three model roles (classifier, reasoner,
embedding) from environment-driven configuration and routes generation, chat,
and embedding calls to the local Ollama server. Swapping a model is a config
change only -- set ``AEGIS_CLASSIFIER_MODEL`` / ``AEGIS_REASONER_MODEL`` /
``AEGIS_EMBEDDING_MODEL`` and restart; no code changes are required
(Requirement 12.5).

Self-hosted guarantee (Requirements 12.1, 12.3, 12.4): the backbone only ever
talks to a local Ollama host or a configured local registry. Every inference and
every model pull is guarded by :meth:`AegisSettings.assert_local_inference`, so a
misconfigured proprietary/paid endpoint is refused before any network call.

The ``ollama`` package is imported lazily so this module (and the configuration
it exposes) can be imported and unit-tested without the optional runtime
dependency or a running Ollama server.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from aegis.config import AegisSettings, get_settings

__all__ = [
    "ModelRole",
    "OllamaClient",
    "LLMBackbone",
]


class ModelRole(str, Enum):
    """The three swappable model roles in the AEGIS backbone."""

    CLASSIFIER = "classifier"
    REASONER = "reasoner"
    EMBEDDING = "embedding"


@runtime_checkable
class OllamaClient(Protocol):
    """Structural type for the subset of the Ollama client AEGIS uses.

    Both ``ollama.Client`` and a test double satisfy this protocol, which keeps
    the backbone unit-testable without a live server.
    """

    def generate(self, *args: Any, **kwargs: Any) -> Any: ...
    def chat(self, *args: Any, **kwargs: Any) -> Any: ...
    def embed(self, *args: Any, **kwargs: Any) -> Any: ...
    def list(self, *args: Any, **kwargs: Any) -> Any: ...
    def pull(self, *args: Any, **kwargs: Any) -> Any: ...


# Deterministic decoding defaults (Requirements 15.3, 15.4). Callers may override
# per request, but reproducibility relies on temperature 0 and a fixed seed.
_DETERMINISTIC_OPTIONS: dict[str, Any] = {"temperature": 0.0, "top_p": 1.0, "seed": 0}


def _default_client_factory(host: str) -> OllamaClient:
    """Build a real ``ollama.Client`` bound to ``host`` (lazy import)."""
    try:
        import ollama
    except ImportError as exc:  # pragma: no cover - exercised only without ollama
        raise RuntimeError(
            "The 'ollama' package is required to run inference. Install it with "
            "'pip install ollama' and ensure a local Ollama server is running."
        ) from exc
    return ollama.Client(host=host)


class LLMBackbone:
    """Config-driven, self-hosted adapter over an Ollama server.

    Parameters
    ----------
    settings:
        The :class:`AegisSettings` to read model identifiers and the Ollama host
        from. Defaults to the process-wide cached settings.
    client_factory:
        Callable building an :class:`OllamaClient` from a host URL. Injectable
        for testing; defaults to constructing a real ``ollama.Client``.
    """

    def __init__(
        self,
        settings: AegisSettings | None = None,
        *,
        client_factory: Callable[[str], OllamaClient] = _default_client_factory,
    ) -> None:
        self._settings = settings or get_settings()
        self._client_factory = client_factory
        self._client: OllamaClient | None = None

    # -- configuration resolution -------------------------------------------------

    @property
    def settings(self) -> AegisSettings:
        return self._settings

    def model_for(self, role: ModelRole | str) -> str:
        """Resolve the configured model identifier for a role.

        This is the single source of truth for model selection: the backbone
        never hardcodes a model name, so changing the env value swaps the model
        (Requirement 12.5).
        """
        role = ModelRole(role)
        if role is ModelRole.CLASSIFIER:
            return self._settings.classifier_model
        if role is ModelRole.REASONER:
            return self._settings.reasoner_model
        return self._settings.embedding_model

    @property
    def models(self) -> dict[ModelRole, str]:
        """The resolved identifier for every role, as configured."""
        return {role: self.model_for(role) for role in ModelRole}

    # -- client lifecycle (local-only) -------------------------------------------

    @property
    def client(self) -> OllamaClient:
        """Lazily build and cache the Ollama client, enforcing local inference."""
        self._settings.assert_local_inference()
        if self._client is None:
            self._client = self._client_factory(self._settings.ollama_host)
        return self._client

    def _merge_options(self, options: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(_DETERMINISTIC_OPTIONS)
        if options:
            merged.update(options)
        return merged

    # -- inference ---------------------------------------------------------------

    def generate(
        self,
        role: ModelRole | str,
        prompt: str,
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Single-prompt completion against the model configured for ``role``."""
        return self.client.generate(
            model=self.model_for(role),
            prompt=prompt,
            options=self._merge_options(options),
            **kwargs,
        )

    def chat(
        self,
        role: ModelRole | str,
        messages: Sequence[dict[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Chat-style completion against the model configured for ``role``."""
        return self.client.chat(
            model=self.model_for(role),
            messages=list(messages),
            options=self._merge_options(options),
            **kwargs,
        )

    def embed(
        self,
        inputs: str | Sequence[str],
        *,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Embed text(s) with the configured multilingual embedding model."""
        return self.client.embed(
            model=self.model_for(ModelRole.EMBEDDING),
            input=inputs,
            options=self._merge_options(options),
            **kwargs,
        )

    # -- model management (local registry only) ----------------------------------

    def available_models(self) -> list[str]:
        """Return the model names currently pulled into the local Ollama host."""
        response = self.client.list()
        models = _response_field(response, "models") or []
        names: list[str] = []
        for entry in models:
            name = _response_field(entry, "model") or _response_field(entry, "name")
            if name:
                names.append(str(name))
        return names

    def ensure_models(self) -> dict[ModelRole, str]:
        """Pull any configured model not already present, from the local host.

        Only the local Ollama host or a configured local registry is contacted
        (Requirements 12.3, 12.4); ``assert_local_inference`` runs first via the
        ``client`` property.
        """
        present = set(self.available_models())
        for identifier in self.models.values():
            if identifier not in present:
                self.client.pull(identifier)
        return self.models


def _response_field(obj: Any, field: str) -> Any:
    """Read ``field`` from an Ollama response that may be a dict or an object."""
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field, None)
