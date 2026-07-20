"""Environment-driven configuration for RDTII-AEGIS.

All runtime configuration is read from environment variables (optionally loaded
from a ``.env`` file), never hardcoded. Model identifiers in particular are
config keys so the open-weight backbone is swappable with zero code changes
(Requirement 12.5):

- ``AEGIS_CLASSIFIER_MODEL``  fast extraction / classification model
- ``AEGIS_REASONER_MODEL``    chain-of-thought reasoning model
- ``AEGIS_EMBEDDING_MODEL``   multilingual embedding model

The :class:`AegisSettings` object also carries the Ollama host and a local
inference guard. AEGIS must never reach a proprietary or paid third-party
inference API at classification time; model weights and inference are served
only from the local host or a configured local registry (Requirements 12.3,
12.4). :func:`is_local_endpoint` and :meth:`AegisSettings.assert_local_inference`
enforce that rule.
"""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "AegisSettings",
    "ProprietaryEndpointError",
    "is_local_endpoint",
    "get_settings",
]


class ProprietaryEndpointError(RuntimeError):
    """Raised when inference would target a non-local (proprietary/paid) endpoint.

    AEGIS is self-hosted: classification and reasoning run only against a local
    Ollama host or a configured local registry (Requirements 12.3, 12.4). Any
    attempt to resolve inference against a public/third-party host is refused.
    """


# Hostnames of well-known proprietary or paid inference providers. Matching one
# of these yields a clearer error message; the authoritative gate is still the
# allowlist-style :func:`is_local_endpoint` check below.
_PROPRIETARY_INFERENCE_HOSTS: tuple[str, ...] = (
    "openai.com",
    "azure.com",
    "azureopenai.com",
    "anthropic.com",
    "googleapis.com",
    "google.com",
    "cohere.ai",
    "cohere.com",
    "mistral.ai",
    "huggingface.co",
    "replicate.com",
    "together.ai",
    "together.xyz",
    "groq.com",
    "perplexity.ai",
    "amazonaws.com",
    "deepseek.com",
    "fireworks.ai",
)

# Suffixes that denote a private / cluster-internal host reachable only on the
# local network (Docker, Kubernetes, mDNS).
_LOCAL_HOST_SUFFIXES: tuple[str, ...] = (
    ".local",
    ".internal",
    ".svc",
    ".svc.cluster.local",
)

_LOOPBACK_HOSTNAMES: frozenset[str] = frozenset(
    {"localhost", "0.0.0.0", "127.0.0.1", "::1"}
)


def _matches_proprietary_host(host: str) -> bool:
    """Return True if ``host`` is (a subdomain of) a known proprietary provider."""
    host = host.lower()
    return any(host == p or host.endswith("." + p) for p in _PROPRIETARY_INFERENCE_HOSTS)


def is_local_endpoint(url: str, *, allowlist: tuple[str, ...] = ()) -> bool:
    """Return True if ``url`` points at a local host or configured local registry.

    A host is considered local when it is:

    - an explicit loopback name (``localhost``, ``127.0.0.1``, ``::1``, ``0.0.0.0``),
    - a loopback or RFC-1918 private IP address,
    - a bare service name with no dots (e.g. the ``ollama`` docker-compose service),
    - a private/cluster suffix (``.local``, ``.internal``, ``.svc`` ...), or
    - explicitly named in ``allowlist`` (a configured local registry).

    Anything else (including any known proprietary inference host) is non-local.
    """
    if not url:
        return False

    # Accept bare ``host:port`` forms by giving urlsplit a scheme to parse.
    candidate = url if "//" in url else f"//{url}"
    parts = urlsplit(candidate, scheme="http")
    host = (parts.hostname or "").strip().lower()
    if not host:
        return False

    if host in {h.lower() for h in allowlist}:
        return True

    # A known proprietary provider is never local, even if oddly formatted.
    if _matches_proprietary_host(host):
        return False

    if host in _LOOPBACK_HOSTNAMES:
        return True

    if any(host == s.lstrip(".") or host.endswith(s) for s in _LOCAL_HOST_SUFFIXES):
        return True

    # Bare single-label hostnames (docker-compose / k8s service names) are local.
    if "." not in host and ":" not in host:
        return True

    # Private / loopback IP literals are local; public IPs are not.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


class AegisSettings(BaseSettings):
    """Typed, environment-driven settings for the AEGIS runtime.

    Field values are read from environment variables (or a ``.env`` file) using
    the exact keys documented in ``.env.example``. Defaults match the open-weight
    models fixed in the design (Llama 3.1 8B, Qwen 2.5 14B, BGE-M3) so the system
    is runnable out of the box while remaining fully swappable via config.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        enable_decoding=False,
    )

    # --- LLM backbone (open-weight models served via Ollama) ---
    classifier_model: str = Field(
        default="llama3.1:8b",
        validation_alias=AliasChoices("AEGIS_CLASSIFIER_MODEL", "classifier_model"),
        description="Fast extraction/classification model identifier (Ollama tag).",
    )
    reasoner_model: str = Field(
        default="qwen2.5:7b",
        validation_alias=AliasChoices("AEGIS_REASONER_MODEL", "reasoner_model"),
        description="Chain-of-thought reasoning model identifier (Ollama tag).",
    )
    embedding_model: str = Field(
        default="bge-m3",
        validation_alias=AliasChoices("AEGIS_EMBEDDING_MODEL", "embedding_model"),
        description="Multilingual embedding model identifier (Ollama tag).",
    )
    ollama_host: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("OLLAMA_HOST", "ollama_host"),
        description="Base URL of the local Ollama server / registry.",
    )
    ollama_max_loaded_models: int = Field(
        default=1,
        ge=1,
        validation_alias=AliasChoices(
            "OLLAMA_MAX_LOADED_MODELS", "ollama_max_loaded_models"
        ),
        description="Max models resident on the GPU at once (8 GB VRAM => 1).",
    )
    local_registry_allowlist: tuple[str, ...] = Field(
        default=(),
        validation_alias=AliasChoices(
            "AEGIS_LOCAL_REGISTRY_ALLOWLIST", "local_registry_allowlist"
        ),
        description=(
            "Extra hostnames treated as a trusted local registry, "
            "comma-separated in the environment."
        ),
    )

    # --- Data stores ---
    neo4j_uri: str = Field(
        default="bolt://localhost:7687",
        validation_alias=AliasChoices("NEO4J_URI", "neo4j_uri"),
    )
    neo4j_user: str = Field(
        default="neo4j",
        validation_alias=AliasChoices("NEO4J_USER", "neo4j_user"),
    )
    neo4j_password: str = Field(
        default="changeme",
        validation_alias=AliasChoices("NEO4J_PASSWORD", "neo4j_password"),
    )
    qdrant_url: str = Field(
        default="http://localhost:6333",
        validation_alias=AliasChoices("QDRANT_URL", "qdrant_url"),
    )
    postgres_dsn: str = Field(
        default="postgresql://aegis:changeme@localhost:5432/aegis",
        validation_alias=AliasChoices("POSTGRES_DSN", "postgres_dsn"),
    )

    # --- API auth ---
    api_bearer_token: str = Field(
        default="changeme",
        validation_alias=AliasChoices("AEGIS_API_BEARER_TOKEN", "api_bearer_token"),
    )

    @field_validator("local_registry_allowlist", mode="before")
    @classmethod
    def _split_allowlist(cls, value: object) -> object:
        """Accept a comma-separated env string for the registry allowlist."""
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        return value

    @property
    def is_local_inference(self) -> bool:
        """True iff the configured Ollama host is local / a local registry."""
        return is_local_endpoint(
            self.ollama_host, allowlist=tuple(self.local_registry_allowlist)
        )

    def assert_local_inference(self) -> None:
        """Raise :class:`ProprietaryEndpointError` unless inference is local-only.

        Enforces Requirements 12.3 and 12.4: no proprietary/paid third-party
        inference endpoint may be reachable; pull and serve only from the local
        host or a configured local registry.
        """
        if not self.is_local_inference:
            raise ProprietaryEndpointError(
                f"Ollama host {self.ollama_host!r} is not a local host or configured "
                "local registry. AEGIS runs inference only against self-hosted "
                "open-weight models (Requirements 12.3, 12.4). Set OLLAMA_HOST to a "
                "local endpoint or add the host to AEGIS_LOCAL_REGISTRY_ALLOWLIST."
            )


@lru_cache(maxsize=1)
def get_settings() -> AegisSettings:
    """Return a process-wide cached :class:`AegisSettings` instance."""
    return AegisSettings()
