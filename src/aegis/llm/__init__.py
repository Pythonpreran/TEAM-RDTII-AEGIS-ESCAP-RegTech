"""Swappable LLM backbone.

An ``LLMBackbone`` adapter over Ollama that resolves model identifiers from
environment-driven config keys (``AEGIS_CLASSIFIER_MODEL``,
``AEGIS_REASONER_MODEL``, ``AEGIS_EMBEDDING_MODEL``). Open-weight models only,
pulled from the local host or a configured local registry; no proprietary/paid
inference endpoints at classification time. (Requirement 12)
"""

from aegis.llm.backbone import LLMBackbone, ModelRole, OllamaClient

__all__ = ["LLMBackbone", "ModelRole", "OllamaClient"]
