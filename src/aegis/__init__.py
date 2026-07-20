"""RDTII-AEGIS: Autonomous Evidence Graph Intelligence System.

An open-source, agentic AI system that autonomously discovers, extracts,
cross-references, and maps digital trade regulations to the UN Regulatory and
Digital Trade Integration Index (RDTII) framework.

Package layout (one subpackage per architectural component, per design.md):

- ``models``           Shared Pydantic v2 data models (documents, findings, ...).
- ``discovery``        Discovery Agent (portal crawling, hashing, provenance).
- ``extraction``       Extraction Engine (HTML / native PDF / scanned PDF).
- ``indicators``       Framework-agnostic Indicator Engine (YAML compiler).
- ``classifier``       Two-Pass Classifier (BGE-M3 retrieval + Qwen CoT).
- ``citation``         Citation Engine (exact citations + verbatim slices).
- ``antihallucination`` 5-layer Anti-Hallucination Framework (verification gates).
- ``graph``            Evidence Graph Service (Neo4j system of record).
- ``agents``           Cross-Reference, Temporal, and Negative-Evidence agents.
- ``learning``         Active Learning Module (human corrections as few-shots).
- ``export``           Export Engine (JSON / CSV / XLSX).
- ``validation``       RDTII ground-truth validation against ESCAP profiles.
- ``orchestration``    LangGraph orchestrator wiring the stateful pipeline.
- ``llm``              Swappable LLM backbone adapter over Ollama.
- ``api``              FastAPI REST layer.
"""

__version__ = "0.1.0"
