"""LangGraph orchestration spine.

Wires the agents and processing stages into a single stateful, checkpointed
directed graph: discovery -> extraction -> classification -> anti_hallucination
-> graph_write. State is checkpointed to PostgreSQL after each node so runs are
resumable and replayable with the same fixed seed. (Requirements 15.3, 15.4)

The orchestrator's execution engine is pure Python and imports without the
optional ``langgraph`` / PostgreSQL dependencies: LangGraph is compiled lazily by
:meth:`Orchestrator.build_graph`, and the checkpointer is injectable (an
in-memory checkpointer backs tests, a PostgreSQL-backed one backs production).
"""

from aegis.orchestration.checkpointer import (
    Checkpoint,
    InMemoryPipelineCheckpointer,
    PipelineCheckpointer,
    PostgresPipelineCheckpointer,
)
from aegis.orchestration.extraction_adapter import (
    StructuredExtraction,
    default_extractor,
    flatten_clauses,
)
from aegis.orchestration.pipeline import (
    DEFAULT_SEED,
    NODE_SEQUENCE,
    ActiveLearningStage,
    AnalysisRequest,
    ClassificationStage,
    CrossReferenceStage,
    DiscoveryStage,
    ExtractionStage,
    NegativeEvidenceStage,
    Orchestrator,
    PipelineNode,
    TemporalStage,
)
from aegis.orchestration.state import (
    PipelineError,
    PipelineState,
    deserialize_state,
    new_state,
    serialize_state,
)

__all__ = [
    # state
    "PipelineState",
    "PipelineError",
    "new_state",
    "serialize_state",
    "deserialize_state",
    # checkpointing
    "Checkpoint",
    "PipelineCheckpointer",
    "InMemoryPipelineCheckpointer",
    "PostgresPipelineCheckpointer",
    # extraction adapter
    "StructuredExtraction",
    "default_extractor",
    "flatten_clauses",
    # pipeline
    "DEFAULT_SEED",
    "NODE_SEQUENCE",
    "AnalysisRequest",
    "DiscoveryStage",
    "ExtractionStage",
    "ClassificationStage",
    "CrossReferenceStage",
    "TemporalStage",
    "NegativeEvidenceStage",
    "ActiveLearningStage",
    "Orchestrator",
    "PipelineNode",
]
