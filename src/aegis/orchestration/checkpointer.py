"""Pipeline-state checkpointing for resumable, replayable runs (R15.3, R15.4).

The orchestrator checkpoints the :class:`~aegis.orchestration.state.PipelineState`
to PostgreSQL **after every node**, so a run can be resumed from where it stopped
and replayed deterministically with the same recorded seed (design §"Graph
topology" — "State is checkpointed to PostgreSQL after every node so a run is
resumable and replayable with the same seed").

Persistence is hidden behind the small :class:`PipelineCheckpointer` structural
interface, following the repository pattern used by the Discovery Agent's
``DocumentStorage`` and the Evidence Graph Service:

- :class:`InMemoryPipelineCheckpointer` backs unit tests and local runs with no
  database, keeping per-run checkpoint history for assertions.
- :class:`PostgresPipelineCheckpointer` writes each checkpoint to a
  ``pipeline_checkpoints`` table over an *injected* DB-API connection; ``psycopg``
  is only needed by the caller that builds the connection, so importing this
  module never requires a database driver.

A checkpoint stores the JSON-serialized state (see
:func:`~aegis.orchestration.state.serialize_state`) keyed by ``run_id`` with a
monotonically increasing ``step`` and the ``node`` that produced it. Loading a
run returns the latest checkpoint, which is the resume point.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from aegis.orchestration.state import (
    PipelineState,
    deserialize_state,
    serialize_state,
)

__all__ = [
    "Checkpoint",
    "PipelineCheckpointer",
    "InMemoryPipelineCheckpointer",
    "PostgresPipelineCheckpointer",
]


@dataclass(frozen=True)
class Checkpoint:
    """One persisted pipeline checkpoint (the state after a node ran).

    ``run_id`` identifies the run, ``step`` is the monotonically increasing
    checkpoint index, ``node`` is the stage that produced this state, and
    ``state`` is the deserialized :class:`PipelineState`. The latest checkpoint
    for a run is its resume point.
    """

    run_id: str
    step: int
    node: str
    state: PipelineState


@runtime_checkable
class PipelineCheckpointer(Protocol):
    """Persistence boundary for pipeline checkpoints (R15.3).

    Implementations persist a state snapshot after each node and load the latest
    snapshot for a run on resume. The orchestrator depends only on this contract,
    so an in-memory checkpointer (tests) and a PostgreSQL-backed one (production)
    are interchangeable.
    """

    def save(
        self, run_id: str, node: str, state: PipelineState
    ) -> Checkpoint:  # pragma: no cover - protocol
        """Persist ``state`` as the next checkpoint for ``run_id`` after ``node``."""
        ...

    def load_latest(
        self, run_id: str
    ) -> Checkpoint | None:  # pragma: no cover - protocol
        """Return the most recent checkpoint for ``run_id``, or ``None`` if none."""
        ...


class InMemoryPipelineCheckpointer:
    """In-memory :class:`PipelineCheckpointer` for tests and local development.

    Keeps the ordered checkpoint history per run, so tests can assert that the
    state was checkpointed after *every* node (R15.3). Snapshots are serialized
    and re-deserialized on save so a stored checkpoint is an independent copy
    that later in-place mutation of the live state cannot corrupt.
    """

    def __init__(self) -> None:
        self._history: dict[str, list[Checkpoint]] = {}

    def save(self, run_id: str, node: str, state: PipelineState) -> Checkpoint:
        history = self._history.setdefault(run_id, [])
        # Round-trip through serialization so the checkpoint is a detached copy.
        snapshot = deserialize_state(serialize_state(state))
        checkpoint = Checkpoint(
            run_id=run_id, step=len(history), node=node, state=snapshot
        )
        history.append(checkpoint)
        return checkpoint

    def load_latest(self, run_id: str) -> Checkpoint | None:
        history = self._history.get(run_id)
        if not history:
            return None
        return history[-1]

    # -- inspection helpers (test convenience) ------------------------------ #

    def history(self, run_id: str) -> list[Checkpoint]:
        """Return every checkpoint recorded for ``run_id``, in save order."""
        return list(self._history.get(run_id, ()))

    def nodes(self, run_id: str) -> list[str]:
        """Return the node names checkpointed for ``run_id``, in order."""
        return [c.node for c in self._history.get(run_id, ())]


class PostgresPipelineCheckpointer:
    """PostgreSQL-backed :class:`PipelineCheckpointer` over ``pipeline_checkpoints``.

    Each checkpoint is one row: ``(run_id, step, node, state jsonb)``. The DB-API
    connection is injected (never opened at import time) and ``psycopg`` is only
    needed by the caller that builds it, so this module imports without a driver.
    The serialized state is bound as a JSON string cast to ``jsonb``.
    """

    _INSERT_SQL = (
        "INSERT INTO pipeline_checkpoints (run_id, step, node, state) "
        "VALUES (%s, %s, %s, %s::jsonb)"
    )
    _NEXT_STEP_SQL = (
        "SELECT COALESCE(MAX(step) + 1, 0) FROM pipeline_checkpoints "
        "WHERE run_id = %s"
    )
    _SELECT_LATEST_SQL = (
        "SELECT step, node, state FROM pipeline_checkpoints "
        "WHERE run_id = %s ORDER BY step DESC LIMIT 1"
    )

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def save(self, run_id: str, node: str, state: PipelineState) -> Checkpoint:
        payload = json.dumps(serialize_state(state))
        cursor = self._connection.cursor()
        try:
            cursor.execute(self._NEXT_STEP_SQL, (run_id,))
            row = cursor.fetchone()
            step = int(row[0]) if row else 0
            cursor.execute(self._INSERT_SQL, (run_id, step, node, payload))
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise
        finally:
            cursor.close()
        # Return a detached copy of the saved state (mirrors the in-memory impl).
        return Checkpoint(
            run_id=run_id,
            step=step,
            node=node,
            state=deserialize_state(serialize_state(state)),
        )

    def load_latest(self, run_id: str) -> Checkpoint | None:
        cursor = self._connection.cursor()
        try:
            cursor.execute(self._SELECT_LATEST_SQL, (run_id,))
            row = cursor.fetchone()
        finally:
            cursor.close()
        if row is None:
            return None
        step, node, state_blob = row[0], row[1], row[2]
        # psycopg returns jsonb as a parsed object; tolerate a raw JSON string.
        blob = json.loads(state_blob) if isinstance(state_blob, str) else state_blob
        return Checkpoint(
            run_id=run_id,
            step=int(step),
            node=str(node),
            state=deserialize_state(blob),
        )
