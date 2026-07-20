"""Reviewer-decision persistence for the human-in-the-loop audit layer (R10.6).

This module is the persistence core behind the ``POST /findings/{id}/review``
endpoint. Requirement 10.6 mandates that when a Human_Reviewer approves, rejects,
flags, or edits a Finding, the reviewer decision is persisted and *associated
with the Finding*. The decision is recorded in the ``review_decisions`` table
described in design.md §7:

    CREATE TABLE review_decisions (              -- R10.6
        id            BIGSERIAL PRIMARY KEY,
        finding_id    TEXT NOT NULL,
        reviewer_id   TEXT NOT NULL,
        decision      TEXT NOT NULL
                      CHECK (decision IN ('APPROVE','REJECT','FLAG','EDIT')),
        edited_fields JSONB,
        decided_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    );

Behavioural contract
--------------------
- :meth:`ReviewDecisionRepository.add` persists one reviewer decision bound to a
  finding id, returning it with its store-assigned id and timestamp (R10.6).
- :meth:`ReviewDecisionRepository.list_for_finding` returns every recorded
  decision for a finding in insertion order, so the audit trail round-trips.

Testability
-----------
Persistence is injected through the small :class:`ReviewDecisionRepository`
structural interface, mirroring :mod:`aegis.discovery.storage`. The
:class:`InMemoryReviewDecisionRepository` backs unit tests without a live
PostgreSQL, while :class:`PostgresReviewDecisionRepository` imports nothing at
module load (the DB-API connection is injected), so importing this module never
requires a database driver.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

__all__ = [
    "ReviewDecisionType",
    "ReviewDecision",
    "ReviewDecisionRepository",
    "InMemoryReviewDecisionRepository",
    "PostgresReviewDecisionRepository",
]

#: The four reviewer actions the Audit UI offers (R10.3) and the
#: ``review_decisions.decision`` CHECK constraint enforces (design §7).
ReviewDecisionType = Literal["APPROVE", "REJECT", "FLAG", "EDIT"]


def _utcnow() -> datetime:
    """Timezone-aware current UTC timestamp (avoids naive-datetime ambiguity)."""
    return datetime.now(UTC)


class ReviewDecision(BaseModel):
    """A single reviewer decision bound to a finding (R10.6).

    Captures the four fields the ``review_decisions`` table records — the finding
    id the decision is bound to, the reviewer identifier, the decision verb, and
    the optional ``edited_fields`` payload of an ``EDIT`` — plus the
    store-assigned id and timestamp once persisted.
    """

    finding_id: str = Field(min_length=1)
    reviewer_id: str = Field(min_length=1)
    decision: ReviewDecisionType
    edited_fields: dict[str, Any] | None = None
    decision_id: int | None = None  # assigned by the store on persist
    decided_at: datetime | None = None


@runtime_checkable
class ReviewDecisionRepository(Protocol):
    """Persistence boundary for reviewer decisions (R10.6).

    Implementations append decisions bound to a finding id and read them back in
    insertion order. Keeping this a protocol lets the API run against PostgreSQL
    in production and an in-memory fake in tests.
    """

    def add(
        self, decision: ReviewDecision
    ) -> ReviewDecision:  # pragma: no cover - protocol
        """Persist ``decision`` bound to its finding id; return it stored."""
        ...

    def list_for_finding(
        self, finding_id: str
    ) -> list[ReviewDecision]:  # pragma: no cover - protocol
        """Return every decision recorded for ``finding_id`` in insertion order."""
        ...


class InMemoryReviewDecisionRepository:
    """In-memory :class:`ReviewDecisionRepository` for tests and local development.

    Appends decisions to an ordered list and assigns a monotonically increasing
    id, so the audit trail for a finding round-trips in the order it was written.
    Returns copies so callers cannot mutate stored state by reference.
    """

    def __init__(self) -> None:
        self._rows: list[ReviewDecision] = []
        self._next_id = 1

    def add(self, decision: ReviewDecision) -> ReviewDecision:
        stored = decision.model_copy(
            update={
                "decision_id": self._next_id,
                "decided_at": decision.decided_at or _utcnow(),
            }
        )
        self._rows.append(stored)
        self._next_id += 1
        return stored.model_copy(deep=True)

    def list_for_finding(self, finding_id: str) -> list[ReviewDecision]:
        return [
            row.model_copy(deep=True)
            for row in self._rows
            if row.finding_id == finding_id
        ]

    def count(self) -> int:
        """Total number of recorded decisions (test convenience)."""
        return len(self._rows)


class PostgresReviewDecisionRepository:
    """PostgreSQL-backed :class:`ReviewDecisionRepository` over the audit schema.

    Speaks the ``review_decisions`` table from
    ``migrations/0001_initial_schema.sql`` (design §7). The DB-API connection is
    injected (never opened at import time) and ``psycopg`` is only needed by the
    caller that builds the connection, so this module imports cleanly without a
    database driver. ``edited_fields`` is bound as a ``::jsonb`` literal so no
    pgvector/JSON type registration is required on the connection.
    """

    _INSERT_SQL = (
        "INSERT INTO review_decisions "
        "(finding_id, reviewer_id, decision, edited_fields) "
        "VALUES (%s, %s, %s, %s::jsonb) "
        "RETURNING id, decided_at"
    )
    _SELECT_SQL = (
        "SELECT id, finding_id, reviewer_id, decision, edited_fields, decided_at "
        "FROM review_decisions WHERE finding_id = %s ORDER BY id"
    )

    def __init__(self, connection: _DBAPIConnection) -> None:
        self._connection = connection

    def add(self, decision: ReviewDecision) -> ReviewDecision:
        edited = (
            json.dumps(decision.edited_fields)
            if decision.edited_fields is not None
            else None
        )
        cursor = self._connection.cursor()
        try:
            cursor.execute(
                self._INSERT_SQL,
                (
                    decision.finding_id,
                    decision.reviewer_id,
                    decision.decision,
                    edited,
                ),
            )
            row = cursor.fetchone()
        finally:
            cursor.close()
        self._connection.commit()
        return decision.model_copy(
            update={
                "decision_id": row[0] if row else None,
                "decided_at": row[1] if row and len(row) > 1 else None,
            }
        )

    def list_for_finding(self, finding_id: str) -> list[ReviewDecision]:
        cursor = self._connection.cursor()
        try:
            cursor.execute(self._SELECT_SQL, (finding_id,))
            rows = cursor.fetchall()
        finally:
            cursor.close()
        return [
            ReviewDecision(
                decision_id=row[0],
                finding_id=row[1],
                reviewer_id=row[2],
                decision=row[3],
                edited_fields=_coerce_jsonb(row[4]),
                decided_at=row[5] if len(row) > 5 else None,
            )
            for row in rows
        ]


def _coerce_jsonb(value: Any) -> dict[str, Any] | None:
    """Normalize a ``jsonb`` column read into a dict (or ``None``).

    Drivers may return the column already decoded (dict) or as a JSON string,
    depending on type registration; handle both so reads round-trip uniformly.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return dict(value)


class _DBAPIConnection(Protocol):
    """Minimal DB-API 2.0 connection surface used by the Postgres repository."""

    def cursor(self) -> "_DBAPICursor": ...  # pragma: no cover - protocol
    def commit(self) -> object: ...  # pragma: no cover - protocol


class _DBAPICursor(Protocol):
    def execute(self, query: str, params: Any = ..., /) -> object: ...  # pragma: no cover - protocol
    def fetchone(self) -> Any: ...  # pragma: no cover - protocol
    def fetchall(self) -> list[Any]: ...  # pragma: no cover - protocol
    def close(self) -> object: ...  # pragma: no cover - protocol
