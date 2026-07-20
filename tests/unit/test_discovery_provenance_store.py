"""Unit tests for the transactional provenance store (task 3.4, R1.5, R1.6).

Covers two guarantees the design assigns to the Discovery Agent's ``_store``
(design.md §"Atomic provenance (R1.6)", Property 3):

1. **Completeness gate** — content is persisted only when the bound provenance
   carries every required field; an incomplete record discards the document and
   raises :class:`IncompleteProvenanceError` *before* any write (R1.5, R1.6).
2. **Atomic write + rollback** — the Postgres repository writes the document row
   and its first retrieval event in a single transaction and rolls back on any
   failure, so no orphan content row can survive (R1.6).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from aegis.discovery import (
    DocumentStorage,
    IncompleteProvenanceError,
    InMemoryDocumentRepository,
    PostgresDocumentRepository,
    assert_complete_provenance,
    compute_sha256,
)
from aegis.models import AuthorityTier, DocFormat, Provenance


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_provenance(
    *,
    url: str = "https://sso.agc.gov.sg/Act/PDPA2012",
    jurisdiction: str = "Singapore",
    when: datetime | None = None,
) -> Provenance:
    return Provenance(
        source_url=url,
        retrieval_timestamp=when or datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        document_type=DocFormat.HTML,
        jurisdiction=jurisdiction,
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )


# --------------------------------------------------------------------------- #
# Provenance completeness gate (R1.5, R1.6)
# --------------------------------------------------------------------------- #


def test_assert_complete_provenance_accepts_full_record() -> None:
    # A complete provenance passes the gate without raising.
    assert assert_complete_provenance(make_provenance()) is None


def test_assert_complete_provenance_rejects_blank_jurisdiction() -> None:
    with pytest.raises(IncompleteProvenanceError) as exc:
        assert_complete_provenance(make_provenance(jurisdiction="   "))
    assert "jurisdiction" in exc.value.missing_fields


def test_store_rejects_incomplete_provenance_and_persists_nothing() -> None:
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)

    with pytest.raises(IncompleteProvenanceError):
        storage.store(content=b"orphan body", provenance=make_provenance(jurisdiction=""))

    # No orphan content: nothing was persisted (R1.6).
    assert repo.count() == 0
    assert storage.get(compute_sha256(b"orphan body")) is None


def test_store_persists_when_provenance_is_complete() -> None:
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)

    result = storage.store(content=b"good body", provenance=make_provenance())

    assert result.deduplicated is False
    assert repo.count() == 1
    assert result.document.provenance.jurisdiction == "Singapore"


# --------------------------------------------------------------------------- #
# Atomic write + rollback in the Postgres repository (R1.6)
# --------------------------------------------------------------------------- #


class _FakeCursor:
    def __init__(self, conn: "_FakeConnection") -> None:
        self._conn = conn

    def execute(self, query: str, params: object = None) -> None:
        self._conn.executed.append(query)
        if self._conn.fail_on is not None and self._conn.fail_on in query:
            raise RuntimeError("simulated DB failure on retrieval_events insert")

    def close(self) -> None:
        self._conn.cursor_closed = True


class _FakeConnection:
    """A minimal DB-API double recording commit/rollback for transaction tests."""

    def __init__(self, *, fail_on: str | None = None) -> None:
        self.executed: list[str] = []
        self.committed = False
        self.rolled_back = False
        self.cursor_closed = False
        self.fail_on = fail_on

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


def _build_document() -> "object":
    from aegis.models import StoredDocument

    return StoredDocument.create(
        document_id="doc-1",
        content=b"a legal clause body",
        provenance=make_provenance(),
    )


def test_postgres_insert_commits_document_and_event_together() -> None:
    conn = _FakeConnection()
    repo = PostgresDocumentRepository(conn)

    repo.insert(_build_document())

    # Both the document row and the first retrieval event were written, then the
    # single transaction was committed (R1.6).
    assert any("INSERT INTO documents" in q for q in conn.executed)
    assert any("INSERT INTO retrieval_events" in q for q in conn.executed)
    assert conn.committed is True
    assert conn.rolled_back is False
    assert conn.cursor_closed is True


def test_postgres_insert_rolls_back_on_event_failure() -> None:
    # Fail when inserting the retrieval event: the whole unit must roll back so no
    # orphan document row is left behind (R1.6, design Property 3).
    conn = _FakeConnection(fail_on="INSERT INTO retrieval_events")
    repo = PostgresDocumentRepository(conn)

    with pytest.raises(RuntimeError, match="simulated DB failure"):
        repo.insert(_build_document())

    assert conn.committed is False
    assert conn.rolled_back is True
    assert conn.cursor_closed is True
