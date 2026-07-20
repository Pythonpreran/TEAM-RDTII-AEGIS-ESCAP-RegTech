"""Content-addressed document storage and SHA-256 deduplication (R1.4, R1.10, R1.11).

This module is the Discovery Agent's persistence core. It implements the single
mechanism the design assigns to both content integrity and deduplication
(design.md §"Deduplication via SHA-256"):

> Every retrieved document is hashed with SHA-256; the hash is the unique key in
> ``documents``. A hash hit means "already stored" → no re-storage, just a new
> ``retrieval_events`` row.

Behavioural contract
--------------------
- :func:`compute_sha256` (re-exported from :mod:`aegis.models.document`) hashes
  the exact document bytes; the digest is the unique storage key (R1.4).
- :meth:`DocumentStorage.store` is **idempotent under duplicate content**
  (R1.10): the first call persists the content + complete provenance and records
  the first :class:`RetrievalEvent`; every later call with content that hashes to
  the same digest skips re-storage and merely appends a new
  :class:`RetrievalEvent` (source URL + timestamp) against the existing stored
  document (R1.11).

Testability
-----------
Persistence is injected through the small :class:`DocumentRepository` structural
interface. An :class:`InMemoryDocumentRepository` backs unit/property tests
without a live PostgreSQL, while :class:`PostgresDocumentRepository` imports
``psycopg`` only when constructed, so importing this module never requires a
database driver. Both speak the schema in ``migrations/0001_initial_schema.sql``
(``documents`` keyed by ``sha256``; append-only ``retrieval_events``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from aegis.models.document import StoredDocument, compute_sha256
from aegis.models.provenance import Provenance, RetrievalEvent

__all__ = [
    "compute_sha256",
    "IncompleteProvenanceError",
    "assert_complete_provenance",
    "StoreResult",
    "DocumentRepository",
    "InMemoryDocumentRepository",
    "PostgresDocumentRepository",
    "DocumentStorage",
]


# --------------------------------------------------------------------------- #
# Provenance completeness gate (R1.5, R1.6)
# --------------------------------------------------------------------------- #

# The provenance fields that must be present for content to be persisted (R1.5).
# ``sha256`` is bound by :meth:`DocumentStorage.store` from the content digest,
# so by the time this gate runs every field below is expected to be populated.
_REQUIRED_PROVENANCE_FIELDS: tuple[str, ...] = (
    "source_url",
    "retrieval_timestamp",
    "document_type",
    "jurisdiction",
    "authority_tier",
    "sha256",
)


class IncompleteProvenanceError(ValueError):
    """Raised when a document would be stored without complete provenance (R1.6).

    Carries the names of the missing/blank provenance fields so the caller can
    record the failure. Because this is raised *before* any write, the document
    content is discarded and no orphan content is ever persisted.
    """

    def __init__(self, missing_fields: list[str]) -> None:
        self.missing_fields = list(missing_fields)
        joined = ", ".join(self.missing_fields)
        super().__init__(
            f"incomplete provenance; missing or blank field(s): {joined} (R1.6)"
        )


def assert_complete_provenance(provenance: Provenance) -> None:
    """Verify ``provenance`` carries every field required to store content (R1.5).

    Checks the source URL, retrieval timestamp, document type, jurisdiction,
    authority tier, and SHA-256 are all present and non-blank. Raises
    :class:`IncompleteProvenanceError` listing any missing field; on success it
    returns ``None``. This is the gate the design assigns to "no stored content
    without complete provenance" (R1.6, design Property 3): the storage service
    calls it before opening the persistence transaction so that an incomplete
    record can never leave orphan content behind.
    """
    missing: list[str] = []
    for field in _REQUIRED_PROVENANCE_FIELDS:
        value = getattr(provenance, field, None)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field)
    if missing:
        raise IncompleteProvenanceError(missing)


# --------------------------------------------------------------------------- #
# Store result
# --------------------------------------------------------------------------- #


class StoreResult:
    """Outcome of a :meth:`DocumentStorage.store` call.

    ``deduplicated`` is ``False`` when the content was newly persisted and
    ``True`` when an existing document with the same SHA-256 was found and only a
    retrieval event was appended (R1.10, R1.11). ``document`` is the canonical
    stored document including its full retrieval-event history.
    """

    __slots__ = ("document", "deduplicated")

    def __init__(self, document: StoredDocument, *, deduplicated: bool) -> None:
        self.document = document
        self.deduplicated = deduplicated

    @property
    def sha256(self) -> str:
        """The content-addressed key of the stored document (R1.4)."""
        return self.document.sha256

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"StoreResult(sha256={self.document.sha256!r}, "
            f"deduplicated={self.deduplicated})"
        )


# --------------------------------------------------------------------------- #
# Persistence boundary
# --------------------------------------------------------------------------- #


@runtime_checkable
class DocumentRepository(Protocol):
    """Persistence boundary for content-addressed documents (R1.10, R1.11).

    Implementations key documents by SHA-256. :meth:`get` returns the stored
    document for a digest (or ``None``); :meth:`insert` persists a brand-new
    document with its first retrieval event; :meth:`append_retrieval_event`
    records an additional retrieval against an already-stored document and
    returns the updated document.
    """

    def get(self, sha256: str) -> StoredDocument | None:  # pragma: no cover - protocol
        """Return the stored document for ``sha256`` if present, else ``None``."""
        ...

    def insert(
        self, document: StoredDocument
    ) -> StoredDocument:  # pragma: no cover - protocol
        """Persist a new ``document`` (content + complete provenance)."""
        ...

    def append_retrieval_event(
        self, sha256: str, event: RetrievalEvent
    ) -> StoredDocument:  # pragma: no cover - protocol
        """Append a retrieval ``event`` to the existing document for ``sha256``."""
        ...


class InMemoryDocumentRepository:
    """In-memory :class:`DocumentRepository` for tests and local development.

    Stores at most one document per SHA-256 (the dedup invariant) and keeps the
    append-only retrieval-event history on each document. Returns copies so
    callers cannot mutate the store's internal state by reference.
    """

    def __init__(self) -> None:
        self._by_hash: dict[str, StoredDocument] = {}

    def get(self, sha256: str) -> StoredDocument | None:
        stored = self._by_hash.get(sha256)
        return stored.model_copy(deep=True) if stored is not None else None

    def insert(self, document: StoredDocument) -> StoredDocument:
        if document.sha256 in self._by_hash:
            # Defensive: DocumentStorage routes duplicates to append; never insert
            # over an existing key (would violate the unique-content invariant).
            raise ValueError(
                f"document with sha256 {document.sha256!r} already stored; "
                "use append_retrieval_event for duplicates (R1.10)"
            )
        self._by_hash[document.sha256] = document.model_copy(deep=True)
        return self._by_hash[document.sha256].model_copy(deep=True)

    def append_retrieval_event(
        self, sha256: str, event: RetrievalEvent
    ) -> StoredDocument:
        stored = self._by_hash.get(sha256)
        if stored is None:
            raise KeyError(f"no stored document for sha256 {sha256!r}")
        updated_events = [*stored.provenance.retrieval_events, event]
        updated_provenance = stored.provenance.model_copy(
            update={"retrieval_events": updated_events}
        )
        stored = stored.model_copy(update={"provenance": updated_provenance})
        self._by_hash[sha256] = stored
        return stored.model_copy(deep=True)

    def count(self) -> int:
        """Number of distinct stored documents (test convenience)."""
        return len(self._by_hash)


class PostgresDocumentRepository:
    """PostgreSQL-backed :class:`DocumentRepository` over the provenance schema.

    Speaks the ``documents`` (keyed by ``sha256``) and append-only
    ``retrieval_events`` tables from ``migrations/0001_initial_schema.sql``. The
    DB-API connection is injected (never opened at import time) and ``psycopg`` is
    only needed by the caller that builds the connection, so this module imports
    cleanly without a database driver.
    """

    _SELECT_DOC_SQL = (
        "SELECT document_id, sha256, source_url, jurisdiction, document_type, "
        "authority_tier FROM documents WHERE sha256 = %s"
    )
    _SELECT_EVENTS_SQL = (
        "SELECT source_url, retrieved_at FROM retrieval_events "
        "WHERE sha256 = %s ORDER BY id"
    )
    _INSERT_DOC_SQL = (
        "INSERT INTO documents "
        "(document_id, sha256, source_url, jurisdiction, document_type, "
        "authority_tier) VALUES (%s, %s, %s, %s, %s, %s)"
    )
    _INSERT_EVENT_SQL = (
        "INSERT INTO retrieval_events (sha256, source_url, retrieved_at) "
        "VALUES (%s, %s, %s)"
    )

    def __init__(self, connection: "_DBAPIConnection") -> None:
        self._connection = connection

    def get(self, sha256: str) -> StoredDocument | None:
        cursor = self._connection.cursor()
        try:
            cursor.execute(self._SELECT_DOC_SQL, (sha256,))
            row = cursor.fetchone()
            if row is None:
                return None
            cursor.execute(self._SELECT_EVENTS_SQL, (sha256,))
            event_rows = cursor.fetchall()
        finally:
            cursor.close()
        events = [
            RetrievalEvent(source_url=ev[0], retrieval_timestamp=ev[1])
            for ev in event_rows
        ]
        provenance = Provenance(
            source_url=row[2],
            retrieval_timestamp=events[0].retrieval_timestamp
            if events
            else _utcnow(),
            document_type=row[4],
            jurisdiction=row[3],
            authority_tier=row[5],
            sha256=row[1],
            retrieval_events=events,
        )
        # Content is not round-tripped by this provenance-only schema; callers
        # that need bytes use the object store. Reconstruct with empty content
        # since dedup decisions key solely on the hash.
        return StoredDocument(
            document_id=row[0],
            sha256=row[1],
            content=b"",
            provenance=provenance,
        )

    def insert(self, document: StoredDocument) -> StoredDocument:
        prov = document.provenance
        first_event = (
            prov.retrieval_events[0]
            if prov.retrieval_events
            else RetrievalEvent(
                source_url=prov.source_url,
                retrieval_timestamp=prov.retrieval_timestamp,
            )
        )
        cursor = self._connection.cursor()
        try:
            # Single transaction: the document row and its complete provenance
            # (the first retrieval event) are written together. Any failure rolls
            # the whole unit back so no orphan content row survives (R1.6,
            # design Property 3).
            cursor.execute(
                self._INSERT_DOC_SQL,
                (
                    document.document_id,
                    document.sha256,
                    str(prov.source_url),
                    prov.jurisdiction,
                    prov.document_type.value,
                    int(prov.authority_tier),
                ),
            )
            cursor.execute(
                self._INSERT_EVENT_SQL,
                (
                    document.sha256,
                    str(first_event.source_url),
                    first_event.retrieval_timestamp,
                ),
            )
            self._connection.commit()
        except Exception:
            # Roll back the partial transaction so content is never persisted
            # without its complete provenance (R1.6).
            self._connection.rollback()
            raise
        finally:
            cursor.close()
        return document

    def append_retrieval_event(
        self, sha256: str, event: RetrievalEvent
    ) -> StoredDocument:
        cursor = self._connection.cursor()
        try:
            cursor.execute(
                self._INSERT_EVENT_SQL,
                (sha256, str(event.source_url), event.retrieval_timestamp),
            )
        finally:
            cursor.close()
        self._connection.commit()
        stored = self.get(sha256)
        if stored is None:
            raise KeyError(f"no stored document for sha256 {sha256!r}")
        return stored


class _DBAPIConnection(Protocol):
    """Minimal DB-API 2.0 connection surface used by the Postgres repository."""

    def cursor(self) -> "_DBAPICursor": ...  # pragma: no cover - protocol
    def commit(self) -> object: ...  # pragma: no cover - protocol
    def rollback(self) -> object: ...  # pragma: no cover - protocol


class _DBAPICursor(Protocol):
    def execute(self, query: str, params: Any = ..., /) -> object: ...  # pragma: no cover - protocol
    def fetchone(self) -> Any: ...  # pragma: no cover - protocol
    def fetchall(self) -> list[Any]: ...  # pragma: no cover - protocol
    def close(self) -> object: ...  # pragma: no cover - protocol


# --------------------------------------------------------------------------- #
# Storage service
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    """Timezone-aware current UTC timestamp (avoids naive-datetime ambiguity)."""
    return datetime.now(timezone.utc)


class DocumentStorage:
    """Content-addressed storage with SHA-256 deduplication (R1.4, R1.10, R1.11).

    Wraps a :class:`DocumentRepository` and enforces the dedup invariant: content
    is hashed once with SHA-256 (R1.4); the digest is the unique storage key. The
    first time a digest is seen the content + provenance are persisted; every
    subsequent retrieval of identical content skips re-storage and appends a
    :class:`RetrievalEvent` to the existing document instead (R1.10, R1.11).
    """

    def __init__(self, repository: DocumentRepository) -> None:
        self._repository = repository

    def store(
        self,
        *,
        content: bytes,
        provenance: Provenance,
        document_id: str | None = None,
    ) -> StoreResult:
        """Store ``content`` with ``provenance``, deduplicating on SHA-256.

        Computes the SHA-256 of ``content`` (R1.4) and binds it onto the
        provenance. If a document with that digest already exists, this is a
        duplicate: re-storage is skipped and a new retrieval event (the
        provenance's source URL + retrieval timestamp) is appended to the
        existing document (R1.10, R1.11). Otherwise the content is persisted with
        its first retrieval event.

        ``document_id`` defaults to the SHA-256 digest so the storage key and the
        document id coincide for content-addressed lookups.

        Before persisting newly-seen content, the bound provenance is checked for
        completeness (R1.5): if any required field is missing the content is
        discarded and :class:`IncompleteProvenanceError` is raised, so content is
        never stored without complete provenance (R1.6).
        """
        digest = compute_sha256(content)
        event = RetrievalEvent(
            source_url=provenance.source_url,
            retrieval_timestamp=provenance.retrieval_timestamp,
        )

        existing = self._repository.get(digest)
        if existing is not None:
            updated = self._repository.append_retrieval_event(digest, event)
            return StoreResult(updated, deduplicated=True)

        # First sighting: persist content + complete provenance with the initial
        # retrieval event recorded in the dedup history. If the caller already
        # supplied events we keep them; otherwise we seed the history with this
        # first retrieval.
        events = list(provenance.retrieval_events) or [event]
        bound_provenance = provenance.model_copy(
            update={"sha256": digest, "retrieval_events": events}
        )
        # Provenance-completeness gate (R1.5, R1.6): refuse to persist content
        # unless every required provenance field is present. Raised *before* the
        # insert transaction opens, so an incomplete record discards the document
        # and never leaves orphan content behind (design Property 3).
        assert_complete_provenance(bound_provenance)
        document = StoredDocument(
            document_id=document_id or digest,
            sha256=digest,
            content=content,
            provenance=bound_provenance,
        )
        stored = self._repository.insert(document)
        return StoreResult(stored, deduplicated=False)

    def get(self, sha256: str) -> StoredDocument | None:
        """Return the stored document for ``sha256``, or ``None`` if absent."""
        return self._repository.get(sha256)
