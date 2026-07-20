"""Unit tests for content-addressed storage and SHA-256 dedup (task 3.1).

Covers the Discovery Agent's persistence core: deterministic, content-bound
SHA-256 hashing (R1.4), content storage, and idempotent deduplication that
appends a retrieval event instead of re-storing duplicate content (R1.10,
R1.11). The in-memory repository keeps these fast and driver-free.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest

from aegis.discovery import (
    DocumentStorage,
    InMemoryDocumentRepository,
    compute_sha256,
)
from aegis.models import (
    AuthorityTier,
    DocFormat,
    Provenance,
    StoredDocument,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_provenance(
    *,
    url: str = "https://sso.agc.gov.sg/Act/PDPA2012",
    when: datetime | None = None,
    sha256: str | None = None,
) -> Provenance:
    """Build a complete Provenance; sha256 is overwritten by storage on store."""
    return Provenance(
        source_url=url,
        retrieval_timestamp=when or datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256=sha256 or ("0" * 64),
    )


# --------------------------------------------------------------------------- #
# SHA-256 hashing (R1.4)
# --------------------------------------------------------------------------- #


def test_compute_sha256_matches_hashlib() -> None:
    content = b"An Act to govern the protection of personal data."
    assert compute_sha256(content) == hashlib.sha256(content).hexdigest()


def test_compute_sha256_is_deterministic() -> None:
    content = b"identical bytes hash identically"
    assert compute_sha256(content) == compute_sha256(content)


def test_compute_sha256_is_content_bound() -> None:
    assert compute_sha256(b"alpha") != compute_sha256(b"beta")
    # A single-bit/byte change must change the digest.
    assert compute_sha256(b"clause") != compute_sha256(b"clausE")


def test_compute_sha256_is_lowercase_hex_64() -> None:
    digest = compute_sha256(b"anything")
    assert len(digest) == 64
    assert digest == digest.lower()
    assert all(c in "0123456789abcdef" for c in digest)


# --------------------------------------------------------------------------- #
# StoredDocument model invariants (R1.4)
# --------------------------------------------------------------------------- #


def test_stored_document_create_binds_hash_to_content() -> None:
    content = b"a legal clause body"
    doc = StoredDocument.create(
        document_id="doc-1", content=content, provenance=make_provenance()
    )
    assert doc.sha256 == compute_sha256(content)
    assert doc.provenance.sha256 == doc.sha256


def test_stored_document_rejects_hash_provenance_mismatch() -> None:
    content = b"body"
    digest = compute_sha256(content)
    mismatched = make_provenance(sha256="a" * 64)
    with pytest.raises(ValueError, match="provenance"):
        StoredDocument(
            document_id="doc-1",
            sha256=digest,
            content=content,
            provenance=mismatched,
        )


# --------------------------------------------------------------------------- #
# Storage + dedup (R1.10, R1.11)
# --------------------------------------------------------------------------- #


def test_first_store_persists_content_and_first_retrieval_event() -> None:
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)
    content = b"unique document content"

    result = storage.store(content=content, provenance=make_provenance())

    assert result.deduplicated is False
    assert result.sha256 == compute_sha256(content)
    assert repo.count() == 1
    # The document id defaults to the digest for content-addressed lookup.
    assert result.document.document_id == result.sha256
    assert len(result.document.retrieval_events) == 1


def test_duplicate_content_skips_restore_and_appends_event() -> None:
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)
    content = b"the very same bytes"

    first = storage.store(
        content=content,
        provenance=make_provenance(url="https://portal-a.gov/doc"),
    )
    second = storage.store(
        content=content,
        provenance=make_provenance(
            url="https://portal-b.gov/mirror",
            when=datetime(2026, 2, 2, tzinfo=timezone.utc),
        ),
    )

    # No re-storage: still one stored document keyed by the same hash (R1.10).
    assert repo.count() == 1
    assert second.sha256 == first.sha256
    assert second.deduplicated is True
    # A retrieval event was appended against the existing document (R1.11).
    events = second.document.retrieval_events
    assert len(events) == 2
    assert str(events[0].source_url).startswith("https://portal-a.gov")
    assert str(events[1].source_url).startswith("https://portal-b.gov")


def test_distinct_content_stores_separately() -> None:
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)

    r1 = storage.store(content=b"document one", provenance=make_provenance())
    r2 = storage.store(content=b"document two", provenance=make_provenance())

    assert r1.sha256 != r2.sha256
    assert r1.deduplicated is False and r2.deduplicated is False
    assert repo.count() == 2


def test_repeated_duplicates_keep_appending_events() -> None:
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)
    content = b"hammered content"

    storage.store(content=content, provenance=make_provenance())
    for i in range(4):
        storage.store(
            content=content,
            provenance=make_provenance(
                url=f"https://portal-{i}.gov/x",
                when=datetime(2026, 3, i + 1, tzinfo=timezone.utc),
            ),
        )

    assert repo.count() == 1
    stored = storage.get(compute_sha256(content))
    assert stored is not None
    assert len(stored.retrieval_events) == 5  # 1 initial + 4 duplicates


def test_get_returns_none_for_unknown_hash() -> None:
    storage = DocumentStorage(InMemoryDocumentRepository())
    assert storage.get("f" * 64) is None
