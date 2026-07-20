"""Property test for content-bound SHA-256 hashing.

Feature: rdtii-aegis, Property 1

Property 1: SHA-256 hashing is deterministic and content-bound.
*For any* document content, computing the SHA-256 hash twice yields identical
values, and the stored hash equals the hash of the stored content; two documents
with different content produce different hashes.

**Validates: Requirements 1.4**

The three clauses of the property are exercised directly against the
already-implemented :func:`compute_sha256` (defined in
``aegis.discovery.storage`` and re-exported from both ``aegis.discovery`` and
``aegis.models.document``):

1. **Deterministic** -- hashing the same bytes twice yields the same digest, and
   that digest matches the reference :func:`hashlib.sha256` implementation.
2. **Stored hash == hash of stored content** -- after the Discovery Agent stores
   a document via :class:`DocumentStorage`, the persisted ``sha256`` equals the
   SHA-256 of the bytes that were actually stored.
3. **Content-bound** -- two documents whose bytes differ produce different
   digests.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from aegis.discovery import DocumentStorage, InMemoryDocumentRepository, compute_sha256
from aegis.discovery import compute_sha256 as compute_sha256_discovery
from aegis.models import AuthorityTier, DocFormat, Provenance
from aegis.models.document import compute_sha256 as compute_sha256_models

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# 64 lowercase hexadecimal characters.
_HEX_DIGITS = set("0123456789abcdef")


def _complete_provenance() -> Provenance:
    """A complete provenance whose ``sha256`` is overwritten by storage on store.

    Provenance completeness is unrelated to Property 1; this just satisfies the
    storage gate so we can observe the digest the storage layer binds onto the
    persisted document.
    """
    return Provenance(
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )


def test_compute_sha256_is_the_same_reexported_function() -> None:
    """The discovery and models entry points expose one canonical function.

    Feature: rdtii-aegis, Property 1
    **Validates: Requirements 1.4**
    """
    assert compute_sha256 is compute_sha256_discovery
    assert compute_sha256 is compute_sha256_models


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(content=st.binary())
def test_sha256_is_deterministic(content: bytes) -> None:
    """Hashing the same bytes twice yields the same well-formed digest.

    Feature: rdtii-aegis, Property 1
    **Validates: Requirements 1.4**
    """
    first = compute_sha256(content)
    second = compute_sha256(content)

    # Deterministic: identical bytes always hash identically.
    assert first == second
    # And it is exactly the canonical SHA-256 hex digest of those bytes.
    assert first == hashlib.sha256(content).hexdigest()
    # Well-formed key shape: 64 lowercase hex characters.
    assert len(first) == 64
    assert set(first) <= _HEX_DIGITS


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(content=st.binary())
def test_stored_hash_equals_hash_of_stored_content(content: bytes) -> None:
    """The Discovery Agent's stored hash equals the hash of the stored bytes.

    Feature: rdtii-aegis, Property 1
    **Validates: Requirements 1.4**
    """
    storage = DocumentStorage(InMemoryDocumentRepository())

    result = storage.store(content=content, provenance=_complete_provenance())

    expected = compute_sha256(content)
    # The content-addressed key bound by storage is the hash of the bytes.
    assert result.sha256 == expected
    assert result.document.sha256 == expected
    # The persisted bytes are unchanged, so re-hashing them reproduces the key:
    # "the stored hash equals the hash of the stored content".
    assert result.document.content == content
    assert compute_sha256(result.document.content) == result.document.sha256
    # Document and provenance hashes can never drift apart.
    assert result.document.provenance.sha256 == result.document.sha256


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(left=st.binary(), right=st.binary())
def test_sha256_is_content_bound(left: bytes, right: bytes) -> None:
    """Different content produces different hashes; identical content does not.

    Feature: rdtii-aegis, Property 1
    **Validates: Requirements 1.4**
    """
    if left == right:
        # Same bytes must collapse to the same digest (the determinism face of
        # content-binding).
        assert compute_sha256(left) == compute_sha256(right)
    else:
        # Distinct bytes must yield distinct digests. A genuine SHA-256 collision
        # is computationally infeasible to generate, so any equality here would
        # signal the digest is not truly content-bound.
        assert compute_sha256(left) != compute_sha256(right)


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(content=st.binary(min_size=1), index=st.integers(min_value=0))
def test_single_byte_change_changes_the_hash(content: bytes, index: int) -> None:
    """Flipping any single byte of the content changes the digest.

    Feature: rdtii-aegis, Property 1
    **Validates: Requirements 1.4**
    """
    pos = index % len(content)
    mutated = bytearray(content)
    mutated[pos] ^= 0xFF  # flip every bit of one byte -> guaranteed different bytes
    assume(bytes(mutated) != content)

    assert compute_sha256(bytes(mutated)) != compute_sha256(content)
