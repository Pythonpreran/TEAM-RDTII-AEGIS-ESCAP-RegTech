"""Property test for idempotent document storage under duplicate content.

Feature: rdtii-aegis, Property 2

Property 2: Document storage is idempotent under duplicate content.
*For any* document content stored N times (N >= 1), the system holds exactly one
stored document for that SHA-256 and exactly N recorded retrieval events, each
carrying a source URL and timestamp.

**Validates: Requirements 1.10, 1.11**

The already-implemented ``DocumentStorage`` (backed by an
``InMemoryDocumentRepository``) is exercised by storing identical content N times
under arbitrary retrieval metadata. Idempotency is proven by checking that
(a) the repository never holds more than one document for the shared SHA-256,
(b) every store after the first reports ``deduplicated=True`` (no re-storage),
and (c) exactly N retrieval events accumulate against the single document, each
carrying a source URL and a timestamp (R1.10, R1.11).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.discovery import (
    DocumentStorage,
    InMemoryDocumentRepository,
    compute_sha256,
)
from aegis.models import AuthorityTier, DocFormat, Provenance

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Character set for the host/path segments of a generated HTTP(S) URL, kept to
# the unreserved-ASCII range so every generated value is a valid ``HttpUrl``.
_URL_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-"


@st.composite
def http_urls(draw: st.DrawFn) -> str:
    """Generate valid, plausible government-portal-style HTTP(S) URLs."""
    scheme = draw(st.sampled_from(("http", "https")))
    label = draw(st.text(alphabet=_URL_CHARS, min_size=1, max_size=12))
    tld = draw(st.sampled_from(("gov", "gov.sg", "go.th", "gov.in", "gov.br")))
    path = draw(st.text(alphabet=_URL_CHARS + "/", min_size=0, max_size=20))
    suffix = f"/{path}" if path else ""
    return f"{scheme}://{label}.{tld}{suffix}"


@st.composite
def retrieval_metadata(draw: st.DrawFn) -> tuple[str, datetime]:
    """Generate a (source URL, timezone-aware timestamp) retrieval pair."""
    url = draw(http_urls())
    when = draw(
        st.datetimes(
            min_value=datetime(2000, 1, 1),
            max_value=datetime(2035, 12, 31),
        )
    ).replace(tzinfo=timezone.utc)
    return url, when


def _provenance(url: str, when: datetime) -> Provenance:
    """Build complete provenance; ``sha256`` is rebound by storage on store."""
    return Provenance(
        source_url=url,
        retrieval_timestamp=when,
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    content=st.binary(min_size=0, max_size=512),
    retrievals=st.lists(retrieval_metadata(), min_size=1, max_size=8),
)
def test_storage_is_idempotent_under_duplicate_content(
    content: bytes, retrievals: list[tuple[str, datetime]]
) -> None:
    """Storing identical content N times yields one document and N events.

    Feature: rdtii-aegis, Property 2
    **Validates: Requirements 1.10, 1.11**
    """
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)
    digest = compute_sha256(content)
    n = len(retrievals)

    # Build provenance up front so the expected (normalized) source URL and
    # timestamp can be compared against what each retrieval event records.
    provenances = [_provenance(url, when) for url, when in retrievals]
    results = [
        storage.store(content=content, provenance=prov) for prov in provenances
    ]

    # (a) Exactly one stored document for the shared SHA-256 -- never re-stored.
    assert repo.count() == 1
    assert all(r.sha256 == digest for r in results)

    # (b) Only the first store persists; every later identical store dedups.
    assert results[0].deduplicated is False
    assert all(r.deduplicated is True for r in results[1:])

    # (c) Exactly N retrieval events accumulate against the single document...
    stored = storage.get(digest)
    assert stored is not None
    events = stored.retrieval_events
    assert len(events) == n
    # ...each carrying the source URL and timestamp of its retrieval (R1.11).
    for prov, event in zip(provenances, events):
        assert event.source_url is not None
        assert isinstance(event.retrieval_timestamp, datetime)
        assert event.source_url == prov.source_url
        assert event.retrieval_timestamp == prov.retrieval_timestamp
