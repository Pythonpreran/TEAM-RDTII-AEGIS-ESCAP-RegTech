"""Property test for provenance atomicity in the Discovery Agent's storage.

Feature: rdtii-aegis, Property 3

Property 3: No stored content without complete provenance.
*For any* candidate document, content is persisted if and only if complete
provenance (source URL, retrieval timestamp, document type, jurisdiction,
authority tier, SHA-256) is persisted in the same transaction; when provenance
is incomplete the document is discarded and no orphan content remains.

**Validates: Requirements 1.5, 1.6**

The already-implemented ``DocumentStorage`` (backed by an
``InMemoryDocumentRepository``) is exercised with provenance that is either
complete or has one-or-more required fields blanked out. The biconditional is
proven by checking both directions on a fresh store per example:

* **complete provenance -> content persisted** -- ``store`` succeeds, the
  repository holds exactly one document for the content's SHA-256, the document
  is retrievable, and its persisted provenance is itself complete (R1.5).
* **incomplete provenance -> nothing persisted** -- ``store`` raises
  :class:`IncompleteProvenanceError` naming the blank field(s), the repository
  holds zero documents, and the content's SHA-256 resolves to nothing, so no
  orphan content can survive (R1.6).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.discovery import (
    DocumentStorage,
    IncompleteProvenanceError,
    InMemoryDocumentRepository,
    assert_complete_provenance,
    compute_sha256,
)
from aegis.models import AuthorityTier, DocFormat, Provenance

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Unreserved-ASCII characters for the host/path of a generated HTTP(S) URL so
# every generated value parses as a valid ``HttpUrl``.
_URL_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-"

# Required provenance fields that a caller can leave incomplete and still reach
# the completeness gate inside ``DocumentStorage.store``. ``source_url``,
# ``retrieval_timestamp`` and ``sha256`` are excluded: the first two are consumed
# to build the retrieval event before the gate runs, and ``sha256`` is rebound
# from the content digest by ``store`` itself, so none of the three can be made
# incomplete from the caller side.
_BLANKABLE_FIELDS: tuple[str, ...] = ("jurisdiction", "document_type", "authority_tier")


@st.composite
def http_urls(draw: st.DrawFn) -> str:
    """Generate valid, plausible government-portal-style HTTP(S) URLs."""
    scheme = draw(st.sampled_from(("http", "https")))
    label = draw(st.text(alphabet=_URL_CHARS, min_size=1, max_size=12))
    tld = draw(st.sampled_from(("gov", "gov.sg", "go.th", "gov.in", "gov.br")))
    path = draw(st.text(alphabet=_URL_CHARS + "/", min_size=0, max_size=20))
    suffix = f"/{path}" if path else ""
    return f"{scheme}://{label}.{tld}{suffix}"


def _complete_provenance(url: str, when: datetime) -> Provenance:
    """Build a fully-populated provenance; ``sha256`` is rebound on store."""
    return Provenance(
        source_url=url,
        retrieval_timestamp=when,
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=AuthorityTier.TIER_1,
        sha256="0" * 64,
    )


def _blank_value(field: str, blank_text: str) -> object:
    """Return the value that makes ``field`` 'missing' for the completeness gate.

    For the plain-string ``jurisdiction`` a blank/whitespace string is the
    realistic incomplete case the gate treats as missing; for the enum-typed
    fields ``None`` is used (``model_copy`` does not re-validate, mirroring a
    record assembled without that field).
    """
    return blank_text if field == "jurisdiction" else None


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    content=st.binary(min_size=0, max_size=256),
    url=http_urls(),
    when=st.datetimes(
        min_value=datetime(2000, 1, 1),
        max_value=datetime(2035, 12, 31),
    ).map(lambda d: d.replace(tzinfo=timezone.utc)),
    # An empty list models a complete record; a non-empty subset models an
    # incomplete one with those required fields blanked out.
    blanked_fields=st.lists(
        st.sampled_from(_BLANKABLE_FIELDS), unique=True, max_size=len(_BLANKABLE_FIELDS)
    ),
    blank_text=st.sampled_from(("", "   ", "\t", "\n  ")),
)
def test_content_persisted_iff_provenance_complete(
    content: bytes,
    url: str,
    when: datetime,
    blanked_fields: list[str],
    blank_text: str,
) -> None:
    """Content is stored iff complete provenance is stored with it.

    Feature: rdtii-aegis, Property 3
    **Validates: Requirements 1.5, 1.6**
    """
    repo = InMemoryDocumentRepository()
    storage = DocumentStorage(repo)
    digest = compute_sha256(content)

    provenance = _complete_provenance(url, when)
    if blanked_fields:
        provenance = provenance.model_copy(
            update={f: _blank_value(f, blank_text) for f in blanked_fields}
        )

    if not blanked_fields:
        # Forward direction: complete provenance => content is persisted in the
        # same store, retrievable, and the persisted provenance is itself
        # complete (R1.5).
        result = storage.store(content=content, provenance=provenance)

        assert result.deduplicated is False
        assert result.sha256 == digest
        assert repo.count() == 1

        stored = storage.get(digest)
        assert stored is not None
        assert stored.sha256 == digest
        # The provenance committed alongside the content carries every required
        # field (the gate passes on the stored record).
        assert assert_complete_provenance(stored.provenance) is None
        # Exactly one retrieval event was recorded for this first store (R1.11).
        assert len(stored.retrieval_events) == 1
    else:
        # Reverse direction: incomplete provenance => the store refuses to
        # persist, names the missing field(s), and leaves no orphan content
        # behind (R1.6).
        with pytest.raises(IncompleteProvenanceError) as exc:
            storage.store(content=content, provenance=provenance)

        for field in blanked_fields:
            assert field in exc.value.missing_fields
        # No orphan content: the repository is empty and the digest resolves to
        # nothing.
        assert repo.count() == 0
        assert storage.get(digest) is None
