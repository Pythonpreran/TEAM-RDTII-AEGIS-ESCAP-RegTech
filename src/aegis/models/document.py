"""Structured document and clause models (R2.5, R2.6, R15).

The Extraction Engine emits a :class:`StructuredDocument` preserving the legal
hierarchy (Act > Part > Section > Subsection > Clause) as nested
:class:`StructuredNode`s, with character offsets into a single canonical
``normalized_text`` buffer. :class:`Clause` carries a content-addressed
``clause_id`` (a deterministic hash of ``(document_id, path, offsets)``) so the
same corpus yields stable ids and offsets across runs (R15.3).
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, Field, HttpUrl, model_validator

from aegis.models.enums import DocFormat, NodeKind
from aegis.models.provenance import Provenance, RetrievalEvent, TemporalMetadata

__all__ = [
    "StructuredNode",
    "StructuredDocument",
    "StoredDocument",
    "Clause",
    "make_clause_id",
    "compute_sha256",
]

# SHA-256 hex digest pattern: 64 lowercase hexadecimal characters.
_SHA256_PATTERN = r"^[a-f0-9]{64}$"


class StructuredNode(BaseModel):
    """A node in the legal hierarchy with faithful character offsets (R2.5, R2.6).

    ``text`` is an exact slice of the document's canonical normalized buffer
    located between ``char_offset_start`` and ``char_offset_end``. Offsets are
    computed by exact substring location, never by the LLM.
    """

    kind: NodeKind
    identifier: str | None = None  # e.g. "IX", "26", "1", "(a)"
    title: str | None = None
    text: str  # exact slice of normalized buffer
    char_offset_start: int = Field(ge=0)  # R2.6
    char_offset_end: int = Field(ge=0)  # R2.6
    language: str  # ISO 639-1; en|th|pt|hi (R14.1)
    page: int | None = Field(default=None, ge=1)  # 1-based source page (R2.6)
    children: list["StructuredNode"] = Field(default_factory=list)

    @model_validator(mode="after")
    def offsets_ordered(self) -> "StructuredNode":
        """The end offset must never precede the start offset (R2.6)."""
        if self.char_offset_end < self.char_offset_start:
            raise ValueError(
                "char_offset_end must be >= char_offset_start "
                f"(got start={self.char_offset_start}, end={self.char_offset_end})"
            )
        return self


class StructuredDocument(BaseModel):
    """Hierarchy-preserving extraction output with a canonical text buffer (R2.5)."""

    document_id: str
    title: str
    jurisdiction: str
    source_url: HttpUrl
    sha256: str = Field(pattern=_SHA256_PATTERN)
    doc_format: DocFormat
    normalized_text: str  # canonical buffer that offsets refer to
    structure: list[StructuredNode] = Field(
        default_factory=list
    )  # Act > Part > Section > Subsection > Clause
    temporal: TemporalMetadata


class StoredDocument(BaseModel):
    """A document the Discovery Agent has committed to storage (R1.4, R1.5, R1.10).

    The document is content-addressed: its ``sha256`` is the SHA-256 digest of
    the exact ``content`` bytes (R1.4) and serves as the unique storage key, so
    two retrievals of identical content map to one :class:`StoredDocument`
    (R1.10). The complete :class:`Provenance` is stored alongside the content and
    accumulates a :class:`RetrievalEvent` for every retrieval — the first store
    plus each later duplicate hit (R1.11).

    A model validator enforces that ``sha256`` equals
    ``provenance.sha256``; the two can never drift apart.
    """

    document_id: str
    sha256: str = Field(pattern=_SHA256_PATTERN)
    content: bytes
    provenance: Provenance

    @model_validator(mode="after")
    def hash_matches_provenance(self) -> "StoredDocument":
        """The document hash and its provenance hash must agree (R1.4)."""
        if self.sha256 != self.provenance.sha256:
            raise ValueError(
                "sha256 must equal provenance.sha256 "
                f"(got document={self.sha256!r}, provenance={self.provenance.sha256!r})"
            )
        return self

    @property
    def retrieval_events(self) -> list["RetrievalEvent"]:
        """Convenience accessor for the document's dedup history (R1.11)."""
        return self.provenance.retrieval_events

    @classmethod
    def create(
        cls,
        *,
        document_id: str,
        content: bytes,
        provenance: Provenance,
    ) -> "StoredDocument":
        """Build a content-addressed :class:`StoredDocument` (R1.4).

        The SHA-256 is computed from ``content`` and written onto both the
        document and (a copy of) its provenance, so the two can never disagree.
        Use this in preference to the constructor whenever the digest should be
        derived from the bytes rather than supplied independently.
        """
        digest = compute_sha256(content)
        bound_provenance = provenance.model_copy(update={"sha256": digest})
        return cls(
            document_id=document_id,
            sha256=digest,
            content=content,
            provenance=bound_provenance,
        )


def compute_sha256(content: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``content`` (R1.4).

    Hashing is deterministic and content-bound: identical bytes always yield the
    same digest, and any change to the bytes changes the digest. The digest is
    the unique storage key used for deduplication (R1.10).
    """
    return hashlib.sha256(content).hexdigest()


def make_clause_id(
    document_id: str,
    path: list[str],
    char_offset_start: int,
    char_offset_end: int,
) -> str:
    """Compute a content-addressed, deterministic ``clause_id`` (R15.3).

    The id is a SHA-256 hash over ``(document_id, path, offsets)``. Identical
    inputs always yield the same id, so the same corpus produces stable clause
    ids across runs. ``path`` segments are joined with a delimiter that is
    escaped within segments to avoid collisions between different paths.
    """
    # Escape the backslash first, then the segment separator (\x1e), so that a
    # literal separator inside a segment cannot be confused with the boundary
    # between two segments.
    escaped_path = [
        segment.replace("\\", "\\\\").replace("\x1e", "\\x1e") for segment in path
    ]
    payload = "\x1f".join(
        [document_id, "\x1e".join(escaped_path), str(char_offset_start), str(char_offset_end)]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Clause(BaseModel):
    """A flattened clause with a content-addressed id and source offsets (R2.6, R15)."""

    clause_id: str  # stable hash of (document_id, path, offsets)
    document_id: str
    path: list[str] = Field(default_factory=list)  # ["Act","Part IX","S.26","(1)"]
    text: str
    char_offset_start: int = Field(ge=0)
    char_offset_end: int = Field(ge=0)
    language: str
    page: int | None = Field(default=None, ge=1)  # 1-based source page (R2.6)

    @model_validator(mode="after")
    def offsets_ordered(self) -> "Clause":
        """The end offset must never precede the start offset (R2.6)."""
        if self.char_offset_end < self.char_offset_start:
            raise ValueError(
                "char_offset_end must be >= char_offset_start "
                f"(got start={self.char_offset_start}, end={self.char_offset_end})"
            )
        return self

    @classmethod
    def create(
        cls,
        *,
        document_id: str,
        path: list[str],
        text: str,
        char_offset_start: int,
        char_offset_end: int,
        language: str,
        page: int | None = None,
    ) -> "Clause":
        """Construct a clause, deriving the content-addressed ``clause_id`` (R15.3).

        ``page`` (the 1-based source page) is carried for the citation's
        "Location Reference" but is **never** folded into ``clause_id``: the id remains
        a hash of ``(document_id, path, offsets)`` only, so clause ids stay stable
        across runs regardless of pagination (R15.3).
        """
        return cls(
            clause_id=make_clause_id(
                document_id, path, char_offset_start, char_offset_end
            ),
            document_id=document_id,
            path=path,
            text=text,
            char_offset_start=char_offset_start,
            char_offset_end=char_offset_end,
            language=language,
            page=page,
        )
