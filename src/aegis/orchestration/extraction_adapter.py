"""Extraction adapter for the orchestration spine.

The classification stage consumes flat :class:`~aegis.models.document.Clause`
objects, but the Extraction Engine emits a hierarchy-preserving
:class:`~aegis.models.document.StructuredDocument`. This adapter bridges the two:
it detects a stored document's format, routes it to the matching extractor, and
flattens the resulting legal hierarchy into the leaf clauses the classifier
embeds — carrying along the canonical normalized buffer the verbatim-locking gate
needs (R2, R15).

The default extractor is dependency-light by design: the HTML path uses only the
standard library, so the orchestrator imports and unit-tests on HTML corpora
without Docling/Surya/pypdf installed. The native-PDF and scanned-PDF paths reuse
the existing extractor entry points (which import their heavy libraries lazily);
when those libraries are absent the extraction stage records the failure per
document and continues, rather than aborting the whole run.

Temporal metadata is *not* fabricated here: the core loop (task 9.1) wires only
discover -> extract -> classify -> verify -> graph_write, so a neutral
``IN_FORCE`` status is recorded as a placeholder. The Temporal Agent owns real
status/date resolution and is wired in as its own node by task 19.1.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from aegis.extraction.format_detection import DocumentInput, detect_format
from aegis.extraction.html_extractor import extract_html_document
from aegis.extraction.native_pdf_extractor import extract_native_pdf_document
from aegis.extraction.scanned_pdf_extractor import extract_scanned_pdf_document
from aegis.models.document import (
    Clause,
    StoredDocument,
    StructuredDocument,
    StructuredNode,
)
from aegis.models.enums import DocFormat, DocStatus
from aegis.models.provenance import TemporalMetadata

__all__ = [
    "StructuredExtraction",
    "flatten_clauses",
    "default_extractor",
]

# MIME hints derived from the stored document's recorded format, used only to
# break ties in format detection when content signatures are inconclusive.
_FORMAT_MIME: dict[DocFormat, str] = {
    DocFormat.HTML: "text/html",
    DocFormat.NATIVE_PDF: "application/pdf",
    DocFormat.SCANNED_PDF: "application/pdf",
}


@dataclass(frozen=True)
class StructuredExtraction:
    """The extraction output the orchestrator threads downstream.

    ``structured`` is the hierarchy-preserving document (carrying the canonical
    ``normalized_text`` buffer and the human-readable ``title``); ``clauses`` are
    the flattened leaf clauses the classifier embeds. Keeping both lets the
    orchestrator record the buffer (for verbatim locking) and the title (for
    citations) without re-walking the tree.
    """

    structured: StructuredDocument
    clauses: list[Clause]


def _iter_leaves(node: StructuredNode, path: list[str]) -> Iterator[tuple[StructuredNode, list[str]]]:
    """Yield every leaf node (no children) with the path of identifiers to it."""
    segment = f"{node.kind.value}:{node.identifier or node.title or ''}"
    current = [*path, segment]
    if not node.children:
        yield node, current
        return
    for child in node.children:
        yield from _iter_leaves(child, current)


# Minimum word count for a branch preamble to be worth emitting as a clause.
# Matches the classifier's _MIN_WORDS (20) so preambles shorter than what the
# classifier would accept are not emitted (saves work, no behavioural change).
_PREAMBLE_MIN_WORDS = 20


def _iter_clauses(node: StructuredNode, path: list[str]) -> Iterator[tuple[StructuredNode, list[str]]]:
    """Yield leaf nodes AND substantive preambles of branch nodes.

    A branch node (one with children) often carries substantive legal text *before*
    its first child — for example Section 129's subsection (1) text "(1) A data user
    shall not transfer any personal data..." sits in SUBSECTION:1's preamble area
    (between its own start offset and its first child's start offset). The original
    leaf-only walk silently dropped this text. This iterator emits a synthetic node
    for such preambles when they are long enough to be substantive.
    """
    segment = f"{node.kind.value}:{node.identifier or node.title or ''}"
    current = [*path, segment]
    if not node.children:
        yield node, current
        return
    # Check for preamble text: the span from node start to its first child's start.
    first_child_start = node.children[0].char_offset_start
    if first_child_start > node.char_offset_start:
        preamble_text = node.text[: first_child_start - node.char_offset_start]
        if preamble_text.strip() and len(preamble_text.split()) >= _PREAMBLE_MIN_WORDS:
            # Emit a synthetic node for the preamble text
            preamble_node = StructuredNode(
                kind=node.kind,
                identifier=node.identifier,
                title=node.title,
                text=preamble_text,
                char_offset_start=node.char_offset_start,
                char_offset_end=first_child_start,
                language=node.language,
                page=node.page,
                children=[],
            )
            yield preamble_node, [*current, "PREAMBLE:"]
    for child in node.children:
        yield from _iter_clauses(child, current)


def flatten_clauses(
    structured: StructuredDocument, *, document_id: str | None = None
) -> list[Clause]:
    """Flatten a :class:`StructuredDocument`'s hierarchy into leaf clauses.

    Walks the legal hierarchy and emits one :class:`Clause` per non-empty leaf
    node **plus one clause per substantive preamble of branch nodes**, deriving
    each clause's content-addressed id from ``(document_id, path, offsets)`` so
    the same corpus yields stable clause ids across runs (R15.3). Offsets and
    language are taken verbatim from the node, so a clause's text is an exact
    slice of the document's canonical buffer.

    Branch-node preambles (the text before a node's first child) are critical for
    legal statutes: e.g. SUBSECTION:1 of Section 129 of Malaysia's PDPA carries
    the obligation text "(1) A data user shall not transfer any personal data..."
    which precedes any child clause nodes. Without preamble extraction, this
    substantive text would be invisible to the classifier.
    """
    doc_id = document_id or structured.document_id
    clauses: list[Clause] = []
    for root in structured.structure:
        for leaf, path in _iter_clauses(root, []):
            if not leaf.text.strip():
                continue
            clauses.append(
                Clause.create(
                    document_id=doc_id,
                    path=path,
                    text=leaf.text,
                    char_offset_start=leaf.char_offset_start,
                    char_offset_end=leaf.char_offset_end,
                    language=leaf.language,
                    page=leaf.page,
                )
            )
    return clauses


def default_extractor(
    doc: StoredDocument, *, language: str = "en"
) -> StructuredExtraction:
    """Detect, route, and flatten a stored document for the classifier (R2).

    Format detection chooses exactly one extractor (HTML / native PDF / scanned
    PDF, R2.1); the HTML path is fully self-contained while the PDF paths import
    their heavy libraries lazily. A neutral ``IN_FORCE`` temporal placeholder is
    recorded (the Temporal Agent owns real status resolution). Raises whatever
    the underlying extractor raises (e.g. ``UnsupportedFormatError`` or a missing
    PDF-library error); the orchestrator's extraction node catches it per document
    and records a :class:`~aegis.orchestration.state.PipelineError`.
    """
    provenance = doc.provenance
    declared_mime = _FORMAT_MIME.get(provenance.document_type)
    doc_input = DocumentInput(
        document_id=doc.document_id,
        content=doc.content,
        declared_mime=declared_mime,
        source=str(provenance.source_url),
    )
    doc_format = detect_format(doc_input)

    temporal = TemporalMetadata(status=DocStatus.IN_FORCE)
    common = {
        "document_id": doc.document_id,
        "jurisdiction": provenance.jurisdiction,
        "source_url": str(provenance.source_url),
        "sha256": doc.sha256,
        "temporal": temporal,
        "language": language,
    }

    if doc_format is DocFormat.HTML:
        structured = extract_html_document(doc.content, **common)
    elif doc_format is DocFormat.NATIVE_PDF:
        structured = extract_native_pdf_document(doc.content, **common)
    else:  # SCANNED_PDF
        structured = extract_scanned_pdf_document(doc.content, **common)

    clauses = flatten_clauses(structured, document_id=doc.document_id)
    return StructuredExtraction(structured=structured, clauses=clauses)
