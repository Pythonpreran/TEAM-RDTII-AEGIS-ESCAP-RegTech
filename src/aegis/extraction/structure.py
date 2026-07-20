"""Legal-hierarchy assembly with faithful character offsets (R2.5, R2.6).

Both the HTML extractor and the native-PDF (Docling) extractor reduce their
source to a flat, ordered list of :class:`Segment`s (a block of text plus an
optional structural ``label``). This module turns that flat list into the legal
hierarchy — ``Act > Part > Section > Subsection > Clause`` — and emits the
result as :class:`StructuredNode`s whose ``text`` is an **exact slice** of a
single canonical ``normalized_text`` buffer.

The offset guarantee (Property 7, R2.6) is enforced *by construction*:

1. Segments are classified into legal-hierarchy node kinds by deterministic
   regular expressions (never by an LLM).
2. A nested tree of mutable :class:`_RawNode`s is built with a rank stack.
3. The canonical buffer is assembled in document (reading) order, recording the
   ``[start, end)`` span each node contributes.
4. Every emitted :class:`StructuredNode` sets ``text = normalized_text[start:end]``,
   so ``normalized_text[start:end] == node.text`` holds for *every* node and
   ``0 <= start <= end <= len(normalized_text)``.

No heavy parsing library is imported here; the module operates purely on the
``Segment`` intermediate representation, which keeps it importable and unit-
testable without BeautifulSoup/Docling installed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import HttpUrl

from aegis.models.document import StructuredDocument, StructuredNode
from aegis.models.enums import DocFormat, NodeKind
from aegis.models.provenance import TemporalMetadata

__all__ = [
    "Segment",
    "Classification",
    "ExtractionResult",
    "normalize_whitespace",
    "OffsetBuffer",
    "classify_segment",
    "build_extraction_result",
    "build_structured_document",
    "HEADER_LABELS",
    "TABLE_LABELS",
    "TITLE_LABELS",
]


# --------------------------------------------------------------------------- #
# Intermediate representation shared by the HTML and native-PDF extractors
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Segment:
    """A single ordered block of source text with an optional structural hint.

    ``label`` carries a format-specific structural hint (e.g. Docling's
    ``"section_header"`` / ``"table"``) used only to *break ties* when the legal
    pattern matchers are inconclusive; the legal-pattern classification always
    takes precedence so HTML and PDF are treated identically.

    ``page`` is the 1-based source page the block came from when the source
    format has pages (native / scanned PDF). It is optional and defaults to
    ``None`` so paginated formats can thread a page number through to the
    citation's "Location Reference" (e.g. ``p.14``) while page-less formats (HTML)
    leave it unset; every existing ``Segment(text=...)`` call site is unaffected.
    """

    text: str
    label: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class Classification:
    """The legal-hierarchy classification of a single :class:`Segment`."""

    kind: NodeKind
    identifier: str | None
    is_heading: bool


@dataclass(frozen=True)
class ExtractionResult:
    """The format-agnostic output of an extractor (R2.5, R2.6).

    ``normalized_text`` is the single canonical buffer; every node in
    ``structure`` carries offsets into exactly this buffer.

    ``ocr_quality_cer`` is the scanned-PDF OCR character-error-rate estimate
    (the raw-vs-corrected proxy described in
    :mod:`aegis.extraction.ocr_quality`), a fraction in ``[0, 1]``. It is
    ``None`` for the HTML and native-PDF paths, where no OCR ran, and is
    surfaced unchanged as the export JSON's ``ocr_quality_cer`` field.
    """

    normalized_text: str
    structure: list[StructuredNode]
    language: str
    doc_format: DocFormat
    title: str
    ocr_quality_cer: float | None = None


# --------------------------------------------------------------------------- #
# Structural-hint label vocabularies (Docling / HTML)
# --------------------------------------------------------------------------- #

#: Labels that mark a structural header when no legal pattern matches.
HEADER_LABELS: frozenset[str] = frozenset(
    {"section_header", "header", "subheader", "subtitle", "heading"}
)

#: Labels that mark a table; tables are preserved as clause-level text (R2.3).
TABLE_LABELS: frozenset[str] = frozenset({"table"})

#: Labels that mark the document title (consumed by the extractor, not a node).
TITLE_LABELS: frozenset[str] = frozenset({"title", "document_title", "doc_title"})


# --------------------------------------------------------------------------- #
# Whitespace normalization and the canonical offset buffer
# --------------------------------------------------------------------------- #

_WS_RE = re.compile(r"\s+")

#: Separator placed between successive text blocks in the canonical buffer.
SEGMENT_SEPARATOR = "\n"


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace to a single space and strip the ends.

    Normalization is fixed and deterministic (R15.4): identical source text
    always yields identical normalized text, which is the precondition for
    stable offsets and reproducible findings across runs.
    """
    return _WS_RE.sub(" ", text).strip()


class OffsetBuffer:
    """Builds the canonical buffer while recording each block's exact span.

    Each :meth:`append` normalizes the block, joins it to prior blocks with a
    single :data:`SEGMENT_SEPARATOR`, and returns the ``[start, end)`` offsets of
    the appended block within the final buffer. Whitespace-only blocks add
    nothing and report an empty span at the current position.
    """

    def __init__(self, separator: str = SEGMENT_SEPARATOR) -> None:
        self._chunks: list[str] = []
        self._separator = separator
        self._length = 0

    @property
    def length(self) -> int:
        """Current length of the buffer in characters."""
        return self._length

    def append(self, text: str) -> tuple[int, int]:
        """Append a normalized block; return its ``(start, end)`` char offsets."""
        normalized = normalize_whitespace(text)
        if not normalized:
            return (self._length, self._length)
        if self._chunks:
            self._chunks.append(self._separator)
            self._length += len(self._separator)
        start = self._length
        self._chunks.append(normalized)
        self._length += len(normalized)
        return (start, self._length)

    def build(self) -> str:
        """Return the assembled canonical buffer."""
        return "".join(self._chunks)


# --------------------------------------------------------------------------- #
# Legal-hierarchy classification (deterministic, never LLM)
# --------------------------------------------------------------------------- #

# "PART IX", "PART 9", "PART A"
_PART_RE = re.compile(r"^\s*PART\s+([0-9]+|[IVXLCDM]+|[A-Z])\b", re.IGNORECASE)
# "Section 26", "Sec. 26", "S. 26"
_SECTION_RE = re.compile(r"^\s*(?:SECTION|SEC\.?|S\.)\s+(\d+[A-Za-z]?)\b", re.IGNORECASE)
# "26. Protection of personal data"
_SECTION_DOT_RE = re.compile(r"^\s*(\d+[A-Za-z]?)\.\s+\S")
# "(1)", "(2A)" -> subsection (digit-leading inside parens)
_SUBSECTION_RE = re.compile(r"^\s*\((\d+[A-Za-z]?)\)")
# "(a)", "(b)", "(iv)" -> clause (letter-leading inside parens)
_CLAUSE_RE = re.compile(r"^\s*\(([A-Za-z]{1,4})\)")

#: Hierarchy depth rank for each node kind; lower binds looser (R2.5).
_RANK: dict[NodeKind, int] = {
    NodeKind.ACT: 0,
    NodeKind.PART: 1,
    NodeKind.SECTION: 2,
    NodeKind.SUBSECTION: 3,
    NodeKind.CLAUSE: 4,
}


def classify_segment(text: str, *, label: str | None = None) -> Classification:
    """Classify a block into a legal-hierarchy node kind (R2.5).

    Legal-text patterns are tried first and take precedence, so an identical
    block is classified identically regardless of whether it came from HTML or a
    native PDF. The structural ``label`` only breaks ties: a header-labeled block
    that matches no pattern is treated as a section heading; everything else
    defaults to a clause-level paragraph.
    """
    stripped = text.strip()

    part = _PART_RE.match(stripped)
    if part:
        return Classification(NodeKind.PART, part.group(1), is_heading=True)

    section = _SECTION_RE.match(stripped) or _SECTION_DOT_RE.match(stripped)
    if section:
        return Classification(NodeKind.SECTION, section.group(1), is_heading=True)

    subsection = _SUBSECTION_RE.match(stripped)
    if subsection:
        return Classification(NodeKind.SUBSECTION, subsection.group(1), is_heading=False)

    clause = _CLAUSE_RE.match(stripped)
    if clause:
        return Classification(NodeKind.CLAUSE, clause.group(1), is_heading=False)

    if label and label.lower() in HEADER_LABELS:
        return Classification(NodeKind.SECTION, None, is_heading=True)

    return Classification(NodeKind.CLAUSE, None, is_heading=False)


# --------------------------------------------------------------------------- #
# Mutable tree + offset assignment
# --------------------------------------------------------------------------- #


@dataclass
class _RawNode:
    """A mutable hierarchy node used while assembling offsets."""

    kind: NodeKind
    language: str
    identifier: str | None = None
    title: str | None = None
    own_text: str = ""
    page: int | None = None
    children: list[_RawNode] = field(default_factory=list)
    start: int = 0
    end: int = 0


def _assign_offsets(node: _RawNode, buffer: OffsetBuffer) -> None:
    """Pre-order walk: append each node's own text, then recurse into children.

    A node's span covers its own text plus every descendant's span, so a parent
    node's ``text`` is the exact concatenation of its subtree in the buffer.
    """
    spans: list[tuple[int, int]] = []

    if node.own_text:
        start, end = buffer.append(node.own_text)
        if end > start:
            spans.append((start, end))

    for child in node.children:
        _assign_offsets(child, buffer)
        spans.append((child.start, child.end))

    if spans:
        node.start = min(s for s, _ in spans)
        node.end = max(e for _, e in spans)
    else:
        # An empty node contributes nothing; collapse it to a zero-width span at
        # the current position (still satisfies 0 <= start <= end <= len).
        node.start = buffer.length
        node.end = buffer.length


def _resolve_page(node: _RawNode) -> int | None:
    """Return the smallest 1-based page among a node's own/descendant content.

    A leaf reports its own ``page``; a parent reports the minimum page found
    anywhere in its subtree (its own page plus every descendant's resolved
    page), so a parent spanning several pages is attributed to the first page it
    touches. Returns ``None`` when neither the node nor any descendant carries a
    page (e.g. an HTML document, which has no pages).
    """
    pages: list[int] = []
    if node.page is not None:
        pages.append(node.page)
    for child in node.children:
        child_page = _resolve_page(child)
        if child_page is not None:
            pages.append(child_page)
    return min(pages) if pages else None


def _to_structured(node: _RawNode, normalized_text: str) -> StructuredNode:
    """Convert a resolved :class:`_RawNode` into an immutable StructuredNode.

    ``text`` is set to the exact buffer slice between the recorded offsets, which
    is what makes Property 7 (offset fidelity) hold for every node by
    construction. ``page`` is the smallest source page found in the node's own or
    descendant content (``None`` for page-less formats such as HTML).
    """
    children = [_to_structured(child, normalized_text) for child in node.children]
    return StructuredNode(
        kind=node.kind,
        identifier=node.identifier,
        title=node.title,
        text=normalized_text[node.start : node.end],
        char_offset_start=node.start,
        char_offset_end=node.end,
        language=node.language,
        page=_resolve_page(node),
        children=children,
    )


# --------------------------------------------------------------------------- #
# Public assembly entry points
# --------------------------------------------------------------------------- #


def build_extraction_result(
    *,
    title: str | None,
    segments: list[Segment],
    language: str,
    doc_format: DocFormat,
    ocr_quality_cer: float | None = None,
) -> ExtractionResult:
    """Assemble a flat segment list into a hierarchy with faithful offsets.

    The returned :class:`ExtractionResult` carries one top-level ``ACT`` node
    (the document) containing the nested ``Part > Section > Subsection > Clause``
    structure, plus the single canonical ``normalized_text`` buffer that all
    offsets refer to. Segment order is preserved (Property 8 / R2.8): the buffer
    and the pre-order node sequence follow the input order exactly.

    ``ocr_quality_cer`` (default ``None``) is passed straight through to the
    result so the scanned-PDF path can attach its raw-vs-corrected OCR CER
    estimate while the HTML / native-PDF paths leave it unset.
    """
    resolved_title = (title or "").strip() or "Untitled Document"

    act = _RawNode(
        kind=NodeKind.ACT,
        language=language,
        identifier=None,
        title=resolved_title,
        own_text=resolved_title,
    )

    # Drop a leading heading that merely repeats the document title (an HTML
    # <h1> title banner or a Docling title item), so the title is not also
    # emitted as a spurious section node. Only the first content segment is
    # considered, keeping the rule deterministic and minimal.
    normalized_title = normalize_whitespace(resolved_title)
    effective_segments = list(segments)
    for index, segment in enumerate(effective_segments):
        if not segment.text.strip():
            continue
        if normalize_whitespace(segment.text) == normalized_title:
            effective_segments = effective_segments[index + 1 :]
        break

    stack: list[_RawNode] = [act]
    for segment in effective_segments:
        if not segment.text.strip():
            continue
        classification = classify_segment(segment.text, label=segment.label)
        node = _RawNode(
            kind=classification.kind,
            language=language,
            identifier=classification.identifier,
            title=segment.text.strip() if classification.is_heading else None,
            own_text=segment.text,
            page=segment.page,
        )
        # Pop until the stack top is a strictly looser-binding ancestor; the ACT
        # root (rank 0) is never popped because all segment ranks are >= 1.
        while len(stack) > 1 and _RANK[stack[-1].kind] >= _RANK[node.kind]:
            stack.pop()
        stack[-1].children.append(node)
        stack.append(node)

    buffer = OffsetBuffer()
    _assign_offsets(act, buffer)
    normalized_text = buffer.build()
    structure = [_to_structured(act, normalized_text)]

    return ExtractionResult(
        normalized_text=normalized_text,
        structure=structure,
        language=language,
        doc_format=doc_format,
        title=resolved_title,
        ocr_quality_cer=ocr_quality_cer,
    )


def build_structured_document(
    result: ExtractionResult,
    *,
    document_id: str,
    jurisdiction: str,
    source_url: str | HttpUrl,
    sha256: str,
    temporal: TemporalMetadata,
    title: str | None = None,
) -> StructuredDocument:
    """Wrap an :class:`ExtractionResult` into a persisted StructuredDocument.

    Temporal metadata is supplied by the caller (the Temporal Agent / orchestrator
    owns status and dates per R5.1); the extractor never fabricates it.
    """
    return StructuredDocument(
        document_id=document_id,
        title=(title or "").strip() or result.title,
        jurisdiction=jurisdiction,
        source_url=source_url,
        sha256=sha256,
        doc_format=result.doc_format,
        normalized_text=result.normalized_text,
        structure=result.structure,
        temporal=temporal,
    )
