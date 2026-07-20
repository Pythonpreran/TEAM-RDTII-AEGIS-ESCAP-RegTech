"""Citation Engine (R3.4, R11.3, R15.1).

Builds the exact :class:`~aegis.models.finding.Citation` for a finding and
extracts the verbatim quote as a character-for-character slice of the
document's canonical normalized buffer between recorded character offsets.

The verbatim quote is **never** produced by the LLM: it is sliced from the
stored source text using offsets, which is the precondition for the
Anti-Hallucination Framework's verbatim-locking gate (Layer 2, R8.2) and for
reproducible, fully-traceable citations (R15.1). Every citation field is read
directly from the stored document and its provenance, so a citation can never
drift from the exact bytes it points at.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, model_validator

from aegis.models.document import Clause, StoredDocument, StructuredDocument
from aegis.models.finding import Citation

__all__ = [
    "VerbatimQuote",
    "CitationEngine",
    "derive_locators",
    "slice_normalized_buffer",
    "parse_law_number",
]

# A Verbatim_Quote for a positive finding must be at least 20 words (R3.4).
MIN_VERBATIM_WORDS = 20

# --------------------------------------------------------------------------- #
# Law-number / reference parsing (export "Law Number / Ref", MASTER_PLAN §0.5)
# --------------------------------------------------------------------------- #
#
# A small, conservative parser that recovers a clean law-number/reference string
# from a document title. It is deliberately strict: it returns ``None`` rather
# than guessing, so the export never fabricates a reference. The single subtle
# rule is the *year guard*: a bare "Act <N>" is only a law number when ``N`` is
# not a 4-digit calendar year — "Personal Data Protection Act 2010" names the
# year 2010, not "Act 2010"; only "Act No. 2010" (an explicit "No.") or a
# non-year number such as "Act 709" is treated as a number.

# A token is treated as a calendar year (not a law number) when it is exactly
# four digits in the plausible legislative range 1900-2099.
def _is_four_digit_year(token: str) -> bool:
    """True when ``token`` is a 4-digit year in 1900-2099 (used by the guard)."""
    return len(token) == 4 and token.isdigit() and 1900 <= int(token) <= 2099


# "No. <N> of <year>", optionally parenthesized, e.g. "(No. 5 of 2007)".
_NO_OF_YEAR_RE = re.compile(
    r"\(?\s*No\.?\s*(\d+)\s+of\s+(\d{4})\s*\)?", re.IGNORECASE
)
# "Act [No.] <N> of <year>", e.g. "Act 5 of 2007" / "Act No. 26 of 2012".
_ACT_OF_YEAR_RE = re.compile(
    r"\bAct\s+(?:No\.?\s*)?(\d+)\s+of\s+(\d{4})\b", re.IGNORECASE
)
# "Act No. <N>", e.g. "Act No. 709" (explicit "No." — year guard does not apply).
_ACT_NO_RE = re.compile(r"\bAct\s+No\.?\s*(\d+)\b", re.IGNORECASE)
# "Act <N>", e.g. "Act 709"; subject to the year guard so "Act 2010" is rejected.
_ACT_N_RE = re.compile(r"\bAct\s+(\d+)\b", re.IGNORECASE)
# "No. <N>", e.g. the Lao "No. 31".
_NO_RE = re.compile(r"\bNo\.?\s*(\d+)\b", re.IGNORECASE)
# "Cap. <N>" / "Chapter <N>", e.g. Singapore "Cap. 50".
_CAP_RE = re.compile(r"\b(?:Cap\.?|Chapter)\s*(\d+[A-Za-z]?)\b", re.IGNORECASE)
# "BE <year>" / "B.E. <year>", the Thai Buddhist-era year, e.g. "B.E. 2562".
_BE_RE = re.compile(r"\bB\.?E\.?\s*(\d{4})\b", re.IGNORECASE)


def parse_law_number(title: str) -> str | None:
    """Parse a clean law-number/reference string from a document ``title``.

    Recognized patterns (all case-insensitive), in decreasing specificity:

    - ``"Act [No.] <N> of <year>"`` -> ``"Act <N> of <year>"``
    - ``"(No. <N> of <year>)"`` / ``"No. <N> of <year>"`` -> ``"No. <N> of <year>"``
    - ``"Act No. <N>"`` -> ``"Act <N>"``
    - ``"Act <N>"`` -> ``"Act <N>"`` **only** when ``<N>`` is not a 4-digit year
      (1900-2099); a bare year such as "Act 2010" is *not* a law number.
    - ``"No. <N>"`` -> ``"No. <N>"`` (e.g. the Lao "No. 31")
    - ``"Cap. <N>"`` / ``"Chapter <N>"`` -> ``"Cap. <N>"``
    - ``"BE <year>"`` / ``"B.E. <year>"`` -> ``"BE <year>"`` (Thai Buddhist era)

    Returns ``None`` when no pattern matches, so the export's "Law Number / Ref"
    column is left blank rather than fabricated.
    """
    if not title:
        return None

    if (m := _ACT_OF_YEAR_RE.search(title)) is not None:
        return f"Act {m.group(1)} of {m.group(2)}"

    if (m := _NO_OF_YEAR_RE.search(title)) is not None:
        return f"No. {m.group(1)} of {m.group(2)}"

    if (m := _ACT_NO_RE.search(title)) is not None:
        return f"Act {m.group(1)}"

    # "Act <N>" — only a law number when N is not a bare calendar year.
    if (m := _ACT_N_RE.search(title)) is not None and not _is_four_digit_year(
        m.group(1)
    ):
        return f"Act {m.group(1)}"

    if (m := _NO_RE.search(title)) is not None:
        return f"No. {m.group(1)}"

    if (m := _CAP_RE.search(title)) is not None:
        return f"Cap. {m.group(1)}"

    if (m := _BE_RE.search(title)) is not None:
        return f"BE {m.group(1)}"

    return None

# Best-effort locator patterns for deriving article/section/paragraph from a
# clause path such as ["Act", "Part IX", "S.26", "(1)"]. Matching is anchored so
# only whole, locator-shaped segments are interpreted; anything else is ignored
# and the caller may always pass explicit locators to override derivation.
_ARTICLE_RE = re.compile(r"^(?:art\.?|article)\s*([0-9]+[A-Za-z]*)$", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"^(?:s\.?|sec\.?|section)\s*([0-9]+[A-Za-z]*)$", re.IGNORECASE
)
_PARAGRAPH_RE = re.compile(r"^\(([0-9A-Za-z]+)\)$")

# The flattened-clause path emitted by the extraction adapter encodes each node
# as ``"<KIND>:<identifier>"`` (e.g. ``"SECTION:26"``, ``"SUBSECTION:2"``,
# ``"CLAUSE:a"``) rather than the human-written locator forms above. This pattern
# recognizes those segments so locators derive from the real extraction output,
# not only from hand-written paths. Only the known legal-hierarchy kinds are
# accepted, so a title segment that merely contains a colon is never mistaken
# for a locator.
_KIND_SEGMENT_RE = re.compile(
    r"^(ACT|PART|SECTION|SUBSECTION|CLAUSE)\s*:\s*(.+)$", re.IGNORECASE
)


class VerbatimQuote(BaseModel):
    """An exact, character-for-character slice of the canonical normalized buffer.

    Produced only by slicing stored source text between recorded character
    offsets — never regenerated by the LLM. ``char_offset_start`` and
    ``char_offset_end`` are absolute offsets into the document's normalized
    buffer (the same coordinate system used by :class:`Clause` and
    :class:`Citation`), and the model enforces that ``text`` is exactly the span
    those offsets describe: ``len(text) == char_offset_end - char_offset_start``.

    This is the object the verbatim-locking gate validates (R8.2) and that the
    Export Engine emits alongside each finding (R3.4, R11.3, R15.1).
    """

    model_config = {"frozen": True}

    text: str
    char_offset_start: int = Field(ge=0)
    char_offset_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _exact_slice_invariant(self) -> "VerbatimQuote":
        """The text must be exactly the span its offsets describe (R15.1)."""
        if self.char_offset_end < self.char_offset_start:
            raise ValueError(
                "char_offset_end must be >= char_offset_start "
                f"(got start={self.char_offset_start}, end={self.char_offset_end})"
            )
        span_width = self.char_offset_end - self.char_offset_start
        if len(self.text) != span_width:
            raise ValueError(
                "verbatim text length must equal the offset span width "
                f"(len(text)={len(self.text)}, span={span_width}); a verbatim "
                "quote must be an exact slice, never regenerated"
            )
        return self

    @property
    def word_count(self) -> int:
        """Number of whitespace-delimited words in the quote."""
        return len(self.text.split())

    def meets_min_words(self, minimum: int = MIN_VERBATIM_WORDS) -> bool:
        """Whether the quote satisfies the verbatim minimum-length rule (R3.4)."""
        return self.word_count >= minimum


def derive_locators(
    path: list[str],
) -> tuple[str | None, str | None, str | None]:
    """Best-effort ``(article, section, paragraph)`` from a clause path.

    Scans the path segments for locator-shaped tokens and returns the deepest
    match for each. Two segment shapes are recognized:

    * the human-written forms (``"Article 12"``, ``"S.26"``, ``"(1)"``), and
    * the flattened-extraction form ``"<KIND>:<identifier>"`` the extraction
      adapter emits (``"SECTION:26"``, ``"SUBSECTION:2"``, ``"CLAUSE:a"``).

    For the ``KIND:identifier`` form, ``SECTION`` populates the section and
    ``SUBSECTION``/``CLAUSE`` populate the paragraph (the bracketed sub-locator),
    so a clause flattened from a real document yields a populated
    section/paragraph instead of blanks. ``PART``/``ACT`` carry no
    article/section locator and are ignored (a Part is a grouping heading, not a
    citable article). Returns ``None`` for any locator that cannot be identified;
    the caller can always supply explicit values to
    :meth:`CitationEngine.build_citation` to override this derivation entirely.
    """
    article: str | None = None
    section: str | None = None
    paragraph: str | None = None
    for raw in path:
        segment = raw.strip()
        if (m := _KIND_SEGMENT_RE.match(segment)) is not None:
            kind = m.group(1).upper()
            identifier = m.group(2).strip().strip("()").strip()
            if not identifier:
                continue
            if kind == "SECTION":
                section = identifier
            elif kind in ("SUBSECTION", "CLAUSE"):
                paragraph = identifier
            # PART is a grouping heading and ACT is the document root; neither is
            # a citable article/section locator, so both are ignored.
            continue
        if (m := _ARTICLE_RE.match(segment)) is not None:
            article = m.group(1)
        elif (m := _SECTION_RE.match(segment)) is not None:
            section = m.group(1)
        elif (m := _PARAGRAPH_RE.match(segment)) is not None:
            paragraph = m.group(1)
    return article, section, paragraph


def slice_normalized_buffer(normalized_text: str, start: int, end: int) -> str:
    """Return ``normalized_text[start:end]`` after validating the span (R15.1).

    This is the single primitive behind verbatim extraction: a verbatim quote is
    always *this* slice of the canonical buffer and nothing else. Out-of-range or
    inverted spans raise rather than silently truncating.
    """
    if start < 0 or end < 0:
        raise ValueError(f"offsets must be non-negative (got start={start}, end={end})")
    if end < start:
        raise ValueError(
            f"end must be >= start (got start={start}, end={end})"
        )
    if end > len(normalized_text):
        raise ValueError(
            f"span end {end} exceeds normalized buffer length {len(normalized_text)}"
        )
    return normalized_text[start:end]


class CitationEngine:
    """Builds exact citations and verbatim quotes from stored source text.

    The engine is stateless: every output is derived deterministically from its
    inputs (a clause, a stored document, and offsets), so repeated calls on the
    same corpus yield identical citations and quotes across runs (R15.3).
    """

    def build_citation(
        self,
        clause: Clause,
        doc: StoredDocument,
        *,
        document_title: str,
        law_number: str | None = None,
        article: str | None = None,
        section: str | None = None,
        paragraph: str | None = None,
        page: int | None = None,
    ) -> Citation:
        """Build the exact :class:`Citation` for ``clause`` in ``doc`` (R3.4, R15.1).

        Character offsets, source URL, retrieval timestamp, SHA-256, and
        authority tier are read directly from ``clause`` and ``doc.provenance``
        so the citation cannot drift from the stored content. ``document_title``
        is supplied by the caller (the title lives on the
        :class:`StructuredDocument`, not on the content-addressed
        :class:`StoredDocument`). Article/section/paragraph default to a
        best-effort derivation from ``clause.path`` and may be overridden by
        passing them explicitly. ``law_number`` defaults to a conservative parse
        of ``document_title`` via :func:`parse_law_number` (``None`` when no
        recognizable reference is present — never fabricated); pass it explicitly
        to override. ``page`` defaults to the clause's own 1-based source page
        (threaded through extraction) so the export's "Location Reference" renders
        ``p.N``; pass it explicitly to override.
        """
        derived_article, derived_section, derived_paragraph = derive_locators(
            clause.path
        )
        return Citation(
            document_title=document_title,
            source_url=doc.provenance.source_url,
            retrieval_timestamp=doc.provenance.retrieval_timestamp,
            document_sha256=doc.sha256,
            law_number=(
                law_number if law_number is not None
                else parse_law_number(document_title)
            ),
            article=article if article is not None else derived_article,
            section=section if section is not None else derived_section,
            paragraph=paragraph if paragraph is not None else derived_paragraph,
            page=page if page is not None else clause.page,
            char_offset_start=clause.char_offset_start,
            char_offset_end=clause.char_offset_end,
            authority_tier=doc.provenance.authority_tier,
        )

    def build_citation_for_document(
        self,
        clause: Clause,
        doc: StoredDocument,
        structured: StructuredDocument,
        *,
        article: str | None = None,
        section: str | None = None,
        paragraph: str | None = None,
        page: int | None = None,
    ) -> Citation:
        """Convenience wrapper that takes the title from a :class:`StructuredDocument`.

        Use when both the content-addressed :class:`StoredDocument` (for
        provenance and authority tier) and the extraction-time
        :class:`StructuredDocument` (for the human-readable title) are on hand.
        ``page`` defaults to the clause's own source page when omitted.
        """
        return self.build_citation(
            clause,
            doc,
            document_title=structured.title,
            article=article,
            section=section,
            paragraph=paragraph,
            page=page,
        )

    def extract_verbatim(
        self, clause: Clause, span: tuple[int, int]
    ) -> VerbatimQuote:
        """Return the exact normalized-buffer slice for ``span`` within ``clause``.

        ``span`` is a ``(start, end)`` pair of absolute character offsets into
        the document's canonical normalized buffer — the same coordinate system
        as :attr:`Clause.char_offset_start`/:attr:`Clause.char_offset_end`. The
        span must fall within the clause's offsets; the returned text is sliced
        character-for-character from ``clause.text`` (itself an exact slice of
        the normalized buffer), so the quote is never LLM-regenerated
        (R3.4, R15.1).
        """
        start, end = span
        if start < 0 or end < 0:
            raise ValueError(
                f"offsets must be non-negative (got start={start}, end={end})"
            )
        if end < start:
            raise ValueError(f"end must be >= start (got start={start}, end={end})")
        if start < clause.char_offset_start or end > clause.char_offset_end:
            raise ValueError(
                f"span ({start}, {end}) must fall within the clause offsets "
                f"({clause.char_offset_start}, {clause.char_offset_end})"
            )
        rel_start = start - clause.char_offset_start
        rel_end = end - clause.char_offset_start
        if rel_end > len(clause.text):
            raise ValueError(
                f"span ({start}, {end}) exceeds the clause's stored text "
                f"(length {len(clause.text)})"
            )
        return VerbatimQuote(
            text=clause.text[rel_start:rel_end],
            char_offset_start=start,
            char_offset_end=end,
        )

    def extract_clause_verbatim(self, clause: Clause) -> VerbatimQuote:
        """Return the whole clause as a :class:`VerbatimQuote` (its full span)."""
        return self.extract_verbatim(
            clause, (clause.char_offset_start, clause.char_offset_end)
        )

    def extract_verbatim_from_buffer(
        self, normalized_text: str, span: tuple[int, int]
    ) -> VerbatimQuote:
        """Slice a verbatim quote straight from a full normalized buffer (R15.1).

        Used when a quote is located against the document's canonical buffer
        rather than a single pre-sliced clause (e.g. a span that the classifier
        reported in document coordinates).
        """
        start, end = span
        text = slice_normalized_buffer(normalized_text, start, end)
        return VerbatimQuote(
            text=text, char_offset_start=start, char_offset_end=end
        )
