"""Property test for character-offset fidelity.

Feature: rdtii-aegis, Property 7

Property 7: Character offsets are faithful to the source.
*For any* extracted clause, ``normalized_text[char_offset_start:char_offset_end]``
equals the clause text exactly, and ``0 <= start <= end <= len(normalized_text)``.

**Validates: Requirements 2.6**

The three already-implemented extractor entry points -- the HTML legal-structure
parser (``extract_html``), the Docling native-PDF parser (``extract_native_pdf``),
and the Surya scanned-PDF parser (``extract_scanned_pdf``) -- all funnel their
ordered segments through the shared hierarchy assembly, which sets every node's
``text`` to an exact slice of a single canonical ``normalized_text`` buffer.

This test drives all three real extractors with arbitrary, structurally diverse
legal documents (multilingual text, every hierarchy level, and irregular source
whitespace) and asserts the offset-fidelity invariant on *every* node of the
emitted tree -- the ACT root and every Part/Section/Subsection/Clause descendant.
The Docling and Surya heavy dependencies are replaced by injected fakes that feed
the generated segments verbatim, so the assembly + offset code path is exercised
exactly as in production.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.extraction import (
    ExtractionResult,
    OcrPage,
    Segment,
    extract_html,
    extract_native_pdf,
    extract_scanned_pdf,
)
from aegis.extraction.native_pdf_extractor import PdfBlocks
from aegis.models.document import StructuredNode

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 200

# Supported languages the Extraction Engine tags nodes with (R14.1). Each maps
# to an alphabet so generated text resembles real multilingual legal prose while
# deliberately excluding HTML-significant characters (``<``, ``>``, ``&``) so the
# *same* generated text can also be embedded in HTML markup without distortion.
_ALPHABETS: dict[str, str] = {
    "en": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "pt": "abcdefghijklmnopqrstuvwxyzáàâãéêíóôõúçÁÉÍÓÚ",
    "th": "กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ",
    "hi": "अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह",
}

_ROMAN = st.sampled_from(["I", "II", "III", "IV", "V", "IX", "X", "XI", "XIV"])
_CLAUSE_LETTER = st.sampled_from(["a", "b", "c", "d", "e", "i", "ii", "iii", "iv"])


def _words(alphabet: str) -> st.SearchStrategy[str]:
    """A short run of space-separated words drawn from ``alphabet``."""
    word = st.text(alphabet=alphabet, min_size=1, max_size=8)
    return st.lists(word, min_size=1, max_size=5).map(" ".join)


@st.composite
def _legal_line(draw: st.DrawFn, alphabet: str) -> str:
    """Generate one source line at a random legal-hierarchy level.

    Lines cover every level the classifier recognizes (Part, Section in both the
    ``Section N`` and ``N.`` forms, Subsection, Clause) plus plain paragraphs, and
    are wrapped in irregular leading/inner/trailing whitespace so the offset
    invariant is tested against text that must be normalized before slicing.
    """
    body = draw(_words(alphabet))
    kind = draw(
        st.sampled_from(
            ["part", "section_word", "section_dot", "subsection", "clause", "plain"]
        )
    )
    if kind == "part":
        core = f"PART {draw(_ROMAN)} {body}"
    elif kind == "section_word":
        core = f"Section {draw(st.integers(1, 299))} {body}"
    elif kind == "section_dot":
        core = f"{draw(st.integers(1, 299))}. {body}"
    elif kind == "subsection":
        core = f"({draw(st.integers(1, 30))}) {body}"
    elif kind == "clause":
        core = f"({draw(_CLAUSE_LETTER)}) {body}"
    else:
        core = body

    lead = " " * draw(st.integers(0, 3))
    trail = " " * draw(st.integers(0, 3))
    # Occasionally inject a double space to exercise whitespace collapsing.
    if draw(st.booleans()):
        core = core.replace(" ", "  ", 1)
    return f"{lead}{core}{trail}"


@st.composite
def _document(draw: st.DrawFn) -> tuple[str, str | None, list[str]]:
    """Generate a language, an optional title, and a list of source lines."""
    language = draw(st.sampled_from(sorted(_ALPHABETS)))
    alphabet = _ALPHABETS[language]
    lines = draw(st.lists(_legal_line(alphabet), min_size=0, max_size=12))
    title = draw(st.none() | _words(alphabet))
    return language, title, lines


def _is_heading(line: str) -> bool:
    """Heading-like lines (Part/Section) carry a structural header label."""
    stripped = line.strip().upper()
    return stripped.startswith("PART ") or stripped.startswith("SECTION ")


def _build_html(language: str, title: str | None, lines: list[str]) -> ExtractionResult:
    """Embed the generated lines in HTML markup and run the HTML extractor."""
    parts = ["<html>", "<head>"]
    if title is not None:
        parts.append(f"<title>{title}</title>")
    parts.append("</head><body>")
    for line in lines:
        tag = "h2" if _is_heading(line) else "p"
        parts.append(f"<{tag}>{line}</{tag}>")
    parts.append("</body></html>")
    return extract_html("".join(parts), language=language)


def _build_native_pdf(
    language: str, title: str | None, lines: list[str]
) -> ExtractionResult:
    """Feed the generated lines through the native-PDF path via a fake Docling."""
    segments = [
        Segment(text=line, label="section_header" if _is_heading(line) else "text")
        for line in lines
        if line.strip()
    ]
    blocks = PdfBlocks(title=title, segments=segments)
    return extract_native_pdf(
        b"%PDF-1.7 fake", language=language, block_extractor=lambda _b: blocks
    )


def _build_scanned_pdf(
    language: str, title: str | None, lines: list[str]
) -> ExtractionResult:
    """Feed the generated lines through the scanned path via a fake OCR engine."""
    # Distribute the lines across one to three OCR pages in order.
    page_count = 1 + (len(lines) // 5)
    pages: list[OcrPage] = []
    for page_index in range(page_count):
        chunk = lines[page_index::page_count]
        pages.append(OcrPage(page_number=page_index, text="\n".join(chunk)))

    def _ocr(_pdf: bytes, _lang: str) -> Sequence[OcrPage]:
        return pages

    return extract_scanned_pdf(
        b"%PDF-1.7 fake",
        language=language,
        title=title,
        ocr_engine=_ocr,
        corrector=lambda text: text,  # identity: OCR text is already faithful
    )


_BUILDERS = {
    "html": _build_html,
    "native_pdf": _build_native_pdf,
    "scanned_pdf": _build_scanned_pdf,
}


def _iter_nodes(nodes: Sequence[StructuredNode]) -> Iterator[StructuredNode]:
    """Yield every node in the structure tree in pre-order."""
    for node in nodes:
        yield node
        yield from _iter_nodes(node.children)


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES, deadline=None)
@given(case=_document(), fmt=st.sampled_from(sorted(_BUILDERS)))
def test_character_offsets_are_faithful_to_the_source(
    case: tuple[str, str | None, list[str]], fmt: str
) -> None:
    """Every node's text is the exact buffer slice between its offsets.

    Feature: rdtii-aegis, Property 7
    **Validates: Requirements 2.6**
    """
    language, title, lines = case
    result = _BUILDERS[fmt](language, title, lines)

    buffer = result.normalized_text
    nodes = list(_iter_nodes(result.structure))

    # The assembly always emits the single ACT root, even for an empty document.
    assert nodes, "extraction must emit at least the ACT root node"

    for node in nodes:
        start, end = node.char_offset_start, node.char_offset_end
        # Bounds: 0 <= start <= end <= len(normalized_text).
        assert 0 <= start <= end <= len(buffer), (
            f"offsets out of bounds for {node.kind} {node.identifier!r}: "
            f"start={start}, end={end}, len={len(buffer)}"
        )
        # Fidelity: the recorded slice reproduces the node text character-for-char.
        assert buffer[start:end] == node.text, (
            f"slice mismatch for {node.kind} {node.identifier!r}"
        )
