"""Citation Engine.

Builds the exact citation for every finding (document title, article, section,
character offsets, source URL, authority tier) and assembles the verbatim quote
as an exact slice of the normalized source buffer between recorded offsets,
never LLM-regenerated. (Requirements 3.4, 11.3, 15.1)
"""

from aegis.citation.engine import (
    MIN_VERBATIM_WORDS,
    CitationEngine,
    VerbatimQuote,
    derive_locators,
    parse_law_number,
    slice_normalized_buffer,
)

__all__ = [
    "CitationEngine",
    "VerbatimQuote",
    "MIN_VERBATIM_WORDS",
    "derive_locators",
    "parse_law_number",
    "slice_normalized_buffer",
]
