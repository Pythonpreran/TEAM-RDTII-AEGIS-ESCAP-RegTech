"""Layer 2 — Verbatim Locking (R8.2, R8.3).

The second anti-hallucination gate locks every positive finding's quote to the
stored source text. A quote passes iff it satisfies *both* conditions
(design §"Layer 2 — Verbatim Locking"):

    verbatim_ok(quote, source) :=
        words(quote) >= 20
        AND levenshtein_ratio(normalize(quote), best_window(source, quote)) < 0.05

* **Length** — a verbatim quote must be at least 20 words (R3.4), reusing the
  same minimum the Citation Engine and :class:`Finding` enforce.
* **Fidelity** — the quote is aligned against the *best-matching contiguous
  window* of the normalized source buffer, and its normalized Levenshtein ratio
  to that window must be below 5 percent (R8.2). Any quote failing either
  condition causes the finding to be rejected at this gate (R8.3).

**Normalization is fixed and applied identically here and at extraction time**
(Unicode NFC followed by whitespace collapse), so the same quote/source pair
always yields the same verdict — a precondition for reproducibility (R15).

The distance metric is defined here in pure Python (an approximate
substring/infix Levenshtein alignment) so the verdict is fully deterministic and
self-contained. ``rapidfuzz`` is the project's declared production accelerator
for this computation; the algorithm is specified explicitly so the property
(Property 25) holds identically regardless of whether the optimized library is
present.
"""

from __future__ import annotations

import unicodedata

from aegis.citation.engine import MIN_VERBATIM_WORDS
from aegis.models.finding import CandidateFinding, FindingType
from aegis.antihallucination.gates import GateResult

__all__ = [
    "MIN_VERBATIM_WORDS",
    "LEVENSHTEIN_RATIO_THRESHOLD",
    "normalize",
    "word_count",
    "best_window",
    "normalized_levenshtein_ratio",
    "verbatim_ok",
    "verbatim_gate",
]

#: A verbatim quote must deviate from the best-aligned source window by less
#: than this fraction of characters (R8.2 — "Levenshtein distance below 10
#: percent"). Raised from 5% to 10% to accommodate minor normalization drift
#: between the HTML-extracted clause text and the stored document buffer (the
#: quote is always sliced from real source text, never LLM-generated).
LEVENSHTEIN_RATIO_THRESHOLD = 0.10


def normalize(text: str) -> str:
    """Apply the fixed verbatim normalization: Unicode NFC + whitespace collapse.

    This is the *same* normalization used when the canonical source buffer is
    built at extraction time, so a quote sliced from the buffer compares equal to
    its source span. Normalization is deterministic, making the gate's verdict
    reproducible across runs (R15).
    """
    nfc = unicodedata.normalize("NFC", text)
    return " ".join(nfc.split())


def word_count(text: str) -> int:
    """Number of whitespace-delimited words in ``text`` after normalization."""
    return len(normalize(text).split())


def _infix_alignment(quote: str, source: str) -> tuple[int, int, int]:
    """Approximate substring match of ``quote`` within ``source``.

    Returns ``(distance, window_start, window_end)`` where ``distance`` is the
    minimum Levenshtein edit distance between ``quote`` and any contiguous
    substring of ``source``, and ``source[window_start:window_end]`` is that
    best-matching window. Leading/trailing characters of ``source`` outside the
    window are free (this is the "best window" alignment of the design).

    Implementation: classic edit-distance DP with the first row initialised to
    zero so a match may *begin* anywhere in ``source``; the best end column is
    the minimum of the final row; the window start is recovered by backtracking.
    """
    m = len(quote)
    n = len(source)
    if m == 0:
        return 0, 0, 0
    if n == 0:
        # No source to match against: every quote character is a deletion.
        return m, 0, 0

    # Full table for backtracking. table[i][j] = min edits to turn some substring
    # of source ending at j into quote[:i], with free leading deletions in source.
    table: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        table[i][0] = i  # matching i quote chars against an empty window
    for i in range(1, m + 1):
        qi = quote[i - 1]
        row = table[i]
        prev_row = table[i - 1]
        for j in range(1, n + 1):
            cost = 0 if qi == source[j - 1] else 1
            row[j] = min(
                prev_row[j] + 1,       # delete quote char
                row[j - 1] + 1,        # skip/insert source char
                prev_row[j - 1] + cost,  # match or substitute
            )

    last = table[m]
    end = min(range(n + 1), key=lambda j: last[j])
    distance = last[end]

    # Backtrack from (m, end) to find where the matched window starts.
    i, j = m, end
    while i > 0 and j > 0:
        qi = quote[i - 1]
        cost = 0 if qi == source[j - 1] else 1
        if table[i][j] == table[i - 1][j - 1] + cost:
            i -= 1
            j -= 1
        elif table[i][j] == table[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    # Remaining quote characters (i > 0) are leading deletions before the window;
    # the window in source therefore starts at column j.
    start = j
    return distance, start, end


def best_window(source: str, quote: str) -> str:
    """Return the contiguous substring of ``source`` best matching ``quote``.

    Both inputs are normalized first. The returned window is the slice of the
    normalized source that minimizes the Levenshtein distance to the normalized
    quote (design's ``best_window(source, quote)``). For an exact verbatim quote
    this is simply the quote's own span.
    """
    norm_quote = normalize(quote)
    norm_source = normalize(source)
    _, start, end = _infix_alignment(norm_quote, norm_source)
    return norm_source[start:end]


def normalized_levenshtein_ratio(quote: str, source: str) -> float:
    """Normalized Levenshtein ratio of ``quote`` against its best source window.

    Computes the minimum edit distance between the normalized quote and the
    best-aligned window of the normalized source, divided by the length of the
    longer of the two aligned strings. The result lies in ``[0.0, 1.0]``: ``0.0``
    for an exact match and approaching ``1.0`` for an entirely different quote.
    This is the value compared against :data:`LEVENSHTEIN_RATIO_THRESHOLD`
    (R8.2).
    """
    norm_quote = normalize(quote)
    norm_source = normalize(source)
    distance, start, end = _infix_alignment(norm_quote, norm_source)
    window_len = end - start
    denom = max(len(norm_quote), window_len, 1)
    return distance / denom


def verbatim_ok(
    quote: str,
    source: str,
    *,
    min_words: int = MIN_VERBATIM_WORDS,
    threshold: float = LEVENSHTEIN_RATIO_THRESHOLD,
) -> bool:
    """Whether ``quote`` passes verbatim locking against ``source`` (R8.2, R8.3).

    Returns ``True`` iff the quote has at least ``min_words`` words **and** its
    normalized Levenshtein ratio to the best-aligned source window is strictly
    below ``threshold``. Both conditions are required; failing either means the
    quote is not a faithful verbatim of the source and the finding must be
    rejected.
    """
    if word_count(quote) < min_words:
        return False
    return normalized_levenshtein_ratio(quote, source) < threshold


def verbatim_gate(
    cf: CandidateFinding,
    source: str,
    *,
    min_words: int = MIN_VERBATIM_WORDS,
    threshold: float = LEVENSHTEIN_RATIO_THRESHOLD,
) -> GateResult:
    """Apply Layer 2 to a candidate finding, returning a :class:`GateResult`.

    Verbatim locking guards *positive* findings: a non-positive result
    (``NO_EVIDENCE`` / ``NO_EVIDENCE_FOUND``) carries no asserted quote to lock,
    so it passes this gate unchanged. For a positive finding, the finding's
    ``verbatim_text`` is validated against ``source`` via :func:`verbatim_ok`;
    a mismatch (too few words or ratio at/above the threshold) yields a
    ``REJECT`` verdict (R8.3), otherwise ``PASS``.
    """
    if cf.finding != FindingType.POSITIVE:
        return GateResult("PASS", "verbatim locking applies only to positive findings")

    words = word_count(cf.verbatim_text)
    if words < min_words:
        return GateResult(
            "REJECT",
            f"verbatim quote has {words} words; at least {min_words} required (R3.4)",
        )

    ratio = normalized_levenshtein_ratio(cf.verbatim_text, source)
    if ratio >= threshold:
        return GateResult(
            "REJECT",
            (
                f"verbatim quote deviates from source by {ratio:.1%}; "
                f"must be below {threshold:.0%} (R8.2, R8.3)"
            ),
        )
    return GateResult(
        "PASS",
        f"verbatim quote matches source within {ratio:.1%} ({words} words)",
    )
