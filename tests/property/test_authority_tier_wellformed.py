"""Property test for authority-tier classification well-formedness.

Feature: rdtii-aegis, Property 4

Property 4: Authority tier classification is well-formed.
*For any* stored document, authority-tier classification returns a value in
{TIER_1, TIER_2, TIER_3}, and a document exhibiting only Tier-3 signals
(non-binding guideline/commentary) is never classified as Tier 1.

**Validates: Requirements 1.7**

The two clauses of the property are exercised directly against the
already-implemented :func:`classify_authority_tier` (defined in
``aegis.discovery.authority`` and re-exported from ``aegis.discovery``):

1. **Totality / well-formedness** -- for *arbitrary* ``source_url``, ``title``,
   and ``structure`` (including adversarial junk text and mixed instrument
   tokens), the result is always a member of :class:`AuthorityTier`.
2. **Tier-3 signals never up-rank to Tier 1** -- a document whose signals are
   purely non-binding (a guideline/commentary title token *or* no recognized
   instrument token at all, served from a non-official domain, with no
   Act/Part/Section legal hierarchy) is never classified as Tier 1. For such a
   document the well-formed answer is Tier 3, which is asserted as a
   strengthening of the invariant.
"""

from __future__ import annotations

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from aegis.discovery import classify_authority_tier
from aegis.discovery.authority import (
    TIER_1_TITLE_TOKENS,
    TIER_2_TITLE_TOKENS,
    TIER_3_TITLE_TOKENS,
)
from aegis.models import AuthorityTier, NodeKind

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Every member of the enum -- the only well-formed classification outputs.
_ALL_TIERS = frozenset(AuthorityTier)

# Every recognized instrument token across all tiers, used to build adversarial
# titles that mix signals from several tiers at once.
_ALL_TOKENS: tuple[str, ...] = (
    TIER_1_TITLE_TOKENS + TIER_2_TITLE_TOKENS + TIER_3_TITLE_TOKENS
)

# Filler words that are deliberately *not* whole-word instrument tokens, so a
# title built only from these (plus an optional Tier-3 token) carries no Tier-1
# or Tier-2 signal. Verified against every token tuple above by the guard test
# ``test_safe_words_contain_no_instrument_tokens``.
_SAFE_WORDS: tuple[str, ...] = (
    "on",
    "the",
    "of",
    "for",
    "concerning",
    "data",
    "protection",
    "electronic",
    "digital",
    "trade",
    "framework",
    "policy",
    "key",
    "concepts",
    "general",
    "national",
    "personal",
    "transactions",
    "privacy",
    "information",
)

# TLDs that can never form an official-government / known-legislative host when
# combined with a single DNS label (no ".gov", ".go.", ".gob.", ".nic.in", and
# not "kenyalaw.org" / "etda.or.th").
_NON_OFFICIAL_TLDS: tuple[str, ...] = (
    "com",
    "net",
    "io",
    "info",
    "blog",
    "co",
    "app",
    "dev",
)

# Node kinds that do NOT constitute a formal legal hierarchy (the hierarchy
# signal is Act/Part/Section only -- see ``authority._HIERARCHY_KINDS``).
_NON_HIERARCHY_KINDS: tuple[NodeKind, ...] = (NodeKind.SUBSECTION, NodeKind.CLAUSE)


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #

_dns_labels = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=12)


@st.composite
def _non_official_urls(draw: st.DrawFn) -> str:
    """A URL whose host is provably neither government nor a known legal portal."""
    scheme = draw(st.sampled_from(("http", "https")))
    label = draw(_dns_labels)
    tld = draw(st.sampled_from(_NON_OFFICIAL_TLDS))
    path = draw(st.text(alphabet="abcdefghijklmnopqrstuvwxyz/-", max_size=20))
    host = f"{label}.{tld}"
    # Belt-and-suspenders: guarantee the constructed host trips no official
    # marker, independent of the reasoning that single-label hosts cannot.
    assume(".gov" not in host)
    assume(".go." not in host)
    assume(".gob." not in host)
    assume(".nic.in" not in host)
    assume(host not in {"kenyalaw.org", "etda.or.th"})
    return f"{scheme}://{host}/{path}"


def _any_urls() -> st.SearchStrategy[str]:
    """Arbitrary URL-ish inputs: official portals, junk text, and random hosts."""
    official = st.sampled_from(
        (
            "https://sso.agc.gov.sg/Act/PDPA2012",
            "https://www.meity.gov.in/content",
            "https://www.egazette.nic.in/notice/1",
            "https://www.kenyalaw.org/lex/index.xql",
            "https://www.etda.or.th/th/regulation",
            "https://www.planalto.gov.br/lei",
        )
    )
    return st.one_of(_non_official_urls(), official, st.text(max_size=40))


def _any_titles() -> st.SearchStrategy[str]:
    """Arbitrary titles mixing recognized tokens, safe filler, and junk text."""
    fragment = st.one_of(
        st.sampled_from(_ALL_TOKENS),
        st.sampled_from(_SAFE_WORDS),
        st.text(max_size=6),
    )
    return st.lists(fragment, max_size=8).map(" ".join)


def _any_structures() -> st.SearchStrategy[list | None]:
    """Arbitrary structure signals: absent, node kinds, or junk strings."""
    return st.one_of(
        st.none(),
        st.lists(st.sampled_from(list(NodeKind)), max_size=5),
        st.lists(st.text(max_size=5), max_size=5),
    )


@st.composite
def _tier3_only_titles(draw: st.DrawFn) -> str:
    """A title carrying only non-binding signals (a Tier-3 token, or no token).

    Built from safe filler words with an optional guideline/commentary token, so
    the title can never contain a Tier-1 or Tier-2 instrument token.
    """
    prefix = draw(st.lists(st.sampled_from(_SAFE_WORDS), max_size=4))
    suffix = draw(st.lists(st.sampled_from(_SAFE_WORDS), max_size=4))
    token = draw(st.one_of(st.none(), st.sampled_from(TIER_3_TITLE_TOKENS)))
    words = [*prefix, *([token] if token is not None else []), *suffix]
    return " ".join(words)


def _non_hierarchy_structures() -> st.SearchStrategy[list | None]:
    """Structure signals lacking any Act/Part/Section legal-hierarchy node."""
    return st.one_of(
        st.none(),
        st.lists(st.sampled_from(_NON_HIERARCHY_KINDS), max_size=4),
    )


# --------------------------------------------------------------------------- #
# Guard: the filler vocabulary really is token-free
# --------------------------------------------------------------------------- #


def test_safe_words_contain_no_instrument_tokens() -> None:
    """The Tier-3 title builder cannot smuggle in a Tier-1/Tier-2 signal.

    Feature: rdtii-aegis, Property 4
    **Validates: Requirements 1.7**
    """
    binding_tokens = {t.casefold() for t in TIER_1_TITLE_TOKENS + TIER_2_TITLE_TOKENS}
    assert not ({w.casefold() for w in _SAFE_WORDS} & binding_tokens)


# --------------------------------------------------------------------------- #
# Clause 1: classification is total and well-formed
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(source_url=_any_urls(), title=_any_titles(), structure=_any_structures())
def test_classification_is_always_a_valid_tier(
    source_url: str, title: str, structure: list | None
) -> None:
    """For arbitrary inputs the result is a member of AuthorityTier.

    Feature: rdtii-aegis, Property 4
    **Validates: Requirements 1.7**
    """
    tier = classify_authority_tier(
        source_url=source_url, title=title, structure=structure
    )

    assert isinstance(tier, AuthorityTier)
    assert tier in _ALL_TIERS
    assert tier.value in {1, 2, 3}


# --------------------------------------------------------------------------- #
# Clause 2: Tier-3-only signals are never up-ranked to Tier 1
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    source_url=_non_official_urls(),
    title=_tier3_only_titles(),
    structure=_non_hierarchy_structures(),
)
def test_tier3_only_signals_are_never_classified_tier_1(
    source_url: str, title: str, structure: list | None
) -> None:
    """A purely non-binding document is never Tier 1 (it resolves to Tier 3).

    Feature: rdtii-aegis, Property 4
    **Validates: Requirements 1.7**
    """
    tier = classify_authority_tier(
        source_url=source_url, title=title, structure=structure
    )

    # The core invariant: only non-binding signals must never assert primary
    # legislation.
    assert tier is not AuthorityTier.TIER_1
    # Strengthening: with no official-domain and no legal-hierarchy signal, the
    # well-formed classification of non-binding material is Tier 3.
    assert tier is AuthorityTier.TIER_3
