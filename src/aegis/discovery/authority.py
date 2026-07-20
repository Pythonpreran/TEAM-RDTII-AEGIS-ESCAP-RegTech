"""Authority-tier classification from domain, structure, and title signals (R1.7).

When the Discovery Agent stores a candidate document it must classify the
source into one of three authority tiers (design.md §"Authority classification
(R1.7)"):

> Signals = domain (``.gov`` → higher), title tokens ("Act"/"Regulation"/
> "Guideline"), document structure.

- **Tier 1** — statute / primary legislation (Acts, Constitutions).
- **Tier 2** — regulation / secondary legislation (regulations, rules, orders,
  notifications), and authoritative-but-unnamed instruments from an official
  government source.
- **Tier 3** — guideline / commentary, non-binding (guidelines, advisories,
  circulars, FAQs) and material from non-official sources.

Classification rule
--------------------
:func:`classify_authority_tier` resolves the three signal sources with a clear,
deterministic precedence:

1. **Title instrument tokens are the most specific signal.** A document's title
   names its instrument type. When several tokens appear, the most-derivative
   instrument wins (guideline > regulation > statute) because a subsidiary
   instrument names its parent — "Guidelines on the X Act" is a *guideline*
   (Tier 3) and "Regulations under the Y Act" is a *regulation* (Tier 2). This
   is implemented by taking the *highest tier number* (least authoritative)
   among the tiers whose tokens are present.
2. **Tier 1 is asserted only by an explicit primary-legislation title token.**
   We never up-rank a document to primary legislation from domain or structure
   alone; doing so would over-claim authority.
3. **With no recognized title token, fall back to domain + structure.** An
   official government domain *or* a formal legal hierarchy (Act/Part/Section)
   indicates a binding-but-unnamed instrument → Tier 2; anything else is
   treated as non-binding commentary → Tier 3.

Correctness invariant (design Property 4)
-----------------------------------------
The result is always a member of :class:`AuthorityTier` (``{1, 2, 3}``), and a
document exhibiting only Tier-3 signals (a non-binding guideline/commentary
title token, a non-official domain, no legal hierarchy) is **never** classified
as Tier 1 — Tier 1 requires a primary-legislation token, which is not a Tier-3
signal.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlparse

from aegis.models.enums import AuthorityTier, NodeKind

__all__ = [
    "classify_authority_tier",
    "TIER_1_TITLE_TOKENS",
    "TIER_2_TITLE_TOKENS",
    "TIER_3_TITLE_TOKENS",
]


# --------------------------------------------------------------------------- #
# Title instrument tokens (R1.7)
# --------------------------------------------------------------------------- #
#
# Each token is matched on word boundaries (case-insensitively) so that, e.g.,
# "act" matches "Personal Data Protection Act" but never "enactment" or
# "contact". A handful of common Portuguese tokens are included because the
# prototype crawls the Brazil Planalto portal (R1.2).

TIER_1_TITLE_TOKENS: tuple[str, ...] = (
    "act",
    "acts",
    "constitution",
    "statute",
    "lei",  # PT: law (primary legislation)
    "leis",
    "constituicao",
    "constituição",
)

TIER_2_TITLE_TOKENS: tuple[str, ...] = (
    "regulation",
    "regulations",
    "rule",
    "rules",
    "order",
    "orders",
    "notification",
    "notifications",
    "by-law",
    "by-laws",
    "bylaw",
    "bylaws",
    "ordinance",
    "ordinances",
    "directive",
    "directives",
    "decree",
    "decreto",  # PT: decree (secondary legislation)
    "portaria",  # PT: ministerial ordinance
)

TIER_3_TITLE_TOKENS: tuple[str, ...] = (
    "guideline",
    "guidelines",
    "guidance",
    "advisory",
    "advisories",
    "circular",
    "circulars",
    "commentary",
    "faq",
    "faqs",
    "handbook",
    "manual",
    "explanatory",
    "bulletin",
    "note",
    "notes",
)

# Tier number → its title tokens, ordered Tier 1 → Tier 3.
_TIER_TOKENS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (1, TIER_1_TITLE_TOKENS),
    (2, TIER_2_TITLE_TOKENS),
    (3, TIER_3_TITLE_TOKENS),
)


# --------------------------------------------------------------------------- #
# Domain signal (R1.7)
# --------------------------------------------------------------------------- #
#
# Substrings that mark an official government host (covers ``.gov``, ``.gov.sg``,
# ``.gov.in``, ``.gov.br``, Thai/Kenyan ``.go.th``/``.go.ke``, Spanish/PT
# ``.gob.``, and the Indian NIC eGazette host).
_OFFICIAL_HOST_SUBSTRINGS: tuple[str, ...] = (
    ".gov",
    ".go.",
    ".gob.",
    ".nic.in",
)

# Official legislative portals from the registry (R1.2) that do not match the
# generic government-host substrings above (Kenya Law is a ``.org``; ETDA is a
# Thai ``.or.th`` organisation host).
_KNOWN_OFFICIAL_HOSTS: frozenset[str] = frozenset(
    {
        "kenyalaw.org",
        "etda.or.th",
    }
)

# Node kinds whose presence signals a formal legal hierarchy (binding
# legislation) rather than a flat commentary document.
_HIERARCHY_KINDS: frozenset[str] = frozenset(
    {NodeKind.ACT.value, NodeKind.PART.value, NodeKind.SECTION.value}
)


def _title_tier(title: str) -> AuthorityTier | None:
    """Return the tier implied by ``title`` tokens, or ``None`` if none match.

    When tokens for several tiers appear, the least-authoritative (highest tier
    number) wins, so "Guidelines on the X Act" resolves to Tier 3 (R1.7).
    """
    lowered = title.casefold()
    present: set[int] = set()
    for tier_value, tokens in _TIER_TOKENS:
        if any(_token_in(lowered, token) for token in tokens):
            present.add(tier_value)
    if not present:
        return None
    return AuthorityTier(max(present))


def _token_in(text: str, token: str) -> bool:
    """Whole-word, case-insensitive membership test for ``token`` in ``text``."""
    return re.search(rf"\b{re.escape(token.casefold())}\b", text) is not None


def _is_official_government_domain(source_url: str) -> bool:
    """True if ``source_url``'s host is an official government/legislative host."""
    host = (urlparse(source_url).hostname or "").casefold()
    if not host:
        return False
    if any(marker in host for marker in _OFFICIAL_HOST_SUBSTRINGS):
        return True
    return any(
        host == known or host.endswith(f".{known}")
        for known in _KNOWN_OFFICIAL_HOSTS
    )


def _has_legal_hierarchy(structure: Iterable[NodeKind | str] | None) -> bool:
    """True if ``structure`` contains a formal legal-hierarchy node kind."""
    if structure is None:
        return False
    for kind in structure:
        value = kind.value if isinstance(kind, NodeKind) else str(kind)
        if value.upper() in _HIERARCHY_KINDS:
            return True
    return False


def classify_authority_tier(
    *,
    source_url: str,
    title: str,
    structure: Iterable[NodeKind | str] | None = None,
) -> AuthorityTier:
    """Classify a document into Authority Tier 1, 2, or 3 (R1.7).

    Combines the three signal sources described in the module docstring:

    - ``source_url`` — the domain signal (``.gov`` and known legislative portals
      are official/authoritative).
    - ``title`` — instrument-type tokens (the most specific signal).
    - ``structure`` — optional legal-hierarchy node kinds (Act/Part/Section
      indicate binding legislation).

    The return value is always a member of :class:`AuthorityTier`. A document
    whose only signals are Tier-3 (guideline/commentary title token, non-official
    domain, no legal hierarchy) is never classified as Tier 1 (design Property
    4): Tier 1 is asserted only by an explicit primary-legislation title token.
    """
    title_tier = _title_tier(title)
    if title_tier is not None:
        return title_tier

    # No instrument token in the title: rely on domain + structure to separate a
    # binding-but-unnamed instrument (Tier 2) from non-binding commentary
    # (Tier 3). Tier 1 is intentionally unreachable without a title token.
    if _is_official_government_domain(source_url) or _has_legal_hierarchy(structure):
        return AuthorityTier.TIER_2
    return AuthorityTier.TIER_3
