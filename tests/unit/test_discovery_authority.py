"""Unit tests for authority-tier classification (task 3.4, R1.7).

Covers the Discovery Agent's classification of a candidate document into
Authority Tier 1/2/3 from domain, title, and document-structure signals
(design.md §"Authority classification (R1.7)"). These examples pin the signal
precedence and the design Property-4 invariant: the result is always a valid
tier and Tier-3-only signals never yield Tier 1.
"""

from __future__ import annotations

from aegis.discovery import classify_authority_tier
from aegis.models import AuthorityTier, NodeKind


# --------------------------------------------------------------------------- #
# Title instrument tokens are the most specific signal (R1.7)
# --------------------------------------------------------------------------- #


def test_primary_legislation_title_is_tier_1() -> None:
    tier = classify_authority_tier(
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        title="Personal Data Protection Act 2012",
    )
    assert tier is AuthorityTier.TIER_1


def test_constitution_title_is_tier_1() -> None:
    tier = classify_authority_tier(
        source_url="https://www.kenyalaw.org/lex/actview.xql",
        title="Constitution of Kenya",
    )
    assert tier is AuthorityTier.TIER_1


def test_regulation_title_is_tier_2() -> None:
    tier = classify_authority_tier(
        source_url="https://sso.agc.gov.sg/SL/PDPR2021",
        title="Personal Data Protection Regulations 2021",
    )
    assert tier is AuthorityTier.TIER_2


def test_guideline_title_is_tier_3() -> None:
    tier = classify_authority_tier(
        source_url="https://www.pdpc.gov.sg/guidelines",
        title="Advisory Guidelines on Key Concepts in the PDPA",
    )
    assert tier is AuthorityTier.TIER_3


def test_subsidiary_instrument_token_wins_over_act_token() -> None:
    # "Guidelines ... Act" names a guideline about an Act → Tier 3, not Tier 1.
    assert (
        classify_authority_tier(
            source_url="https://www.imda.gov.sg/x",
            title="Guidelines on the Electronic Transactions Act",
        )
        is AuthorityTier.TIER_3
    )
    # "Regulations under the X Act" is secondary legislation → Tier 2.
    assert (
        classify_authority_tier(
            source_url="https://www.imda.gov.sg/y",
            title="Regulations under the Electronic Transactions Act",
        )
        is AuthorityTier.TIER_2
    )


def test_token_matching_is_word_bounded() -> None:
    # "enactment" contains "act" but must not be treated as a primary-leg token.
    tier = classify_authority_tier(
        source_url="https://example.org/page",
        title="Notes on the enactment process",
    )
    # Falls through to domain/structure: non-official, no hierarchy → Tier 3.
    assert tier is AuthorityTier.TIER_3


# --------------------------------------------------------------------------- #
# Domain + structure fallback when no title token is present (R1.7)
# --------------------------------------------------------------------------- #


def test_official_domain_without_title_token_is_tier_2() -> None:
    tier = classify_authority_tier(
        source_url="https://www.egazette.nic.in/notice/12345",
        title="Notification No. 12345",
    )
    # "notification" is itself a Tier-2 token, so this is Tier 2 either way.
    assert tier is AuthorityTier.TIER_2


def test_official_domain_generic_title_is_tier_2() -> None:
    tier = classify_authority_tier(
        source_url="https://www.meity.gov.in/content/data-protection",
        title="Data Protection Framework",
    )
    assert tier is AuthorityTier.TIER_2


def test_legal_hierarchy_promotes_to_tier_2_even_off_official_domain() -> None:
    tier = classify_authority_tier(
        source_url="https://mirror.example.org/doc",
        title="Untitled legal text",
        structure=[NodeKind.ACT, NodeKind.PART, NodeKind.SECTION],
    )
    assert tier is AuthorityTier.TIER_2


def test_non_official_flat_document_is_tier_3() -> None:
    tier = classify_authority_tier(
        source_url="https://medium.com/@blogger/my-take",
        title="My take on data protection",
        structure=[NodeKind.CLAUSE],
    )
    assert tier is AuthorityTier.TIER_3


def test_known_official_portals_are_authoritative() -> None:
    # Kenya Law (.org) and Thailand ETDA (.or.th) are official but do not match
    # the generic government-host substrings.
    for url in (
        "https://www.kenyalaw.org/lex/index.xql",
        "https://www.etda.or.th/th/regulation",
    ):
        assert (
            classify_authority_tier(source_url=url, title="Untitled framework")
            is AuthorityTier.TIER_2
        )


# --------------------------------------------------------------------------- #
# Property-4 invariant in example form (R1.7)
# --------------------------------------------------------------------------- #


def test_result_is_always_a_valid_tier() -> None:
    tier = classify_authority_tier(source_url="ftp://nohost", title="")
    assert tier in {AuthorityTier.TIER_1, AuthorityTier.TIER_2, AuthorityTier.TIER_3}


def test_tier3_only_signals_never_classified_as_tier_1() -> None:
    # Tier-3 title token + non-official domain + no legal hierarchy.
    tier = classify_authority_tier(
        source_url="https://blog.example.com/post",
        title="Explanatory commentary and FAQ",
        structure=[NodeKind.CLAUSE],
    )
    assert tier is not AuthorityTier.TIER_1
    assert tier is AuthorityTier.TIER_3
