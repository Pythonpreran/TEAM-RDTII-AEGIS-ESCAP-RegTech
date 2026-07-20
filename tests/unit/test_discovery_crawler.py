"""Unit tests for the portal registry and resilient crawler (task 3.7, R1.1-R1.9).

These examples pin the Discovery Agent's coordination behavior:

- the portal registry resolves the prototype's jurisdictions/portals (R1.1, R1.2);
- candidate selection fires on keyword *or* BGE-M3 semantic signal (R1.3);
- the crawler renders dynamic portals via the injected fetcher (R1.8);
- candidates are stored content-addressed with SHA-256 dedup (R1.4, R1.10, R1.11);
- a portal that is unreachable/HTTP-erroring is recorded with URL + timestamp and
  the crawl continues over the remaining portals (R1.9);
- ``CrawlStats`` exposes the search coverage the Negative Evidence Agent consumes
  (R6.2, R6.3) and ``discover_single`` fetches one provision (R4.4).

The crawl-resilience *property* (Property 5) and the portal integration tests are
the optional tasks 3.8/3.9 and are intentionally not implemented here.
"""

from __future__ import annotations

from datetime import UTC, datetime

from aegis.agents.negative_evidence import CrawlStats
from aegis.discovery import (
    CandidateSelector,
    DiscoveryAgent,
    FetchedPage,
    IndicatorSeeds,
    InMemoryPortalFailureRepository,
    InMemoryPortalFetcher,
    InMemoryPortalRegistry,
    PortalConfig,
    PortalUnreachableError,
    default_portal_registry,
)
from aegis.discovery.candidates import CandidatePage
from aegis.models import AuthorityTier, DocFormat

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


FIXED_TIME = datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)


def _clock() -> datetime:
    return FIXED_TIME


def _page(url: str, title: str, text: str, body: bytes | None = None) -> FetchedPage:
    return FetchedPage(
        url=url,
        title=title,
        text=text,
        content=body if body is not None else text.encode("utf-8"),
    )


# --------------------------------------------------------------------------- #
# Portal registry (R1.1, R1.2)
# --------------------------------------------------------------------------- #


def test_default_registry_covers_all_prototype_jurisdictions() -> None:
    registry = default_portal_registry()
    # Round 1 (mandatory) economies must be present, alongside the final-round set.
    for jurisdiction in (
        "Singapore",
        "Australia",
        "Malaysia",
        "Thailand",
        "India",
    ):
        assert registry.portals_for(jurisdiction), f"missing portals for {jurisdiction}"


def test_registry_includes_the_required_portals() -> None:
    registry = default_portal_registry()
    names = {p.name for js in registry.jurisdictions() for p in registry.portals_for(js)}
    # Round 1 (primary) — the mandatory English-language economies (R1.2).
    assert "Singapore Statutes Online (SSO)" in names
    assert "Federal Register of Legislation (Australia)" in names
    assert "Attorney General's Chambers (Laws of Malaysia)" in names
    # Final-round (secondary) economies registered so the registry is ready.
    assert "Thailand Royal Gazette" in names
    assert "Thailand ETDA" in names
    assert "India MeitY" in names
    assert "India eGazette" in names
    # Kenya and Brazil are not part of this competition and must be absent.
    assert "Kenya Law" not in names
    assert "Brazil Planalto" not in names


def test_registry_lookup_is_case_insensitive_and_unknown_is_empty() -> None:
    registry = default_portal_registry()
    assert registry.portals_for("singapore") == registry.portals_for("Singapore")
    assert registry.portals_for("Atlantis") == []


# --------------------------------------------------------------------------- #
# Candidate selection (R1.3)
# --------------------------------------------------------------------------- #


def test_keyword_signal_selects_page_without_an_embedder() -> None:
    selector = CandidateSelector(
        seeds=(IndicatorSeeds(indicator_id="6.2", keywords=("data localisation",)),),
    )
    pages = [
        CandidatePage(
            url="https://x.gov/1",
            title="Data Localisation Rules",
            text="All data must be stored within the country.",
            content=b"a",
        ),
        CandidatePage(
            url="https://x.gov/2",
            title="Press release",
            text="The minister opened a new building today.",
            content=b"b",
        ),
    ]
    selected = {a.page.url: a.selected for a in selector.select(pages)}
    assert selected["https://x.gov/1"] is True
    assert selected["https://x.gov/2"] is False


def test_semantic_signal_selects_when_keyword_absent() -> None:
    # A deterministic toy embedder: the indicator query and the relevant page map
    # to identical vectors (cosine 1.0); the irrelevant page is orthogonal.
    vectors = {
        "indicator query": [1.0, 0.0],
        "cross border data transfer provisions": [1.0, 0.0],
        "unrelated cooking recipe": [0.0, 1.0],
    }

    def embedder(texts):
        return [vectors[t] for t in texts]

    selector = CandidateSelector(
        seeds=(IndicatorSeeds(indicator_id="6.4", query_text="indicator query"),),
        embedder=embedder,
        semantic_threshold=0.9,
    )
    pages = [
        CandidatePage(
            url="https://y.gov/a",
            title="",
            text="cross border data transfer provisions",
            content=b"a",
        ),
        CandidatePage(
            url="https://y.gov/b",
            title="",
            text="unrelated cooking recipe",
            content=b"b",
        ),
    ]
    assessments = {a.page.url: a for a in selector.select(pages)}
    assert assessments["https://y.gov/a"].selected is True
    assert assessments["https://y.gov/a"].semantic_score >= 0.9
    assert assessments["https://y.gov/b"].selected is False


# --------------------------------------------------------------------------- #
# Resilient crawl (R1.9, R1.3, R1.4)
# --------------------------------------------------------------------------- #


def _two_portal_setup(*, fail_ids: set[str]) -> tuple[InMemoryPortalRegistry, InMemoryPortalFetcher]:
    registry = InMemoryPortalRegistry(
        portals=(
            PortalConfig(
                portal_id="ok",
                name="Reachable",
                jurisdiction="Testland",
                base_url="https://ok.gov",
                seed_urls=("https://ok.gov/seed",),
            ),
            PortalConfig(
                portal_id="down",
                name="Unreachable",
                jurisdiction="Testland",
                base_url="https://down.gov",
                seed_urls=("https://down.gov/seed",),
            ),
        )
    )
    fetcher = InMemoryPortalFetcher(
        pages_by_portal={
            "ok": [
                _page(
                    "https://ok.gov/act",
                    "Data Protection Act 2020",
                    "Every controller shall store personal data within the country.",
                )
            ],
        },
        fail_ids=fail_ids,
    )
    return registry, fetcher


def test_crawl_records_failure_and_continues_over_remaining_portals() -> None:
    registry, fetcher = _two_portal_setup(fail_ids={"down"})
    failure_repo = InMemoryPortalFailureRepository()
    agent = DiscoveryAgent(
        registry,
        fetcher,
        failure_repository=failure_repo,
        clock=_clock,
    )

    result = agent.discover(
        "Testland",
        indicators=[IndicatorSeeds(indicator_id="6.2", keywords=("store personal data",))],
    )

    # The reachable portal was still crawled and its candidate stored (R1.9).
    assert len(result.documents) == 1
    # The failure was recorded with URL + timestamp and persisted (R1.9).
    assert len(result.failures) == 1
    assert result.failures[0].url == "https://down.gov/seed"
    assert result.failures[0].failed_at == FIXED_TIME
    assert failure_repo.failures == result.failures
    # Coverage counts only the portal that was actually crawled.
    assert result.stats == CrawlStats(docs_scanned=1, portals_crawled=1)


def test_crawl_with_no_failures_crawls_every_portal() -> None:
    registry, fetcher = _two_portal_setup(fail_ids=set())
    fetcher._pages_by_portal["down"] = [  # make the second portal reachable too
        _page("https://down.gov/act", "Privacy Act", "Data must be stored within Testland.")
    ]
    agent = DiscoveryAgent(registry, fetcher, clock=_clock)

    # "within" appears in both portals' page text, so both are candidates.
    result = agent.discover(
        "Testland",
        indicators=[IndicatorSeeds(indicator_id="6.2", keywords=("within",))],
    )

    assert result.failures == []
    assert result.stats.portals_crawled == 2
    assert len(result.documents) == 2


def test_crawl_classifies_authority_tier_and_dedups() -> None:
    registry = InMemoryPortalRegistry(
        portals=(
            PortalConfig(
                portal_id="sg",
                name="SSO",
                jurisdiction="Singapore",
                base_url="https://sso.agc.gov.sg",
                seed_urls=("https://sso.agc.gov.sg/seed",),
            ),
        )
    )
    # The same content fetched twice (e.g. listed under two seeds) must dedup.
    duplicate = _page(
        "https://sso.agc.gov.sg/Act/PDPA2012",
        "Personal Data Protection Act 2012",
        "An organisation shall not transfer personal data outside Singapore.",
    )
    fetcher = InMemoryPortalFetcher(pages_by_portal={"sg": [duplicate, duplicate]})
    agent = DiscoveryAgent(registry, fetcher, clock=_clock)

    result = agent.discover(
        "Singapore",
        indicators=[IndicatorSeeds(indicator_id="6.4", keywords=("transfer personal data",))],
    )

    # Two retrievals of identical content collapse to one stored document (R1.10).
    assert len(result.documents) == 2  # both pages assessed + stored-or-deduped
    docs = {d.sha256: d for d in result.documents}
    assert len(docs) == 1  # one distinct SHA-256
    only = next(iter(docs.values()))
    assert only.provenance.authority_tier is AuthorityTier.TIER_1  # "Act" title token
    # The dedup history recorded both retrievals (R1.11).
    assert len(only.provenance.retrieval_events) == 2


def test_crawl_without_indicators_stores_every_fetched_page() -> None:
    registry = InMemoryPortalRegistry(
        portals=(
            PortalConfig(
                portal_id="p",
                name="P",
                jurisdiction="Testland",
                base_url="https://p.gov",
                seed_urls=("https://p.gov/seed",),
            ),
        )
    )
    fetcher = InMemoryPortalFetcher(
        pages_by_portal={
            "p": [
                _page("https://p.gov/a", "Act A", "body a"),
                _page("https://p.gov/b", "Guideline B", "body b"),
            ]
        }
    )
    agent = DiscoveryAgent(registry, fetcher, clock=_clock)

    result = agent.discover("Testland")  # no seeds → no filtering

    assert len(result.documents) == 2
    assert result.stats == CrawlStats(docs_scanned=2, portals_crawled=1)


# --------------------------------------------------------------------------- #
# discover_single (R4.4)
# --------------------------------------------------------------------------- #


def test_discover_single_fetches_and_stores_a_provision() -> None:
    registry = InMemoryPortalRegistry(portals=())
    fetcher = InMemoryPortalFetcher(
        pages_by_url={
            "https://sso.agc.gov.sg/Act/ETA": _page(
                "https://sso.agc.gov.sg/Act/ETA",
                "Electronic Transactions Act",
                "Section 3 defines an electronic record.",
            )
        }
    )
    agent = DiscoveryAgent(registry, fetcher, clock=_clock)

    stored = agent.discover_single(
        "https://sso.agc.gov.sg/Act/ETA", jurisdiction="Singapore"
    )

    assert stored is not None
    assert stored.provenance.jurisdiction == "Singapore"
    assert stored.provenance.authority_tier is AuthorityTier.TIER_1
    assert stored.provenance.document_type is DocFormat.HTML


def test_discover_single_records_failure_and_returns_none() -> None:
    registry = InMemoryPortalRegistry(portals=())
    fetcher = InMemoryPortalFetcher(fail_urls={"https://down.gov/x"})
    failure_repo = InMemoryPortalFailureRepository()
    agent = DiscoveryAgent(
        registry, fetcher, failure_repository=failure_repo, clock=_clock
    )

    stored = agent.discover_single("https://down.gov/x", jurisdiction="Kenya")

    assert stored is None
    assert len(failure_repo.failures) == 1
    assert failure_repo.failures[0].url == "https://down.gov/x"


def test_portal_unreachable_error_carries_url() -> None:
    err = PortalUnreachableError("https://x.gov", "503")
    assert err.url == "https://x.gov"
    assert "503" in str(err)


def test_crawler_rejects_conflicting_source_jurisdiction() -> None:
    registry = InMemoryPortalRegistry(
        portals=(
            PortalConfig(
                portal_id="bad",
                name="Mismatched source",
                jurisdiction="Singapore",
                base_url="https://example.gov",
                seed_urls=("https://example.gov/act",),
            ),
        )
    )
    fetcher = InMemoryPortalFetcher(
        pages_by_portal={
            "bad": [
                _page(
                    "https://example.gov/act",
                    "Personal Data Protection Act 2010",
                    "This Act applies throughout Malaysia and to the Federal Government and State Governments.",
                )
            ]
        }
    )
    agent = DiscoveryAgent(registry, fetcher, clock=_clock)

    result = agent.discover("Singapore")

    assert result.documents == []
    assert result.failures
    assert "conflicts" in result.failures[0].detail
