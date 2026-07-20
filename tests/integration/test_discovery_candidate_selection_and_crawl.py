"""Integration tests for candidate selection and the portal crawl (task 3.9).

**Validates: Requirements 1.1, 1.2, 1.3, 1.8**

These tests drive the :class:`~aegis.discovery.DiscoveryAgent` over *recorded
portal fixtures* — small, realistic government legal-portal pages defined in this
module — wiring the agent's collaborators together end to end rather than
exercising a single function in isolation:

- the :class:`~aegis.discovery.PortalRegistry` resolves a jurisdiction's
  registered portals and the crawl visits them (R1.1, R1.2);
- candidate legal documents are identified by **keyword signals** *and* by
  **BGE-M3 semantic relevance**, the latter supplied here by a deterministic
  bag-of-words *fake embedder* standing in for BGE-M3, so a relevant page with no
  seeded keyword is still selected while an irrelevant page is rejected (R1.3);
- a portal that renders its listing with client-side JavaScript is **rendered
  before its content is read** — exercised through the production
  :class:`~aegis.discovery.PlaywrightPortalFetcher` wired to an injected *fake
  browser*, while a static portal is fetched without the browser, proving the
  dynamic-vs-static routing (R1.8).

The heavy production dependencies (a real BGE-M3 model and a real Playwright
browser) are replaced by deterministic in-memory doubles so the wiring can be
asserted without a GPU, network, or browser install.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest

from aegis.discovery import (
    CandidateSelector,
    DiscoveryAgent,
    FetchedPage,
    IndicatorSeeds,
    InMemoryPortalFetcher,
    InMemoryPortalRegistry,
    PlaywrightPortalFetcher,
    PortalConfig,
)
from aegis.discovery.candidates import CandidatePage
from aegis.models import AuthorityTier, DocFormat

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Deterministic fake BGE-M3 embedder
# --------------------------------------------------------------------------- #
#
# A bag-of-words embedder over a small fixed legal vocabulary. It is fully
# deterministic (identical text → identical vector) and yields meaningful cosine
# similarity: two texts that share legal concept words score high, unrelated
# texts score ~0. This stands in for BGE-M3 (which the Discovery Agent injects as
# an ``EmbeddingFn``) so the semantic candidate signal (R1.3) is testable without
# the real model.

_VOCAB: tuple[str, ...] = (
    "data",
    "personal",
    "national",
    "borders",
    "country",
    "transfer",
    "stored",
    "within",
    "localisation",
    "authorisation",
    "consent",
)


def _vectorize(text: str) -> list[float]:
    """Term-frequency vector of ``text`` over the fixed legal vocabulary."""
    tokens = re.findall(r"[a-z]+", text.casefold())
    return [float(tokens.count(term)) for term in _VOCAB]


def fake_embedder(texts):
    """Deterministic batch embedder mirroring the BGE-M3 ``EmbeddingFn`` contract."""
    return [_vectorize(text) for text in texts]


# --------------------------------------------------------------------------- #
# Recorded portal fixtures (R1.3)
# --------------------------------------------------------------------------- #

FIXED_TIME = datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)


def _clock() -> datetime:
    return FIXED_TIME


def _page(url: str, title: str, text: str) -> FetchedPage:
    return FetchedPage(url=url, title=title, text=text, content=text.encode("utf-8"))


# A page selected by the KEYWORD signal: the seeded phrase "data localisation"
# appears in its title.
KEYWORD_PAGE = _page(
    "https://sso.agc.gov.sg/Act/DataLocalisation2021",
    "Data Localisation Directive 2021",
    "All personal data shall be stored within the country.",
)

# A page selected by the SEMANTIC signal only: it carries none of the seeded
# keyword phrases, but is conceptually about cross-border transfer of personal
# data, so its embedding is close to indicator 6.4's query embedding.
SEMANTIC_PAGE = _page(
    "https://www.meity.gov.in/Act/OverseasFlows",
    "Provisions on Overseas Information Flows",
    "An organisation shall not move personal data to another country "
    "beyond national borders without prior authorisation.",
)

# A page selected by NEITHER signal: no keyword phrase and no shared vocabulary.
IRRELEVANT_PAGE = _page(
    "https://www.meity.gov.in/news/press-release",
    "Ministry Press Release",
    "The minister opened a new office and thanked the staff today.",
)


# Per-indicator seeds: keyword phrases + an embedding query (the BGE-M3 signal).
INDICATOR_SEEDS = [
    IndicatorSeeds(
        indicator_id="6.2",
        keywords=("data localisation",),
        query_text="requirements that personal data be stored within the country",
    ),
    IndicatorSeeds(
        indicator_id="6.4",
        keywords=("cross-border transfer",),
        query_text="transfer personal data to another country across national borders",
    ),
]


# --------------------------------------------------------------------------- #
# Keyword + semantic candidate selection, driven end to end (R1.1-R1.3)
# --------------------------------------------------------------------------- #


def test_crawl_identifies_keyword_and_semantic_candidates_and_excludes_irrelevant() -> None:
    """Discovery stores the keyword and semantic candidates, drops the irrelevant page."""
    registry = InMemoryPortalRegistry(
        portals=(
            PortalConfig(
                portal_id="demo-portal",
                name="Demo Legal Portal",
                jurisdiction="Demo",
                base_url="https://demo.gov",
                seed_urls=("https://demo.gov/browse",),
            ),
        )
    )
    fetcher = InMemoryPortalFetcher(
        pages_by_portal={
            "demo-portal": [KEYWORD_PAGE, SEMANTIC_PAGE, IRRELEVANT_PAGE]
        }
    )
    agent = DiscoveryAgent(
        registry,
        fetcher,
        embedder=fake_embedder,
        clock=_clock,
    )

    result = agent.discover("Demo", indicators=INDICATOR_SEEDS)

    stored_urls = {str(doc.provenance.source_url) for doc in result.documents}
    # The keyword candidate and the semantic-only candidate are both stored; the
    # irrelevant page is excluded (R1.3).
    assert stored_urls == {
        "https://sso.agc.gov.sg/Act/DataLocalisation2021",
        "https://www.meity.gov.in/Act/OverseasFlows",
    }
    # Every fetched page was scanned; the single registered portal was crawled
    # (R1.1) and the coverage stats reflect it.
    assert result.stats.docs_scanned == 3
    assert result.stats.portals_crawled == 1
    assert result.failures == []
    # Provenance is complete and content-addressed for each stored candidate.
    for doc in result.documents:
        assert doc.provenance.jurisdiction == "Demo"
        assert doc.provenance.retrieval_timestamp == FIXED_TIME
        assert doc.sha256 == doc.provenance.sha256


def test_candidate_selection_separates_keyword_and_semantic_signals() -> None:
    """The selector reports a keyword hit, a semantic-only hit, and a rejection (R1.3)."""
    selector = CandidateSelector(
        seeds=tuple(INDICATOR_SEEDS),
        embedder=fake_embedder,
    )

    assessments = {
        a.page.url: a
        for a in selector.select(
            [
                CandidatePage(
                    url=p.url, title=p.title, text=p.text, content=p.content
                )
                for p in (KEYWORD_PAGE, SEMANTIC_PAGE, IRRELEVANT_PAGE)
            ]
        )
    }

    # Keyword signal fired (BGE-M3 not required for this one).
    keyword = assessments[KEYWORD_PAGE.url]
    assert keyword.selected is True
    assert keyword.keyword_hit is True
    assert "data localisation" in keyword.matched_keywords
    assert "6.2" in keyword.matched_indicators

    # Semantic signal fired with no keyword match (pure BGE-M3 relevance, R1.3).
    semantic = assessments[SEMANTIC_PAGE.url]
    assert semantic.selected is True
    assert semantic.keyword_hit is False
    assert semantic.semantic_score >= selector.semantic_threshold
    assert "6.4" in semantic.matched_indicators

    # Neither signal fired for the irrelevant page.
    irrelevant = assessments[IRRELEVANT_PAGE.url]
    assert irrelevant.selected is False
    assert irrelevant.keyword_hit is False
    assert irrelevant.semantic_score < selector.semantic_threshold


# --------------------------------------------------------------------------- #
# JS rendering of dynamic portals before extraction (R1.8)
# --------------------------------------------------------------------------- #


class _FakePage:
    """A fake Playwright page that records navigations and serves recorded HTML."""

    def __init__(self, html_by_url: dict[str, str], visited: list[str]) -> None:
        self._html_by_url = html_by_url
        self._visited = visited
        self._current: str | None = None

    def goto(self, url: str) -> None:
        self._visited.append(url)
        self._current = url

    def content(self) -> str:
        assert self._current is not None, "goto must be called before content"
        return self._html_by_url[self._current]


class _FakeBrowser:
    """A fake headless browser recording that it rendered and was closed."""

    def __init__(self, html_by_url: dict[str, str], visited: list[str]) -> None:
        self._html_by_url = html_by_url
        self._visited = visited
        self.closed = False

    def new_page(self) -> _FakePage:
        return _FakePage(self._html_by_url, self._visited)

    def close(self) -> None:
        self.closed = True


def test_dynamic_portal_is_rendered_before_extraction_while_static_is_not() -> None:
    """A JS-rendered portal is driven through a browser; a static one is not (R1.8)."""
    dynamic_seed = "https://sso.agc.gov.sg/Browse/Act/Current"
    static_seed = "https://www.meity.gov.in/content/acts-rules"

    # Recorded HTML the fake browser will "render" for the dynamic portal.
    rendered_html = (
        "<html><head><title>SSO</title></head><body>"
        "<h1>Data Localisation Directive 2021</h1>"
        "<p>All personal data shall be stored within the country.</p>"
        "</body></html>"
    )
    rendered_visits: list[str] = []

    def browser_factory() -> _FakeBrowser:
        return _FakeBrowser({dynamic_seed: rendered_html}, rendered_visits)

    # The static portal is fetched with a plain HTTP client (no browser).
    http_visits: list[str] = []

    def http_get(url: str) -> FetchedPage:
        http_visits.append(url)
        return _page(
            url,
            "Data Localisation Rules (India)",
            "Entities shall ensure personal data is stored within the country.",
        )

    fetcher = PlaywrightPortalFetcher(
        http_get=http_get,
        browser_factory=browser_factory,
    )

    registry = InMemoryPortalRegistry(
        portals=(
            PortalConfig(
                portal_id="sg-sso",
                name="Singapore Statutes Online (SSO)",
                jurisdiction="Demo",
                base_url="https://sso.agc.gov.sg",
                seed_urls=(dynamic_seed,),
                dynamic=True,
            ),
            PortalConfig(
                portal_id="in-meity",
                name="India MeitY",
                jurisdiction="Demo",
                base_url="https://www.meity.gov.in",
                seed_urls=(static_seed,),
                dynamic=False,
            ),
        )
    )
    agent = DiscoveryAgent(
        registry,
        fetcher,
        clock=_clock,
    )

    result = agent.discover(
        "Demo",
        indicators=[IndicatorSeeds(indicator_id="6.2", keywords=("data localisation",))],
    )

    # The dynamic portal's seed was rendered through the (fake) browser before
    # its content was read (R1.8); the static seed never touched the browser.
    assert rendered_visits == [dynamic_seed]
    assert http_visits == [static_seed]
    assert static_seed not in rendered_visits
    assert dynamic_seed not in http_visits

    # Both portals were crawled and both rendered/fetched pages were identified
    # as candidates and stored.
    assert result.stats.portals_crawled == 2
    stored_urls = {str(doc.provenance.source_url) for doc in result.documents}
    assert stored_urls == {dynamic_seed, static_seed}

    # The rendered dynamic page was stored with HTML provenance and tier-1
    # authority (the SSO ".gov.sg" host + "Act" title token).
    rendered_doc = next(
        doc for doc in result.documents
        if str(doc.provenance.source_url) == dynamic_seed
    )
    assert rendered_doc.provenance.document_type is DocFormat.HTML
    assert rendered_doc.provenance.authority_tier is AuthorityTier.TIER_1
