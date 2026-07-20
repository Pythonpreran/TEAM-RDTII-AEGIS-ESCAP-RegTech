"""Property test for crawl resilience preserving coverage.

Feature: rdtii-aegis, Property 5

Property 5: Crawl resilience preserves coverage.
*For any* set of portals where an arbitrary subset is unreachable or returns HTTP
errors, every reachable portal is still crawled and every failure is recorded
with its URL and timestamp.

**Validates: Requirements 1.9**

The already-implemented :class:`DiscoveryAgent.discover` is exercised against an
arbitrary registry of portals, an arbitrary subset of which is wired to fail
(:class:`InMemoryPortalFetcher` raises :class:`PortalUnreachableError` for those
ids). The two halves of the property are checked directly:

1. **Coverage is preserved** -- every reachable portal is still crawled
   (``portals_crawled`` equals the number of reachable portals), every page of
   every reachable portal is stored (the set of stored source URLs equals the
   set of reachable pages), and ``docs_scanned`` equals the total reachable
   pages. This holds no matter how many other portals failed.
2. **Every failure is recorded with URL + timestamp** -- there is exactly one
   recorded :class:`PortalFailure` per failing portal, the recorded URLs equal
   the failing portals' seed URLs, and each failure carries the crawl timestamp.
   Recorded failures are also persisted to the injected failure repository.

A fixed clock makes the recorded ``failed_at`` deterministic; unique per-page
content keeps SHA-256 dedup from collapsing distinct reachable pages so the
coverage set equality is exact.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.agents.negative_evidence import CrawlStats
from aegis.discovery import (
    DiscoveryAgent,
    FetchedPage,
    InMemoryPortalFailureRepository,
    InMemoryPortalFetcher,
    InMemoryPortalRegistry,
    PortalConfig,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Deterministic crawl clock so recorded failure timestamps are exact.
_FIXED_TIME = datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)


def _clock() -> datetime:
    return _FIXED_TIME


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def portal_plans(draw: st.DrawFn) -> list[tuple[bool, int]]:
    """An arbitrary fleet of portals as ``(fails, page_count)`` tuples.

    At least one portal is generated; each is independently marked reachable or
    failing, and reachable portals carry an arbitrary number of pages (possibly
    zero, which still counts as a crawled portal with no candidates).
    """
    return draw(
        st.lists(
            st.tuples(st.booleans(), st.integers(min_value=0, max_value=3)),
            min_size=1,
            max_size=8,
        )
    )


def _build(
    plans: list[tuple[bool, int]],
) -> tuple[
    InMemoryPortalRegistry,
    InMemoryPortalFetcher,
    set[str],  # expected failed seed URLs
    set[str],  # expected reachable page (document) URLs
    int,  # reachable portal count
]:
    """Materialize a registry + fetcher from the abstract portal plans."""
    portals: list[PortalConfig] = []
    pages_by_portal: dict[str, list[FetchedPage]] = {}
    fail_ids: set[str] = set()
    expected_failed_urls: set[str] = set()
    expected_doc_urls: set[str] = set()
    reachable_count = 0

    for index, (fails, page_count) in enumerate(plans):
        portal_id = f"p{index}"
        seed = f"https://{portal_id}.gov/seed"
        portals.append(
            PortalConfig(
                portal_id=portal_id,
                name=portal_id,
                jurisdiction="Testland",
                base_url=f"https://{portal_id}.gov",
                seed_urls=(seed,),
            )
        )
        if fails:
            fail_ids.add(portal_id)
            expected_failed_urls.add(seed)
            continue

        reachable_count += 1
        pages: list[FetchedPage] = []
        for page_index in range(page_count):
            url = f"https://{portal_id}.gov/doc{page_index}"
            # Unique content per page so dedup never collapses distinct pages.
            content = f"{portal_id}-doc{page_index}".encode()
            pages.append(
                FetchedPage(url=url, title="Act", text="body text", content=content)
            )
            expected_doc_urls.add(url)
        pages_by_portal[portal_id] = pages

    registry = InMemoryPortalRegistry(portals=tuple(portals))
    fetcher = InMemoryPortalFetcher(
        pages_by_portal=pages_by_portal, fail_ids=fail_ids
    )
    return registry, fetcher, expected_failed_urls, expected_doc_urls, reachable_count


# --------------------------------------------------------------------------- #
# Property
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(plans=portal_plans())
def test_crawl_resilience_preserves_coverage(plans: list[tuple[bool, int]]) -> None:
    """Reachable portals are fully crawled and every failure is recorded.

    Feature: rdtii-aegis, Property 5
    **Validates: Requirements 1.9**
    """
    registry, fetcher, expected_failed_urls, expected_doc_urls, reachable_count = (
        _build(plans)
    )
    failure_repo = InMemoryPortalFailureRepository()
    agent = DiscoveryAgent(
        registry, fetcher, failure_repository=failure_repo, clock=_clock
    )

    # No indicator seeds: every fetched page from a reachable portal is stored,
    # so coverage can be checked exactly by source URL.
    result = agent.discover("Testland")

    # --- Coverage is preserved over the reachable portals (R1.9) ------------ #
    assert result.stats == CrawlStats(
        docs_scanned=len(expected_doc_urls), portals_crawled=reachable_count
    )
    # Every page of every reachable portal was stored -- no failure suppressed a
    # reachable portal's documents.
    stored_urls = {str(doc.provenance.source_url) for doc in result.documents}
    assert stored_urls == expected_doc_urls
    assert len(result.documents) == len(expected_doc_urls)

    # --- Every failure is recorded with its URL and timestamp (R1.9) -------- #
    assert len(result.failures) == len(expected_failed_urls)
    assert {failure.url for failure in result.failures} == expected_failed_urls
    for failure in result.failures:
        assert failure.failed_at == _FIXED_TIME
        assert isinstance(failure.failed_at, datetime)

    # Recorded failures are also persisted to the injected repository.
    assert failure_repo.failures == result.failures
