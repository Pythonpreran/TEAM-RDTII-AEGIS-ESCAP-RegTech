"""Resilient portal crawler — the Discovery Agent's coordination core (R1).

The crawler ties the discovery pieces together for one analysis run:

1. resolve the jurisdiction's registered portals from the :class:`PortalRegistry`
   (R1.1, R1.2);
2. fetch each portal's pages through an injected :class:`PortalFetcher`, rendering
   client-side-JavaScript portals first (R1.8);
3. identify candidate legal documents with keyword + BGE-M3 semantic signals via
   the :class:`~aegis.discovery.candidates.CandidateSelector` (R1.3);
4. classify each candidate's authority tier (R1.7), build complete provenance,
   and store it content-addressed with SHA-256 dedup through
   :class:`~aegis.discovery.storage.DocumentStorage` (R1.4, R1.5, R1.10, R1.11);
5. **record any portal that is unreachable or returns an HTTP error and keep
   crawling the remaining portals** (R1.9).

Resilience (R1.9, design Property 5)
------------------------------------
Each portal is crawled inside its own ``try``/``except``. A failure records a
:class:`PortalFailure` (URL + timestamp + detail) and the loop continues, so an
arbitrary subset of unreachable portals never prevents the reachable ones from
being crawled and every failure is captured. Failures are always returned on the
:class:`DiscoveryResult`; if a :class:`PortalFailureRepository` is injected they
are persisted to the ``portal_failures`` table as well.

Testability
-----------
Every heavy dependency is injected behind a small structural interface:
``PortalFetcher`` (Playwright lives in :class:`PlaywrightPortalFetcher`, imported
lazily), ``CandidateSelector`` (BGE-M3 embedder is optional/injectable),
``DocumentStorage`` (in-memory or Postgres repository), and the clock. The module
therefore imports and unit-tests with no browser, embedding model, or database.

``CrawlStats`` is intentionally the **same model** the Negative Evidence Agent
consumes (re-exported from :mod:`aegis.agents.negative_evidence`): the crawler's
``docs_scanned``/``portals_crawled`` counts are exactly the search-coverage
inputs R6.2/R6.3 require, so there is one coverage type across the pipeline
rather than two competing definitions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel

from aegis.agents.negative_evidence import CrawlStats
from aegis.discovery.authority import classify_authority_tier
from aegis.discovery.candidates import (
    CandidatePage,
    CandidateSelector,
    IndicatorSeeds,
)
from aegis.agents.discovery_tag import normalize_text
from aegis.discovery.storage import DocumentStorage, InMemoryDocumentRepository
from aegis.models.document import StoredDocument, compute_sha256
from aegis.models.enums import DocFormat
from aegis.models.provenance import Provenance

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aegis.classifier.retrieval import EmbeddingFn
    from aegis.discovery.registry import PortalConfig, PortalRegistry

__all__ = [
    "CrawlStats",
    "FetchedPage",
    "PortalFailure",
    "PortalUnreachableError",
    "PortalFetcher",
    "InMemoryPortalFetcher",
    "PlaywrightPortalFetcher",
    "PortalFailureRepository",
    "InMemoryPortalFailureRepository",
    "PostgresPortalFailureRepository",
    "DiscoveryResult",
    "DiscoveryAgent",
]


# --------------------------------------------------------------------------- #
# Fetched page + failure records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FetchedPage:
    """A single page fetched from a portal, ready for candidate assessment.

    ``content`` is the exact bytes that will be hashed and stored (R1.4);
    ``url``/``title`` feed authority classification and provenance; ``text`` is
    the rendered visible text used for keyword and semantic matching (R1.3).
    ``doc_format`` records the detected source format for provenance (defaults to
    HTML, the common case for a rendered portal page).
    """

    url: str
    title: str
    text: str
    content: bytes
    doc_format: DocFormat = DocFormat.HTML

    def as_candidate(self) -> CandidatePage:
        """Adapt this fetched page to the selector's :class:`CandidatePage`."""
        return CandidatePage(
            url=self.url, title=self.title, text=self.text, content=self.content
        )


class PortalFailure(BaseModel):
    """A recorded portal crawl failure (R1.9).

    Captures the ``url`` that could not be crawled, the ``failed_at`` timestamp,
    and an optional human-readable ``detail`` (e.g. the HTTP status or exception
    message). Mirrors the ``portal_failures`` table
    (``migrations/0001_initial_schema.sql``).
    """

    url: str
    failed_at: datetime
    detail: str = ""


class PortalUnreachableError(RuntimeError):
    """Raised by a fetcher when a portal is unreachable or returns an HTTP error.

    Carries the offending ``url`` so the crawler can record an accurate
    :class:`PortalFailure`. The crawler also treats any other exception as a
    portal failure, but raising this type lets a fetcher attach the precise URL.
    """

    def __init__(self, url: str, detail: str = "") -> None:
        self.url = url
        self.detail = detail or "portal unreachable or returned an HTTP error"
        super().__init__(f"{self.url}: {self.detail}")


# --------------------------------------------------------------------------- #
# Portal fetcher contract + implementations
# --------------------------------------------------------------------------- #


@runtime_checkable
class PortalFetcher(Protocol):
    """Structural contract for fetching pages from a portal (R1.8).

    Implementations render client-side-JavaScript portals before extracting
    content (R1.8). ``fetch_portal`` returns the candidate pages discovered from
    a portal's seed URLs; ``fetch_url`` fetches a single page (used by
    :meth:`DiscoveryAgent.discover_single`). Either may raise
    :class:`PortalUnreachableError` (or any exception) to signal a failure the
    crawler must record and survive (R1.9).
    """

    def fetch_portal(
        self, portal: PortalConfig
    ) -> list[FetchedPage]:  # pragma: no cover - protocol
        """Return the pages fetched from ``portal`` (rendering JS if dynamic)."""
        ...

    def fetch_url(
        self, url: str, *, dynamic: bool = False
    ) -> FetchedPage:  # pragma: no cover - protocol
        """Fetch a single page at ``url`` (rendering JS when ``dynamic``)."""
        ...


class InMemoryPortalFetcher:
    """Dependency-free :class:`PortalFetcher` for tests and local runs.

    Constructed with a mapping of ``portal_id`` → pages (or a set of portal ids
    to fail). A portal mapped to an exception, or whose id is in ``fail_ids``,
    raises :class:`PortalUnreachableError` so resilience can be exercised without
    a real network. ``fetch_url`` serves pages registered by URL.
    """

    def __init__(
        self,
        pages_by_portal: dict[str, list[FetchedPage]] | None = None,
        *,
        fail_ids: set[str] | None = None,
        pages_by_url: dict[str, FetchedPage] | None = None,
        fail_urls: set[str] | None = None,
    ) -> None:
        self._pages_by_portal = pages_by_portal or {}
        self._fail_ids = fail_ids or set()
        self._pages_by_url = pages_by_url or {}
        self._fail_urls = fail_urls or set()

    def fetch_portal(self, portal: PortalConfig) -> list[FetchedPage]:
        if portal.portal_id in self._fail_ids:
            failed_url = portal.seed_urls[0] if portal.seed_urls else portal.base_url
            raise PortalUnreachableError(failed_url, "simulated portal failure")
        return list(self._pages_by_portal.get(portal.portal_id, ()))

    def fetch_url(self, url: str, *, dynamic: bool = False) -> FetchedPage:
        if url in self._fail_urls:
            raise PortalUnreachableError(url, "simulated url failure")
        page = self._pages_by_url.get(url)
        if page is None:
            raise PortalUnreachableError(url, "no page registered for url")
        return page


class PlaywrightPortalFetcher:
    """Production :class:`PortalFetcher` that renders JS portals with Playwright (R1.8).

    The ``playwright`` package and a browser are only needed at fetch time:
    Playwright is imported lazily inside the methods so importing this module
    never requires the dependency. A dynamic portal's pages are rendered with a
    headless browser before their links/content are read; static portals are
    fetched with a plain HTTP client. Link extraction and per-portal page limits
    are deployment concerns left to the link extractor injected as
    ``link_extractor``; when omitted the seed pages themselves are returned.
    """

    def __init__(
        self,
        *,
        http_get: Callable[[str], FetchedPage] | None = None,
        link_extractor: Callable[[PortalConfig, str], list[str]] | None = None,
        browser_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._http_get = http_get
        self._link_extractor = link_extractor
        self._browser_factory = browser_factory

    def _render(self, url: str) -> str:
        """Render ``url`` with a headless browser and return its HTML (R1.8)."""
        if self._browser_factory is not None:
            browser = self._browser_factory()
        else:  # pragma: no cover - exercised only with Playwright installed
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise RuntimeError(
                    "The 'playwright' package is required to render dynamic "
                    "portals. Install it (and run 'playwright install') or inject "
                    "a browser_factory / use InMemoryPortalFetcher for tests."
                ) from exc
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url)
                html = page.content()
                browser.close()
                return html
        page = browser.new_page()
        page.goto(url)
        html = page.content()
        browser.close()
        return html

    def fetch_url(self, url: str, *, dynamic: bool = False) -> FetchedPage:
        if dynamic:
            html = self._render(url)
            return FetchedPage(url=url, title=url, text=html, content=html.encode())
        if self._http_get is None:  # pragma: no cover - requires injected client
            raise RuntimeError(
                "PlaywrightPortalFetcher requires an injected 'http_get' for "
                "static fetches, or use dynamic=True for JS rendering."
            )
        return self._http_get(url)

    def fetch_portal(self, portal: PortalConfig) -> list[FetchedPage]:
        pages: list[FetchedPage] = []
        for seed in portal.seed_urls:
            seed_page = self.fetch_url(seed, dynamic=portal.dynamic)
            pages.append(seed_page)
            if self._link_extractor is not None:
                for link in self._link_extractor(portal, seed_page.text):
                    pages.append(self.fetch_url(link, dynamic=portal.dynamic))
        return pages


# --------------------------------------------------------------------------- #
# Portal-failure persistence (R1.9)
# --------------------------------------------------------------------------- #


@runtime_checkable
class PortalFailureRepository(Protocol):
    """Persistence boundary for recorded portal failures (R1.9)."""

    def record(self, failure: PortalFailure) -> None:  # pragma: no cover - protocol
        """Persist a single portal failure."""
        ...


class InMemoryPortalFailureRepository:
    """In-memory :class:`PortalFailureRepository` for tests/local runs."""

    def __init__(self) -> None:
        self._failures: list[PortalFailure] = []

    def record(self, failure: PortalFailure) -> None:
        self._failures.append(failure)

    @property
    def failures(self) -> list[PortalFailure]:
        """All recorded failures, in record order."""
        return list(self._failures)


class PostgresPortalFailureRepository:
    """PostgreSQL-backed :class:`PortalFailureRepository` over ``portal_failures``.

    The DB-API connection is injected (never opened at import time); ``psycopg``
    is only needed by the caller that builds the connection, so this module
    imports without a database driver. Each failure is inserted and committed.
    """

    _INSERT_SQL = (
        "INSERT INTO portal_failures (url, failed_at, detail) VALUES (%s, %s, %s)"
    )

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def record(self, failure: PortalFailure) -> None:
        cursor = self._connection.cursor()
        try:
            cursor.execute(
                self._INSERT_SQL,
                (failure.url, failure.failed_at, failure.detail or None),
            )
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise
        finally:
            cursor.close()


# --------------------------------------------------------------------------- #
# Discovery result
# --------------------------------------------------------------------------- #


@dataclass
class DiscoveryResult:
    """The outcome of a discovery crawl (design ``DiscoveryResult``).

    ``documents`` are the stored candidate documents (deduplicated), ``stats``
    carries the search coverage consumed by the Negative Evidence Agent
    (R6.2/R6.3), and ``failures`` lists every portal that could not be crawled,
    recorded with URL + timestamp while the crawl continued (R1.9).
    """

    documents: list[StoredDocument] = field(default_factory=list)
    stats: CrawlStats = field(
        default_factory=lambda: CrawlStats(docs_scanned=0, portals_crawled=0)
    )
    failures: list[PortalFailure] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Discovery agent
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    """Timezone-aware current UTC timestamp."""
    return datetime.now(UTC)


class DiscoveryAgent:
    """Crawls registered portals resiliently and stores candidate documents (R1).

    Parameters
    ----------
    registry:
        Resolves a jurisdiction's portals (R1.1, R1.2).
    fetcher:
        Fetches portal pages, rendering JS portals first (R1.8).
    storage:
        Content-addressed store with SHA-256 dedup (R1.4, R1.10, R1.11). Defaults
        to an in-memory store so the agent is runnable without a database.
    embedder:
        Optional BGE-M3 embedding function for the semantic candidate signal
        (R1.3). When omitted, candidate selection uses keyword signals only.
    semantic_threshold:
        Cosine-similarity threshold for the semantic candidate signal.
    failure_repository:
        Optional sink that persists portal failures to ``portal_failures``;
        failures are always returned on the result regardless.
    clock:
        Injectable UTC clock for deterministic failure timestamps in tests.
    """

    def __init__(
        self,
        registry: PortalRegistry,
        fetcher: PortalFetcher,
        *,
        storage: DocumentStorage | None = None,
        embedder: EmbeddingFn | None = None,
        semantic_threshold: float | None = None,
        failure_repository: PortalFailureRepository | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._registry = registry
        self._fetcher = fetcher
        self._storage = storage or DocumentStorage(InMemoryDocumentRepository())
        self._embedder = embedder
        self._semantic_threshold = semantic_threshold
        self._failure_repository = failure_repository
        self._clock = clock

    # ----- public API ------------------------------------------------------ #

    def discover(
        self,
        jurisdiction: str,
        indicators: Sequence[IndicatorSeeds] | None = None,
    ) -> DiscoveryResult:
        """Crawl ``jurisdiction``'s portals and store the candidate documents (R1).

        ``indicators`` carry the per-indicator keyword + embedding-query seeds
        used for candidate selection (R1.3); when omitted, every fetched page is
        treated as a candidate (no filtering). Returns a :class:`DiscoveryResult`
        with the stored documents, the search-coverage :class:`CrawlStats`, and
        the recorded portal failures. Unreachable portals are recorded and the
        crawl continues over the rest (R1.9).
        """
        selector = self._build_selector(indicators)
        portals = self._registry.portals_for(jurisdiction)

        documents: list[StoredDocument] = []
        failures: list[PortalFailure] = []
        docs_scanned = 0
        portals_crawled = 0

        for portal in portals:
            try:
                pages = self._fetcher.fetch_portal(portal)
            except PortalUnreachableError as exc:
                failures.append(self._record_failure(exc.url, exc.detail))
                continue
            except Exception as exc:  # noqa: BLE001 - resilience: record + continue
                failed_url = (
                    portal.seed_urls[0] if portal.seed_urls else portal.base_url
                )
                failures.append(self._record_failure(failed_url, str(exc)))
                continue

            # The portal was reachable and crawled (R1.9 success path).
            portals_crawled += 1
            docs_scanned += len(pages)
            try:
                documents.extend(
                    self._store_candidates(
                        selector, pages, jurisdiction=portal.jurisdiction
                    )
                )
            except Exception as exc:  # source validation/storage failure
                failed_url = portal.seed_urls[0] if portal.seed_urls else portal.base_url
                failures.append(self._record_failure(failed_url, str(exc)))
                continue

        return DiscoveryResult(
            documents=documents,
            stats=CrawlStats(docs_scanned=docs_scanned, portals_crawled=portals_crawled),
            failures=failures,
        )

    def discover_single(
        self,
        url: str,
        *,
        jurisdiction: str,
        dynamic: bool = False,
        title: str | None = None,
        doc_format: DocFormat | None = None,
    ) -> StoredDocument | None:
        """Fetch, classify, and store a single referenced provision (R4.4).

        Used by the Cross-Reference Agent to retrieve a provision that is absent
        from the evidence graph. Renders JS when ``dynamic`` is set (R1.8),
        classifies the authority tier (R1.7), and stores the content with
        complete provenance and SHA-256 dedup (R1.4, R1.5, R1.10). ``title`` and
        ``doc_format`` override the fetched page's values when supplied. Returns
        the stored document, or ``None`` if the URL could not be fetched (the
        failure is recorded, mirroring crawl resilience, R1.9).
        """
        try:
            page = self._fetcher.fetch_url(url, dynamic=dynamic)
        except PortalUnreachableError as exc:
            self._record_failure(exc.url, exc.detail)
            return None
        except Exception as exc:  # noqa: BLE001 - resilience: record + return None
            self._record_failure(url, str(exc))
            return None

        return self._store_page(
            FetchedPage(
                url=page.url,
                title=title if title is not None else page.title,
                text=page.text,
                content=page.content,
                doc_format=doc_format if doc_format is not None else page.doc_format,
            ),
            jurisdiction=jurisdiction,
        )

    # ----- internals ------------------------------------------------------- #

    def _build_selector(
        self, indicators: Sequence[IndicatorSeeds] | None
    ) -> CandidateSelector | None:
        """Build the candidate selector from indicator seeds, or ``None`` if absent."""
        if not indicators:
            return None
        kwargs: dict[str, Any] = {
            "seeds": tuple(indicators),
            "embedder": self._embedder,
        }
        if self._semantic_threshold is not None:
            kwargs["semantic_threshold"] = self._semantic_threshold
        return CandidateSelector(**kwargs)

    def _store_candidates(
        self,
        selector: CandidateSelector | None,
        pages: Sequence[FetchedPage],
        *,
        jurisdiction: str,
    ) -> list[StoredDocument]:
        """Select candidates from ``pages`` and store each one (R1.3-R1.5)."""
        if selector is None:
            # No indicator seeds: treat every fetched page as a candidate.
            return [
                self._store_page(page, jurisdiction=jurisdiction) for page in pages
            ]

        assessments = selector.select([p.as_candidate() for p in pages])
        stored: list[StoredDocument] = []
        for page, assessment in zip(pages, assessments, strict=True):
            if assessment.selected:
                stored.append(self._store_page(page, jurisdiction=jurisdiction))
        return stored

    def _store_page(
        self, page: FetchedPage, *, jurisdiction: str
    ) -> StoredDocument:
        """Classify, build provenance, and store one candidate page (R1.4-R1.7)."""
        source_jurisdiction = normalize_text(page.text[:5000])
        requested = normalize_text(jurisdiction)
        country_markers = {
            "singapore": ("singapore", "sso.agc.gov.sg"),
            "australia": ("australia", "commonwealth"),
            "malaysia": ("malaysia", "federal government", "state governments"),
        }
        conflicting = [
            country
            for country, markers in country_markers.items()
            if country != requested and any(marker in source_jurisdiction for marker in markers)
        ]
        if conflicting:
            raise ValueError(
                f"source jurisdiction conflicts with requested {jurisdiction}: "
                f"detected {', '.join(sorted(conflicting))}"
            )

        authority_tier = classify_authority_tier(
            source_url=page.url, title=page.title
        )
        provenance = Provenance(
            source_url=page.url,
            retrieval_timestamp=self._clock(),
            document_type=page.doc_format,
            jurisdiction=jurisdiction,
            authority_tier=authority_tier,
            sha256=compute_sha256(page.content),
        )
        result = self._storage.store(content=page.content, provenance=provenance)
        return result.document

    def _record_failure(self, url: str, detail: str) -> PortalFailure:
        """Build, persist (if configured), and return a portal failure (R1.9)."""
        failure = PortalFailure(url=url, failed_at=self._clock(), detail=detail)
        if self._failure_repository is not None:
            self._failure_repository.record(failure)
        return failure
