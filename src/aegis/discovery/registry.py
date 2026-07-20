"""Government legal-portal registry for the Discovery Agent (R1.1, R1.2).

When a jurisdiction is submitted for analysis the Discovery Agent crawls the
*registered* government legal portals for that jurisdiction (R1.1). This module
holds that registry, seeded with the portals required by the UN ESCAP RegTech
Hackathon (R1.2, design.md §"Discovery Agent").

**Round 1 (primary) — the mandatory English-language economies:**

- **Singapore** — SSO (Singapore Statutes Online).
- **Australia** — the Federal Register of Legislation.
- **Malaysia** — the Attorney General's Chambers (Laws of Malaysia) and the
  e-Federal Gazette.

**Final round (secondary) — registered so the registry is ready:**

- **Thailand** — Royal Gazette and ETDA.
- **India** — MeitY and the eGazette.
- **China** — National Laws and Regulations Database (NPC).
- **Indonesia** — JDIH BPK (Peraturan).
- **Russian Federation** — Official Internet Portal of Legal Information.
- **Lao PDR** — Lao Official Gazette.
- **Mongolia** — Legal Information Unified System (Legalinfo).
- **Timor-Leste** — Jornal da República.

Each :class:`PortalConfig` records the portal's name, base URL, jurisdiction,
and whether it renders content client-side (so the crawler knows to drive a
headless browser before extracting links/content, R1.8).

:class:`PortalRegistry` is the structural contract (design ``PortalRegistry``
protocol); :class:`InMemoryPortalRegistry` is the default, dependency-free
implementation used by the crawler and tests. Jurisdiction lookup is
case-insensitive so ``"Singapore"`` and ``"singapore"`` resolve identically; an
unknown jurisdiction yields an empty list rather than raising, so an analysis
for an unsupported jurisdiction simply has nothing to crawl.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = [
    "PortalConfig",
    "PortalRegistry",
    "InMemoryPortalRegistry",
    "DEFAULT_PORTALS",
    "default_portal_registry",
]


@dataclass(frozen=True)
class PortalConfig:
    """Configuration for one government legal portal (R1.2, R1.8).

    ``dynamic`` marks a portal that renders its listing/content with client-side
    JavaScript; the crawler renders such pages with Playwright before extracting
    links and content (R1.8). ``seed_urls`` are the entry points the crawler
    begins from.
    """

    portal_id: str
    name: str
    jurisdiction: str
    base_url: str
    seed_urls: tuple[str, ...] = ()
    dynamic: bool = False


@runtime_checkable
class PortalRegistry(Protocol):
    """Structural contract for resolving a jurisdiction's portals (R1.1, R1.2)."""

    def portals_for(
        self, jurisdiction: str
    ) -> list[PortalConfig]:  # pragma: no cover - protocol
        """Return the registered portals for ``jurisdiction`` (possibly empty)."""
        ...


# --------------------------------------------------------------------------- #
# Default registry contents (R1.2)
# --------------------------------------------------------------------------- #

DEFAULT_PORTALS: tuple[PortalConfig, ...] = (
    # ----------------------------------------------------------------------- #
    # Round 1 (primary) — mandatory English-language economies.
    # ----------------------------------------------------------------------- #
    PortalConfig(
        portal_id="sg-sso",
        name="Singapore Statutes Online (SSO)",
        jurisdiction="Singapore",
        base_url="https://sso.agc.gov.sg",
        seed_urls=("https://sso.agc.gov.sg/Browse/Act/Current",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="au-legislation",
        name="Federal Register of Legislation (Australia)",
        jurisdiction="Australia",
        base_url="https://www.legislation.gov.au",
        seed_urls=(
            "https://www.legislation.gov.au/browse",
            "https://www.legislation.gov.au/search",
        ),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="my-agc",
        name="Attorney General's Chambers (Laws of Malaysia)",
        jurisdiction="Malaysia",
        base_url="https://www.agc.gov.my",
        seed_urls=("https://www.agc.gov.my/agcportal/index.php",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="my-federal-gazette",
        name="Malaysia e-Federal Gazette",
        jurisdiction="Malaysia",
        base_url="https://federalgazette.agc.gov.my",
        seed_urls=("https://federalgazette.agc.gov.my/index.php",),
        dynamic=True,
    ),
    # ----------------------------------------------------------------------- #
    # Final round (secondary) — registered so the registry is ready.
    # ----------------------------------------------------------------------- #
    PortalConfig(
        portal_id="th-royal-gazette",
        name="Thailand Royal Gazette",
        jurisdiction="Thailand",
        base_url="https://ratchakitcha.soc.go.th",
        seed_urls=("https://ratchakitcha.soc.go.th/search",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="th-etda",
        name="Thailand ETDA",
        jurisdiction="Thailand",
        base_url="https://www.etda.or.th",
        seed_urls=("https://www.etda.or.th/th/regulation.aspx",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="in-meity",
        name="India MeitY",
        jurisdiction="India",
        base_url="https://www.meity.gov.in",
        seed_urls=("https://www.meity.gov.in/content/acts-rules",),
        dynamic=False,
    ),
    PortalConfig(
        portal_id="in-egazette",
        name="India eGazette",
        jurisdiction="India",
        base_url="https://egazette.gov.in",
        seed_urls=("https://egazette.gov.in/(S())/Default.aspx",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="cn-npc-flk",
        name="China National Laws and Regulations Database",
        jurisdiction="China",
        base_url="https://flk.npc.gov.cn",
        seed_urls=("https://flk.npc.gov.cn/fl.html",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="id-jdih-bpk",
        name="Indonesia JDIH BPK (Peraturan)",
        jurisdiction="Indonesia",
        base_url="https://peraturan.bpk.go.id",
        seed_urls=("https://peraturan.bpk.go.id/Search",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="ru-pravo",
        name="Official Internet Portal of Legal Information (Russia)",
        jurisdiction="Russian Federation",
        base_url="https://pravo.gov.ru",
        seed_urls=("https://pravo.gov.ru/search/",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="la-gazette",
        name="Lao Official Gazette",
        jurisdiction="Lao PDR",
        base_url="https://laoofficialgazette.gov.la",
        seed_urls=("https://laoofficialgazette.gov.la/index.php",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="mn-legalinfo",
        name="Mongolia Legal Information Unified System (Legalinfo)",
        jurisdiction="Mongolia",
        base_url="https://legalinfo.mn",
        seed_urls=("https://legalinfo.mn/mn/law/list",),
        dynamic=True,
    ),
    PortalConfig(
        portal_id="tl-jornal",
        name="Jornal da República (Timor-Leste)",
        jurisdiction="Timor-Leste",
        base_url="https://www.mj.gov.tl",
        seed_urls=("https://www.mj.gov.tl/jornal/",),
        dynamic=True,
    ),
)


class InMemoryPortalRegistry:
    """Default in-memory :class:`PortalRegistry` seeded with the R1.2 portals.

    Portals are grouped by a case-folded jurisdiction key so lookups are
    case-insensitive. An unknown jurisdiction returns an empty list. Additional
    portals can be registered at runtime via :meth:`register` (used when a
    deployment adds jurisdictions beyond the prototype set).
    """

    def __init__(self, portals: tuple[PortalConfig, ...] | None = None) -> None:
        self._by_jurisdiction: dict[str, list[PortalConfig]] = {}
        for portal in portals if portals is not None else DEFAULT_PORTALS:
            self.register(portal)

    def register(self, portal: PortalConfig) -> None:
        """Add ``portal`` to the registry under its jurisdiction."""
        key = portal.jurisdiction.casefold()
        self._by_jurisdiction.setdefault(key, []).append(portal)

    def portals_for(self, jurisdiction: str) -> list[PortalConfig]:
        """Return a copy of the registered portals for ``jurisdiction`` (R1.1)."""
        return list(self._by_jurisdiction.get(jurisdiction.casefold(), ()))

    def jurisdictions(self) -> list[str]:
        """Return the jurisdiction keys that have at least one registered portal."""
        return sorted(self._by_jurisdiction)


def default_portal_registry() -> InMemoryPortalRegistry:
    """Build a registry seeded with the prototype's portals (R1.2)."""
    return InMemoryPortalRegistry()
