"""Cross-Reference Agent — detect, resolve, link, and inject context (R4.1-R4.5).

The Cross-Reference Agent interprets each clause *with the full legal context it
depends on*. Task 11.1 implements the whole of Requirement 4:

- **Detect inter-law citations (R4.1).** :meth:`CrossReferenceAgent.detect`
  finds citations such as "as defined in Section 3 of Act Y" using a pattern
  matcher (regex) **and**, when available, a spaCy dependency parse. The two
  detectors are unioned and de-duplicated so a citation found by either path is
  reported exactly once.
- **Resolve in the graph (R4.2).** Each detected :class:`ReferenceTarget` is
  looked up in the Evidence Graph through an injected :class:`ProvisionResolver`.
- **Create a single ``references`` edge (R4.3).** When the referenced provision
  is present, a *single* ``references`` edge is created from the citing clause
  node to the referenced provision node through the injected
  :class:`~aegis.graph.EvidenceGraph` (edge writes are idempotent, so repeated
  detections never create duplicate edges).
- **Trigger discovery for absent provisions (R4.4).** When the provision is
  absent, the agent triggers the Discovery Agent's
  :meth:`~aegis.discovery.DiscoveryAgent.discover_single` (via an injected
  :class:`DiscoverySession`) to retrieve it, then re-resolves so a freshly
  discovered-and-graphed provision is still linked.
- **Inject resolved text into classifier context (R4.5).** A resolved
  provision's text is carried on the returned :class:`CrossReference` and the
  pure helpers :func:`build_reference_context` / :func:`augment_passage` assemble
  it into the additional context the Two-Pass Classifier evaluates the citing
  clause against — without disturbing the clause's own offsets (so verbatim
  locking is unaffected).

spaCy is injectable and lazy
----------------------------
Dependency parsing is reached only through the :class:`DependencyParser`
structural type. The production :class:`SpacyDependencyParser` imports spaCy and
loads its model **lazily** (only when first used), so importing this module never
requires spaCy or a downloaded model. With no parser injected the agent runs on
the regex detector alone, which is what the unit tests exercise.

Testability
-----------
Every collaborator is injected behind a small interface — ``ProvisionResolver``
(graph lookup), ``DiscoverySession`` (``discover_single``), ``ReferenceLocator``
(turns a target into a fetch URL), and ``DependencyParser`` — so the agent is
fully unit-testable with in-memory fakes and no database, browser, or ML model.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel

from aegis.graph import EdgeType, EvidenceGraph, NodeId
from aegis.models.document import Clause

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aegis.models.document import StoredDocument

__all__ = [
    "ReferenceTarget",
    "ResolvedProvision",
    "ResolutionStatus",
    "CrossReference",
    "ReferenceLocation",
    "ProvisionResolver",
    "InMemoryProvisionResolver",
    "DiscoverySession",
    "ReferenceLocator",
    "DependencyParser",
    "SpacyDependencyParser",
    "RegexCitationDetector",
    "CrossReferenceAgent",
    "build_reference_context",
    "augment_passage",
    "detect_citations",
]


# --------------------------------------------------------------------------- #
# Unit vocabulary + normalization
# --------------------------------------------------------------------------- #

# Canonical legal-provision unit for each spelling/abbreviation a citation may
# use. Matching across citations and stored provisions keys on the canonical
# form so "s. 3", "sec 3", and "Section 3" all denote the same unit.
_UNIT_CANON: dict[str, str] = {
    "section": "section",
    "sections": "section",
    "sec": "section",
    "secs": "section",
    "s": "section",
    "article": "article",
    "articles": "article",
    "art": "article",
    "arts": "article",
    "regulation": "regulation",
    "regulations": "regulation",
    "reg": "regulation",
    "regs": "regulation",
    "clause": "clause",
    "clauses": "clause",
    "paragraph": "paragraph",
    "paragraphs": "paragraph",
    "para": "paragraph",
    "paras": "paragraph",
    "part": "part",
    "parts": "part",
    "rule": "rule",
    "rules": "rule",
}


def _canonical_unit(unit: str) -> str:
    """Map a citation unit spelling to its canonical form (e.g. ``s`` → section)."""
    cleaned = unit.strip().rstrip(".").casefold()
    return _UNIT_CANON.get(cleaned, cleaned)


def _normalize_identifier(identifier: str) -> str:
    """Normalize a provision identifier for matching (drop spaces, casefold)."""
    return re.sub(r"\s+", "", identifier).casefold()


def _normalize_act(act_title: str) -> str:
    """Normalize an act title for matching.

    Collapses internal whitespace, casefolds, strips a leading article ("the "),
    and trims surrounding punctuation/commas so equivalent titles compare equal
    regardless of incidental formatting.
    """
    collapsed = " ".join(act_title.split()).casefold().strip(" .,;:")
    if collapsed.startswith("the "):
        collapsed = collapsed[4:]
    return collapsed


# --------------------------------------------------------------------------- #
# Detected reference + resolution models
# --------------------------------------------------------------------------- #


class ReferenceTarget(BaseModel):
    """A single inter-law citation detected within a clause (R4.1).

    Carries the canonicalized ``unit`` (e.g. ``section``), the provision
    ``identifier`` (e.g. ``3``, ``26``, ``12A``, ``IX``), an optional
    ``subdivision`` such as ``(1)`` when the citation pins one, and the referenced
    ``act_title``. ``raw_text`` is the exact matched span for traceability.
    """

    model_config = {"frozen": True}

    raw_text: str
    unit: str
    identifier: str
    act_title: str
    subdivision: str | None = None

    @property
    def match_key(self) -> tuple[str, str, str]:
        """Normalized ``(act, unit, identifier)`` key used for de-duplication/lookup."""
        return (
            _normalize_act(self.act_title),
            _canonical_unit(self.unit),
            _normalize_identifier(self.identifier),
        )

    @property
    def citation_label(self) -> str:
        """Human-readable label, e.g. ``"section 3 of Personal Data Protection Act"``."""
        unit = _canonical_unit(self.unit)
        ident = self.identifier + (self.subdivision or "")
        return f"{unit} {ident} of {self.act_title}".strip()


class ResolvedProvision(BaseModel):
    """A provision found in the Evidence Graph for a reference target (R4.2).

    ``node_id`` is the graph node the citing clause should link to (R4.3);
    ``context_text`` is the referenced provision's text made available to the
    classifier as additional context (R4.5).
    """

    node_id: NodeId
    context_text: str = ""


class ResolutionStatus(str, Enum):
    """How a detected reference was ultimately resolved."""

    #: Found directly in the Evidence Graph (R4.2/R4.3).
    RESOLVED_IN_GRAPH = "RESOLVED_IN_GRAPH"
    #: Absent from the graph, so the Discovery Agent was triggered (R4.4); the
    #: provision was retrieved (and possibly subsequently linked).
    RESOLVED_VIA_DISCOVERY = "RESOLVED_VIA_DISCOVERY"
    #: Absent from the graph and could not be retrieved by discovery.
    UNRESOLVED = "UNRESOLVED"


class CrossReference(BaseModel):
    """The outcome of resolving one detected citation (R4.2-R4.5).

    ``edge_created`` records whether a ``references`` edge was written from the
    citing clause to the referenced provision (R4.3). ``context_text`` is the
    resolved provision text to inject into the classifier context (R4.5); it is
    empty when the reference could not be resolved.
    """

    target: ReferenceTarget
    status: ResolutionStatus
    referenced_node_id: NodeId | None = None
    context_text: str | None = None
    edge_created: bool = False


class ReferenceLocation(BaseModel):
    """A fetchable location for an absent provision, used to trigger discovery (R4.4).

    Produced by a :class:`ReferenceLocator` from a :class:`ReferenceTarget`: the
    ``url`` to retrieve, the ``jurisdiction`` to record provenance under, whether
    the page needs JS rendering (``dynamic``), and an optional ``title`` override.
    """

    url: str
    jurisdiction: str
    dynamic: bool = False
    title: str | None = None


# --------------------------------------------------------------------------- #
# Injected collaborators
# --------------------------------------------------------------------------- #


@runtime_checkable
class ProvisionResolver(Protocol):
    """Looks up a referenced provision in the Evidence Graph (R4.2).

    Implementations search the graph for the provision a :class:`ReferenceTarget`
    names and return a :class:`ResolvedProvision` (node id + text) when present,
    or ``None`` when absent.
    """

    def find_provision(
        self, target: ReferenceTarget
    ) -> ResolvedProvision | None:  # pragma: no cover - protocol
        """Return the resolved provision for ``target``, or ``None`` if absent."""
        ...


class InMemoryProvisionResolver:
    """In-memory :class:`ProvisionResolver` for tests and local development.

    Provisions are registered under their normalized ``(act, unit, identifier)``
    key. Lookup first tries that exact key, then falls back to matching on
    ``(act, identifier)`` ignoring the unit, so a citation that abbreviates the
    unit differently from how the provision was stored still resolves.
    """

    def __init__(self) -> None:
        self._by_full_key: dict[tuple[str, str, str], ResolvedProvision] = {}
        self._by_act_ident: dict[tuple[str, str], ResolvedProvision] = {}

    def register(
        self,
        *,
        act_title: str,
        unit: str,
        identifier: str,
        node_id: NodeId,
        context_text: str = "",
    ) -> None:
        """Register a provision so subsequent references to it resolve (R4.2)."""
        provision = ResolvedProvision(node_id=node_id, context_text=context_text)
        full_key = (
            _normalize_act(act_title),
            _canonical_unit(unit),
            _normalize_identifier(identifier),
        )
        self._by_full_key[full_key] = provision
        self._by_act_ident[(full_key[0], full_key[2])] = provision

    def find_provision(self, target: ReferenceTarget) -> ResolvedProvision | None:
        exact = self._by_full_key.get(target.match_key)
        if exact is not None:
            return exact
        act, _unit, ident = target.match_key
        return self._by_act_ident.get((act, ident))


@runtime_checkable
class DiscoverySession(Protocol):
    """The Discovery Agent surface the Cross-Reference Agent uses (R4.4).

    Structural type satisfied by :class:`~aegis.discovery.DiscoveryAgent`. Only
    :meth:`discover_single` is required — it fetches, classifies, and stores a
    single referenced provision, returning the :class:`StoredDocument` or ``None``
    when the URL could not be retrieved.
    """

    def discover_single(
        self,
        url: str,
        *,
        jurisdiction: str,
        dynamic: bool = False,
        title: str | None = None,
        doc_format: Any | None = None,
    ) -> StoredDocument | None:  # pragma: no cover - protocol
        ...


@runtime_checkable
class ReferenceLocator(Protocol):
    """Derives a fetchable :class:`ReferenceLocation` from a target (R4.4).

    A reference like "Section 3 of Act Y" carries no URL; a locator (typically
    backed by the :class:`~aegis.discovery.PortalRegistry`) maps the target to the
    portal URL where the act can be retrieved. Returning ``None`` means the
    provision cannot be located for discovery.
    """

    def locate(
        self, target: ReferenceTarget
    ) -> ReferenceLocation | None:  # pragma: no cover - protocol
        ...


@runtime_checkable
class DependencyParser(Protocol):
    """A dependency-parse-based citation detector (R4.1).

    Implementations return the citations found in a text via syntactic analysis.
    Injected and optional: with no parser the agent uses the regex detector only.
    """

    def detect(self, text: str) -> list[ReferenceTarget]:  # pragma: no cover - protocol
        ...


# --------------------------------------------------------------------------- #
# Regex citation detector (R4.1, pattern-matching path)
# --------------------------------------------------------------------------- #

# Inter-law citation pattern: "<unit> <number> of (the) <Act Title> [year]".
# The unit alternation is case-insensitive (scoped (?i:...)) and ordered
# longest-first so "section" is preferred over the bare "s". The act title
# requires Title-Case words ending in a legislative keyword (Act/Regulations/...),
# optionally followed by a year or number, which is what makes the "of <Act>"
# tail a genuine *inter-law* reference rather than an internal cross-reference.
_CITATION_PATTERN = re.compile(
    r"\b(?P<unit>(?i:sections|section|secs|sec|articles|article|arts|art|"
    r"regulations|regulation|regs|reg|clauses|clause|paragraphs|paragraph|"
    r"paras|para|parts|part|rules|rule|s))\.?\s+"
    r"(?P<num>[0-9]+[A-Za-z]*)"
    r"(?P<sub>(?:\s*\([0-9A-Za-z]+\))*)"
    r"\s+of\s+(?:the\s+)?"
    r"(?P<act>(?:[A-Z][A-Za-z0-9&'.\-]*\s+){0,8}?"
    r"(?:Acts|Act|Regulations|Regulation|Bill|Code|Ordinance|Decree|Law|Rules)"
    r"\b(?:,?\s+(?:No\.?\s*)?\d{1,4}(?:\s+of\s+\d{4})?)?)"
)


class RegexCitationDetector:
    """Detects inter-law citations by pattern matching (R4.1).

    Stateless and dependency-free: scans clause text for the
    "<unit> <n> of <Act>" citation shape and returns one
    :class:`ReferenceTarget` per match. This is the always-on detection path; the
    optional :class:`DependencyParser` augments (never replaces) it.
    """

    def detect(self, text: str) -> list[ReferenceTarget]:
        """Return every inter-law citation found in ``text``."""
        targets: list[ReferenceTarget] = []
        for match in _CITATION_PATTERN.finditer(text):
            subdivision = match.group("sub").strip() or None
            act_title = " ".join(match.group("act").split()).rstrip(" ,")
            targets.append(
                ReferenceTarget(
                    raw_text=match.group(0).strip(),
                    unit=match.group("unit"),
                    identifier=match.group("num"),
                    act_title=act_title,
                    subdivision=subdivision,
                )
            )
        return targets


# --------------------------------------------------------------------------- #
# spaCy dependency parser (R4.1, lazy + injectable)
# --------------------------------------------------------------------------- #


class SpacyDependencyParser:
    """spaCy-backed :class:`DependencyParser` that loads its model lazily (R4.1).

    The ``spacy`` package and its language model are imported/loaded only on first
    use (inside :meth:`_ensure_nlp`), so importing this module — and the whole
    agents package — never requires spaCy to be installed. Inject an already-built
    spaCy ``Language`` via ``nlp`` to skip loading entirely (useful in tests).

    Detection heuristic: find a noun whose lemma is a provision unit
    (section/article/...) immediately followed by a provision number, joined by a
    prepositional ``of`` phrase to a proper-noun span ending in a legislative
    keyword. This catches citations the regex misses (e.g. unusual spacing or
    intervening modifiers) while reusing the same canonicalization.
    """

    _UNIT_LEMMAS = frozenset(
        {"section", "article", "regulation", "clause", "paragraph", "part", "rule"}
    )
    _ACT_KEYWORDS = frozenset(
        {"act", "regulation", "regulations", "bill", "code", "ordinance",
         "decree", "law", "rules"}
    )

    def __init__(self, *, model: str = "en_core_web_sm", nlp: Any | None = None) -> None:
        self._model = model
        self._nlp = nlp

    def _ensure_nlp(self) -> Any:
        """Lazily import spaCy and load the model on first use."""
        if self._nlp is not None:
            return self._nlp
        try:  # pragma: no cover - exercised only with spaCy installed
            import spacy
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "The 'spacy' package is required for dependency-parse citation "
                "detection. Install spaCy and its model, inject an 'nlp' instance, "
                "or use the regex detector alone (omit the dependency parser)."
            ) from exc
        self._nlp = spacy.load(self._model)  # pragma: no cover - needs model
        return self._nlp

    def detect(self, text: str) -> list[ReferenceTarget]:  # pragma: no cover - needs model
        """Return citations found via dependency parse of ``text``."""
        nlp = self._ensure_nlp()
        doc = nlp(text)
        targets: list[ReferenceTarget] = []
        for token in doc:
            if token.lemma_.lower() not in self._UNIT_LEMMAS:
                continue
            number = self._provision_number(token)
            if number is None:
                continue
            act_title = self._linked_act_title(token)
            if act_title is None:
                continue
            targets.append(
                ReferenceTarget(
                    raw_text=text[token.idx : token.idx + len(token.text) + 1],
                    unit=token.lemma_.lower(),
                    identifier=number,
                    act_title=act_title,
                )
            )
        return targets

    @staticmethod
    def _provision_number(unit_token: Any) -> str | None:  # pragma: no cover - needs model
        """Find the provision number adjacent to a unit token."""
        for child in unit_token.children:
            if child.like_num or child.text[:1].isdigit():
                return child.text
        nxt = unit_token.nbor(1) if unit_token.i + 1 < len(unit_token.doc) else None
        if nxt is not None and (nxt.like_num or nxt.text[:1].isdigit()):
            return nxt.text
        return None

    @classmethod
    def _linked_act_title(cls, unit_token: Any) -> str | None:  # pragma: no cover - needs model
        """Follow an ``of`` prep phrase to a proper-noun act span, if present."""
        for child in unit_token.children:
            if child.dep_ == "prep" and child.text.lower() == "of":
                for obj in child.children:
                    span = obj.subtree
                    tokens = [t for t in span if not t.is_punct]
                    title = " ".join(t.text for t in tokens).strip()
                    if any(k in title.lower() for k in cls._ACT_KEYWORDS):
                        return title
        return None


# --------------------------------------------------------------------------- #
# Detection orchestration
# --------------------------------------------------------------------------- #


def detect_citations(
    text: str,
    *,
    regex_detector: RegexCitationDetector | None = None,
    dependency_parser: DependencyParser | None = None,
) -> list[ReferenceTarget]:
    """Detect inter-law citations in ``text`` via regex + optional dep-parse (R4.1).

    The regex detector always runs; when a :class:`DependencyParser` is supplied
    its results are unioned in. Duplicates (same normalized act/unit/identifier)
    are removed, preserving first-seen order, so a citation found by both paths is
    reported exactly once.
    """
    detector = regex_detector or RegexCitationDetector()
    found: list[ReferenceTarget] = list(detector.detect(text))
    if dependency_parser is not None:
        found.extend(dependency_parser.detect(text))
    return _dedup_targets(found)


def _dedup_targets(targets: Iterable[ReferenceTarget]) -> list[ReferenceTarget]:
    """Drop duplicate targets by normalized match key, preserving order."""
    seen: set[tuple[str, str, str]] = set()
    unique: list[ReferenceTarget] = []
    for target in targets:
        key = target.match_key
        if key not in seen:
            seen.add(key)
            unique.append(target)
    return unique


# --------------------------------------------------------------------------- #
# Classifier context injection (R4.5)
# --------------------------------------------------------------------------- #


def build_reference_context(cross_references: Sequence[CrossReference]) -> str:
    """Assemble the resolved-reference context block for the classifier (R4.5).

    Concatenates the text of every cross-reference that resolved to a provision,
    each prefixed with its citation label, into a single labelled block. Returns
    an empty string when nothing resolved, so callers can concatenate
    unconditionally.
    """
    blocks: list[str] = []
    for xref in cross_references:
        text = (xref.context_text or "").strip()
        if text:
            blocks.append(f"[Referenced provision — {xref.target.citation_label}]\n{text}")
    if not blocks:
        return ""
    return "REFERENCED PROVISIONS (context only):\n" + "\n\n".join(blocks)


def augment_passage(clause: Clause, cross_references: Sequence[CrossReference]) -> str:
    """Return the clause text augmented with resolved-reference context (R4.5).

    The referenced-provision context is appended **after** the clause text so the
    classifier evaluates the citing clause with the full legal context it depends
    on. The clause object itself is never mutated — its offsets stay intact, so
    verbatim locking against the original source is unaffected.
    """
    context = build_reference_context(cross_references)
    if not context:
        return clause.text
    return f"{clause.text}\n\n{context}"


# --------------------------------------------------------------------------- #
# Cross-Reference Agent
# --------------------------------------------------------------------------- #


class CrossReferenceAgent:
    """Detects, resolves, links, and injects inter-law cross-references (R4).

    Parameters
    ----------
    graph:
        Evidence Graph the ``references`` edges are written to (R4.3).
    resolver:
        Looks up referenced provisions in the graph (R4.2).
    discovery:
        Optional Discovery session used to retrieve absent provisions (R4.4).
    locator:
        Optional locator turning a target into a fetch URL for discovery (R4.4).
        Discovery is only attempted when both ``discovery`` and ``locator`` are
        present and the locator returns a location.
    dependency_parser:
        Optional spaCy dependency parser augmenting regex detection (R4.1). When
        omitted, detection is regex-only.
    """

    def __init__(
        self,
        graph: EvidenceGraph,
        resolver: ProvisionResolver,
        *,
        discovery: DiscoverySession | None = None,
        locator: ReferenceLocator | None = None,
        dependency_parser: DependencyParser | None = None,
    ) -> None:
        self._graph = graph
        self._resolver = resolver
        self._discovery = discovery
        self._locator = locator
        self._regex_detector = RegexCitationDetector()
        self._dependency_parser = dependency_parser

    # ----- public API ------------------------------------------------------ #

    def detect(self, clause: Clause) -> list[ReferenceTarget]:
        """Detect inter-law citations in ``clause`` (R4.1).

        Runs the regex detector and, when configured, the spaCy dependency parser
        over the clause text, returning the de-duplicated union.
        """
        return detect_citations(
            clause.text,
            regex_detector=self._regex_detector,
            dependency_parser=self._dependency_parser,
        )

    def process(
        self, clause: Clause, *, jurisdiction: str | None = None
    ) -> list[CrossReference]:
        """Detect, resolve, link, and gather context for ``clause``'s citations (R4).

        For each distinct detected citation: resolve it in the graph (R4.2); if
        present, create a single ``references`` edge from the citing clause and
        carry the provision text for context injection (R4.3, R4.5); if absent,
        trigger discovery and re-resolve (R4.4). Returns one :class:`CrossReference`
        per distinct citation, in detection order.
        """
        results: list[CrossReference] = []
        for target in self.detect(clause):
            results.append(self._resolve_target(clause, target, jurisdiction))
        return results

    def resolved_context(
        self, clause: Clause, *, jurisdiction: str | None = None
    ) -> str:
        """Convenience: process ``clause`` and return its classifier context block (R4.5)."""
        return build_reference_context(self.process(clause, jurisdiction=jurisdiction))

    # ----- internals ------------------------------------------------------- #

    def _resolve_target(
        self,
        clause: Clause,
        target: ReferenceTarget,
        jurisdiction: str | None,
    ) -> CrossReference:
        """Resolve one target: graph lookup → link, or discovery → re-resolve."""
        resolved = self._resolver.find_provision(target)
        if resolved is not None:
            self._link(clause, resolved.node_id)  # R4.3
            return CrossReference(
                target=target,
                status=ResolutionStatus.RESOLVED_IN_GRAPH,
                referenced_node_id=resolved.node_id,
                context_text=resolved.context_text,
                edge_created=True,
            )

        # Absent from the graph → trigger discovery to retrieve it (R4.4).
        discovered_text = self._trigger_discovery(target, jurisdiction)
        if discovered_text is None:
            return CrossReference(
                target=target, status=ResolutionStatus.UNRESOLVED
            )

        # Discovery may have populated the graph; re-resolve so we still link.
        resolved = self._resolver.find_provision(target)
        if resolved is not None:
            self._link(clause, resolved.node_id)  # R4.3
            context = resolved.context_text or discovered_text
            return CrossReference(
                target=target,
                status=ResolutionStatus.RESOLVED_VIA_DISCOVERY,
                referenced_node_id=resolved.node_id,
                context_text=context,
                edge_created=True,
            )
        # Retrieved but not yet a graph node: still make its text available (R4.5).
        return CrossReference(
            target=target,
            status=ResolutionStatus.RESOLVED_VIA_DISCOVERY,
            context_text=discovered_text,
            edge_created=False,
        )

    def _link(self, clause: Clause, referenced_node_id: NodeId) -> None:
        """Create the single ``references`` edge citing clause → provision (R4.3).

        The citing clause is identified by its content-addressed ``clause_id``.
        Edge writes are idempotent (the graph stores edges as a set), so resolving
        the same reference repeatedly never creates duplicate edges.
        """
        self._graph.link(clause.clause_id, referenced_node_id, EdgeType.REFERENCES)

    def _trigger_discovery(
        self, target: ReferenceTarget, jurisdiction: str | None
    ) -> str | None:
        """Retrieve an absent provision via the Discovery Agent (R4.4).

        Returns the retrieved document text (best-effort decode) when discovery
        succeeds, or ``None`` when discovery is not configured, the target cannot
        be located, or retrieval fails. The provision's text is surfaced so it can
        be injected into the classifier context even before it is graphed (R4.5).
        """
        if self._discovery is None or self._locator is None:
            return None
        location = self._locator.locate(target)
        if location is None:
            return None
        stored = self._discovery.discover_single(
            location.url,
            jurisdiction=location.jurisdiction or (jurisdiction or ""),
            dynamic=location.dynamic,
            title=location.title,
        )
        if stored is None:
            return None
        return _decode_content(stored.content)


def _decode_content(content: bytes) -> str:
    """Best-effort UTF-8 decode of stored document bytes for context injection."""
    return content.decode("utf-8", errors="replace")
