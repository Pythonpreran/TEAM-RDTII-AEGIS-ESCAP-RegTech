"""Discovery-Tag agent — classify findings as ``NEW`` vs ``KNOWN`` (MASTER_PLAN 0.4 §5).

The single biggest accuracy-score differentiator in the Round-1 brief: every
finding the pipeline produces is tagged either

- ``KNOWN`` — the cited provision is already present in the *known-provision
  baseline* (the sample kit / ESCAP RDTII 2.1 database of provisions analysts
  have already catalogued), or
- ``NEW`` — the provision was discovered *beyond* that baseline (a clause AEGIS
  surfaced that the known catalogue does not list).

Judges filter the export on this tag, so it surfaces as a dedicated
``Discovery Tag`` export column (see :mod:`aegis.export.engine`).

Design
------
A :class:`KnownProvision` is a single catalogued ``(jurisdiction, law,
article/section)`` entry. A :class:`KnownProvisionBaseline` holds a frozen set of
*normalized* provision keys and answers a single question: *is this provision
already known?*

:func:`classify_discovery` is a pure function: a finding is ``KNOWN`` iff its
``(normalized jurisdiction, normalized law/citation, normalized
article/section)`` matches a baseline entry; otherwise it is ``NEW``. An **empty
baseline therefore tags every finding ``NEW``** — the correct default when no
catalogue is supplied.

Normalization tolerates the real-world spelling drift between a catalogue and an
extracted citation: case and surrounding whitespace are folded away, and the
provision label is canonicalized so ``"Section 26"``, ``"S.26"``, ``"S. 26"``,
``"sec 26"`` and a bare ``"26"`` all compare equal. A finding is matched against
*both* its law title and its law number, and against its section, article, and
the section/paragraph combination, so a baseline keyed on any of those shapes
still resolves.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from aegis.models import Citation, Finding

__all__ = [
    "DiscoveryTag",
    "KnownProvision",
    "KnownProvisionBaseline",
    "classify_discovery",
    "tag_findings",
    "normalize_jurisdiction",
    "normalize_law",
    "normalize_provision",
]

# The two possible discovery classifications surfaced on a finding.
DiscoveryTag = Literal["NEW", "KNOWN"]

# A normalized baseline key: jurisdiction, law, provision, indicator.
_Key = tuple[str, str, str, str]

# Leading provision-label tokens stripped during normalization so the bare
# locator number is compared. The label must be immediately followed (after an
# optional dot/whitespace) by a digit — the ``(?=\d)`` lookahead — so a bare
# single-letter label ("s.26", "s 26", "s26") is recognized while a word like
# "Schedule 2" is left intact ("s" is not followed by a digit there). Longer
# labels are listed first so the alternation prefers the most specific match.
_PROVISION_LABEL = re.compile(
    r"^\s*(?:"
    r"§"
    r"|sections?|sects?|secs?"
    r"|articles?|arts?"
    r"|paragraphs?|paras?|par"
    r"|clauses?|cl"
    r"|regulations?|regs?"
    r"|rules?"
    r"|[spr]"  # single-letter abbreviations (section / paragraph / rule)
    r")\.?\s*(?=\d)"
)


def normalize_text(value: object) -> str:
    """Case-fold and collapse surrounding/inner whitespace to a single space."""
    if value is None:
        return ""
    return " ".join(str(value).split()).casefold()


# Parenthetical act-number / chapter noise that a catalogue carries but an
# extracted document title usually does not, e.g. "Personal Data Protection Act
# (Act 709) 2010" vs the document's "Personal Data Protection Act 2010". Stripped
# during law normalization so the two compare equal. Only parenthetical groups
# that look like a legal reference (Act/Cap./Chapter/No. + identifier) are
# removed; a descriptive parenthetical such as "(Children)" is left intact.
_LAW_PAREN_REF_RE = re.compile(
    r"\s*\(\s*(?:act|cap\.?|chapter|no\.?)\s*[^)]*\)", re.IGNORECASE
)


def normalize_law(value: object) -> str:
    """Normalize a law name/citation for tolerant comparison.

    Folds case/whitespace like :func:`normalize_text` and additionally strips a
    parenthetical legal-reference group (``"(Act 709)"``, ``"(Cap. 50)"``,
    ``"(No. 31)"``) so a catalogue entry that pins the act number compares equal
    to an extracted title that omits it. Returns ``""`` for empty/None.
    """
    if value is None:
        return ""
    stripped = _LAW_PAREN_REF_RE.sub(" ", str(value))
    return normalize_text(stripped)


# Public, descriptively named aliases (jurisdiction normalizes like plain text;
# law has its own parenthetical-reference stripping rule above, and provision has
# its own label-stripping rule below).
normalize_jurisdiction = normalize_text


def normalize_provision(value: object) -> str:
    """Canonicalize an article/section locator for tolerant comparison.

    Folds case/whitespace, strips a leading provision label, and removes inner
    spaces so the common spelling variants collapse to one form::

        "Section 26"  -> "26"
        "S.26"        -> "26"
        "S. 26"       -> "26"
        "sec 26"      -> "26"
        "26"          -> "26"
        "Section 26 (2)" -> "26(2)"
    """
    text = normalize_text(value)
    if not text:
        return ""
    text = _PROVISION_LABEL.sub("", text, count=1)
    # Drop inner spaces so "26 (2)" == "26(2)" and any residual label spacing
    # disappears, then trim stray separators left by the label removal.
    text = text.replace(" ", "")
    return text.strip(". ")


@dataclass(frozen=True)
class KnownProvision:
    """A catalogued indicator-specific provision in the baseline."""

    jurisdiction: str
    law: str
    provision: str = ""
    indicator_id: str = ""

    @property
    def key(self) -> _Key:
        """The normalized ``(jurisdiction, law, provision, indicator)`` key."""
        return (
            normalize_jurisdiction(self.jurisdiction),
            normalize_law(self.law),
            normalize_provision(self.provision),
            normalize_text(self.indicator_id),
        )


class KnownProvisionBaseline:
    """An immutable set of known provisions answering "is this already known?".

    Construct one from catalogued records with :meth:`from_records`, or an empty
    baseline (everything is ``NEW``) with :meth:`empty`. Membership is tested
    against normalized ``(jurisdiction, law, provision)`` keys via ``in``.
    """

    __slots__ = ("_keys",)

    def __init__(self, keys: Iterable[_Key] = ()) -> None:
        self._keys: frozenset[_Key] = frozenset(keys)

    # ------------------------------------------------------------------ #
    # Constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def empty(cls) -> KnownProvisionBaseline:
        """An empty baseline — :func:`classify_discovery` tags everything ``NEW``."""
        return cls(())

    @classmethod
    def from_records(cls, records: Iterable[object]) -> KnownProvisionBaseline:
        """Build a baseline from catalogued provision records.

        Each record may be a :class:`KnownProvision`, a tuple/list, or a
        mapping. Records are normalized into jurisdiction + law + provision +
        indicator keys. Tuples may supply the indicator as a fourth item.
        Records without an indicator remain loadable for compatibility but
        cannot match an indicator-specific finding.
        """
        keys: set[_Key] = set()
        for record in records:
            keys.add(_record_to_provision(record).key)
        return cls(keys)

    # ------------------------------------------------------------------ #
    # Membership
    # ------------------------------------------------------------------ #

    @property
    def is_empty(self) -> bool:
        """``True`` when no provisions are catalogued (everything is ``NEW``)."""
        return not self._keys

    def __contains__(self, key: object) -> bool:
        return key in self._keys

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"KnownProvisionBaseline({len(self._keys)} provisions)"


def _record_to_provision(record: object) -> KnownProvision:
    """Coerce a flexible baseline record into a :class:`KnownProvision`."""
    if isinstance(record, KnownProvision):
        return record
    if isinstance(record, Mapping):
        jurisdiction = _first(record, ("jurisdiction", "economy", "country"))
        law = _first(record, ("law", "law_name", "law_name_ref", "citation", "title"))
        provision = _first(
            record,
            ("provision", "article_section", "article/section", "section", "article"),
        )
        indicator_id = _first(record, ("indicator_id", "indicator", "indicator id"))
        return KnownProvision(
            jurisdiction=jurisdiction,
            law=law,
            provision=provision,
            indicator_id=indicator_id,
        )
    if isinstance(record, (tuple, list)):
        parts = list(record)
        if len(parts) < 2:
            raise ValueError(
                "baseline tuple record needs at least (jurisdiction, law); "
                f"got {record!r}"
            )
        jurisdiction = str(parts[0])
        law = str(parts[1])
        provision = str(parts[2]) if len(parts) > 2 and parts[2] is not None else ""
        indicator_id = (
            str(parts[3]) if len(parts) > 3 and parts[3] is not None else ""
        )
        return KnownProvision(
            jurisdiction=jurisdiction,
            law=law,
            provision=provision,
            indicator_id=indicator_id,
        )
    raise TypeError(
        "baseline record must be a KnownProvision, mapping, or tuple/list; "
        f"got {type(record).__name__}"
    )


def _first(mapping: Mapping, names: tuple[str, ...]) -> str:
    """First present, non-None value among ``names`` in ``mapping`` (else "")."""
    for name in names:
        if name in mapping and mapping[name] is not None:
            return str(mapping[name])
    return ""


def _law_candidates(citation: Citation) -> set[str]:
    """Normalized law identifiers a finding can be matched on (title + number)."""
    candidates = {normalize_law(citation.document_title)}
    if citation.law_number:
        candidates.add(normalize_law(citation.law_number))
    candidates.discard("")
    return candidates or {""}


def _provision_candidates(citation: Citation) -> set[str]:
    """Normalized provision locators a finding can be matched on.

    Covers the section, the article, and the section/paragraph and
    article/paragraph combinations, so a baseline keyed on any of those shapes
    still resolves. The empty token (``""``) is **always** included so a
    *law-level* baseline entry (one catalogued with no specific provision — the
    common case when a catalogue lists "Singapore + Personal Data Protection Act"
    against an indicator) matches any finding citing that law, regardless of the
    finding's section. A finding with no locator at all therefore still resolves
    via the empty token.
    """
    section = normalize_provision(citation.section)
    article = normalize_provision(citation.article)
    paragraph = normalize_provision(citation.paragraph)

    candidates: set[str] = {""}  # always allow a law-level (provision-less) match
    if section:
        candidates.add(section)
        if paragraph:
            candidates.add(f"{section}({paragraph})")
    if article:
        candidates.add(article)
        if paragraph:
            candidates.add(f"{article}({paragraph})")
    return candidates


def classify_discovery(
    finding: Finding, baseline: KnownProvisionBaseline
) -> DiscoveryTag:
    """Classify a finding as ``KNOWN`` (in the baseline) or ``NEW`` (beyond it).

    A finding is ``KNOWN`` only when jurisdiction, law, provision scope, and
    indicator all match. Indicator-less legacy baseline records do not prove a
    row is known and therefore remain ``NEW``.
    """
    if baseline.is_empty:
        return "NEW"

    jurisdiction = normalize_jurisdiction(finding.jurisdiction)
    indicator = normalize_text(finding.indicator)
    for law in _law_candidates(finding.citation):
        for provision in _provision_candidates(finding.citation):
            if (jurisdiction, law, provision, indicator) in baseline:
                return "KNOWN"
    return "NEW"


def tag_findings(
    findings: Iterable[Finding], baseline: KnownProvisionBaseline
) -> list[Finding]:
    """Return copies of ``findings`` with the discovery tag recorded.

    Each returned finding carries its resolved ``discovery_tag`` (``"NEW"`` or
    ``"KNOWN"``). The originals are left untouched, and the existing
    ``discovery_tags`` list is preserved unchanged for backward compatibility.
    """
    tagged: list[Finding] = []
    for finding in findings:
        tag = classify_discovery(finding, baseline)
        tagged.append(finding.model_copy(update={"discovery_tag": tag}))
    return tagged
