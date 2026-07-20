"""Shared enumerations for RDTII-AEGIS data models.

These enums are factored into their own module so that the document models
(``document.py``) and the provenance/temporal models (``provenance.py``) can
both depend on them without creating an import cycle (``Provenance`` needs
``DocFormat`` while ``StructuredDocument`` needs ``TemporalMetadata``).
"""

from __future__ import annotations

from enum import Enum

__all__ = ["DocFormat", "NodeKind", "AuthorityTier", "DocStatus"]


class DocFormat(str, Enum):
    """Source document format detected by the Extraction Engine (R2.1)."""

    HTML = "HTML"
    NATIVE_PDF = "NATIVE_PDF"
    SCANNED_PDF = "SCANNED_PDF"


class NodeKind(str, Enum):
    """Legal-hierarchy node kind: Act > Part > Section > Subsection > Clause (R2.5)."""

    ACT = "ACT"
    PART = "PART"
    SECTION = "SECTION"
    SUBSECTION = "SUBSECTION"
    CLAUSE = "CLAUSE"


class AuthorityTier(int, Enum):
    """Source authority classification (R1.7)."""

    TIER_1 = 1  # statute / primary legislation
    TIER_2 = 2  # regulation / secondary legislation
    TIER_3 = 3  # guideline / commentary (non-binding)


class DocStatus(str, Enum):
    """Temporal status of a document/provision (R5.1, R5.4-R5.6)."""

    IN_FORCE = "IN_FORCE"
    NOT_YET_IN_FORCE = "NOT_YET_IN_FORCE"
    SUPERSEDED = "SUPERSEDED"
    REPEALED = "REPEALED"
