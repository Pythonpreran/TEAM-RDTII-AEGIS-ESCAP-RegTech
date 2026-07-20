"""Neo4j evidence-graph schema definitions.

This module is the single source of truth for the Evidence Graph's topology:
node labels, the typed-edge vocabulary, and the uniqueness constraints applied
at deploy time (init container) per design.md §4 and Requirements 7.1, 7.2.

Design references
-----------------
- Node labels / properties .......... design.md §4 ("Node labels and properties")
- Typed edges (R7.2) ................. {SUPPORTS, CONTRADICTS, AMENDS, REFERENCES,
                                        SUPERSEDES} plus structural edges
- Constraints / indexes ............. design.md §4 ("Constraints / indexes")

The constants here are deliberately dependency-light (no ``neo4j`` import at
module scope) so the schema can be introspected and unit-tested without a live
database connection. :func:`apply_constraints` accepts any object exposing a
Cypher-running ``run`` method (e.g. a ``neo4j.Session``), keeping the driver an
injected detail rather than an import-time requirement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

# --------------------------------------------------------------------------- #
# Node labels (design.md §4)
# --------------------------------------------------------------------------- #

#: Every node label used in the Evidence Graph, mapped to its property keys.
NODE_LABELS: dict[str, tuple[str, ...]] = {
    "Jurisdiction": ("name", "region"),
    "Act": (
        "document_id",
        "title",
        "source_url",
        "sha256",
        "authority_tier",
        "enactment_date",
        "last_amended_date",
        "status",
    ),
    "Clause": (
        "clause_id",
        "document_id",
        "path",
        "text",
        "language",
        "char_offset_start",
        "char_offset_end",
    ),
    "Indicator": ("id", "framework", "pillar", "name", "definition"),
    "Amendment": ("amendment_id", "amend_date", "source_sha256"),
    "Finding": (
        "finding_id",
        "jurisdiction",
        "indicator_id",
        "finding_type",
        "confidence",
        "verbatim_text",
        "temporal_status",
        "document_title",
        "source_url",
        "retrieval_timestamp",
        "document_sha256",
        "article",
        "section",
        "paragraph",
        "char_offset_start",
        "char_offset_end",
        "authority_tier",
        "human_signoff_reviewer",
        "human_signoff_decision",
        "human_signoff_ts",
        "llm_found",
        "keyword_found",
        "paths_agree",
    ),
}

# --------------------------------------------------------------------------- #
# Typed edges
# --------------------------------------------------------------------------- #

#: The five relationship types mandated by Requirement 7.2. Edge writes MUST be
#: restricted to this set (enforced by the Evidence Graph Service, task 8.1).
TYPED_EDGES: frozenset[str] = frozenset(
    {
        "SUPPORTS",
        "CONTRADICTS",
        "AMENDS",
        "REFERENCES",
        "SUPERSEDES",
    }
)

#: Structural edges that wire the graph together (not part of the R7.2 typed
#: set, but required to express containment and finding provenance).
STRUCTURAL_EDGES: frozenset[str] = frozenset(
    {
        "HAS_LAW",   # (:Jurisdiction)-[:HAS_LAW]->(:Act)
        "CONTAINS",  # (:Act)-[:CONTAINS]->(:Clause)
        "ABOUT",     # (:Finding)-[:ABOUT]->(:Indicator)
        "CITES",     # (:Finding)-[:CITES]->(:Clause)
    }
)

#: Allowed (start_label, EDGE, end_label) triples — the complete edge topology.
EDGE_TOPOLOGY: tuple[tuple[str, str, str], ...] = (
    ("Jurisdiction", "HAS_LAW", "Act"),
    ("Act", "CONTAINS", "Clause"),
    ("Clause", "SUPPORTS", "Indicator"),
    ("Clause", "CONTRADICTS", "Indicator"),
    ("Amendment", "AMENDS", "Clause"),
    ("Clause", "REFERENCES", "Clause"),
    ("Clause", "SUPERSEDES", "Clause"),
    ("Finding", "ABOUT", "Indicator"),
    ("Finding", "CITES", "Clause"),
)

# --------------------------------------------------------------------------- #
# Uniqueness constraints (design.md §4 "Constraints / indexes")
# --------------------------------------------------------------------------- #

#: Idempotent Cypher constraint statements applied at deploy time. Each uses
#: ``IF NOT EXISTS`` so the init container can run them repeatedly safely.
NEO4J_CONSTRAINTS: tuple[str, ...] = (
    "CREATE CONSTRAINT clause_id IF NOT EXISTS "
    "FOR (c:Clause) REQUIRE c.clause_id IS UNIQUE",
    "CREATE CONSTRAINT act_id IF NOT EXISTS "
    "FOR (a:Act) REQUIRE a.document_id IS UNIQUE",
    "CREATE CONSTRAINT indicator_id IF NOT EXISTS "
    "FOR (i:Indicator) REQUIRE i.id IS UNIQUE",
    "CREATE CONSTRAINT finding_id IF NOT EXISTS "
    "FOR (f:Finding) REQUIRE f.finding_id IS UNIQUE",
    # Jurisdiction nodes are merged by name (comparative query keys on j.name);
    # a uniqueness constraint prevents duplicate jurisdiction nodes (R7.3).
    "CREATE CONSTRAINT jurisdiction_name IF NOT EXISTS "
    "FOR (j:Jurisdiction) REQUIRE j.name IS UNIQUE",
)

#: Companion .cypher script (raw statements) for the init container / ad-hoc use.
SCHEMA_CYPHER_PATH: Path = Path(__file__).with_name("schema.cypher")


class CypherRunner(Protocol):
    """Minimal structural type for a Cypher-executing session.

    ``neo4j.Session`` satisfies this; tests can pass any object with a
    compatible ``run`` method, keeping the driver an injected dependency.
    """

    def run(self, query: str, /, **parameters: object) -> object:  # pragma: no cover - protocol
        ...


def apply_constraints(session: CypherRunner) -> int:
    """Apply every uniqueness constraint, returning the number applied.

    Statements are idempotent (``IF NOT EXISTS``), so this is safe to run on
    every deployment. Intended to be called by the init container after Neo4j
    becomes reachable (design.md "One-command deploy").
    """
    count = 0
    for statement in NEO4J_CONSTRAINTS:
        session.run(statement)
        count += 1
    return count


def is_typed_edge(edge: str) -> bool:
    """Return True iff ``edge`` is one of the five Requirement 7.2 typed edges."""
    return edge in TYPED_EDGES
