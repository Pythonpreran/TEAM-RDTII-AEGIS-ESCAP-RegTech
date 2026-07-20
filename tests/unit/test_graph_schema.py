"""Unit tests for the Neo4j schema and PostgreSQL migration definitions (task 2.3).

These cover the dependency-light schema metadata and migration discovery so the
deploy-time contract (node labels, the five typed edges, uniqueness constraints,
and the five provenance/audit/corrections tables) is verified without a live
Neo4j or PostgreSQL instance.
"""

from __future__ import annotations

import re

from aegis.graph import migrations, schema


# --------------------------------------------------------------------------- #
# Neo4j schema (design.md §4, Requirements 7.1, 7.2)
# --------------------------------------------------------------------------- #


def test_typed_edges_are_exactly_the_five_required_types() -> None:
    """R7.2: edges restricted to supports/contradicts/amends/references/supersedes."""
    assert schema.TYPED_EDGES == {
        "SUPPORTS",
        "CONTRADICTS",
        "AMENDS",
        "REFERENCES",
        "SUPERSEDES",
    }
    for edge in schema.TYPED_EDGES:
        assert schema.is_typed_edge(edge)
    assert not schema.is_typed_edge("HAS_LAW")
    assert not schema.is_typed_edge("NONSENSE")


def test_node_labels_cover_the_design_topology() -> None:
    expected = {"Jurisdiction", "Act", "Clause", "Indicator", "Amendment", "Finding"}
    assert set(schema.NODE_LABELS) == expected
    # Key identity properties must be present (used by uniqueness constraints).
    assert "clause_id" in schema.NODE_LABELS["Clause"]
    assert "document_id" in schema.NODE_LABELS["Act"]
    assert "id" in schema.NODE_LABELS["Indicator"]
    assert "finding_id" in schema.NODE_LABELS["Finding"]


def test_edge_topology_only_uses_known_labels_and_edges() -> None:
    known_edges = schema.TYPED_EDGES | schema.STRUCTURAL_EDGES
    for start, edge, end in schema.EDGE_TOPOLOGY:
        assert start in schema.NODE_LABELS
        assert end in schema.NODE_LABELS
        assert edge in known_edges


def test_constraints_are_idempotent_and_unique() -> None:
    """Every constraint must use IF NOT EXISTS and assert a UNIQUE key."""
    assert schema.NEO4J_CONSTRAINTS, "expected at least one constraint"
    for stmt in schema.NEO4J_CONSTRAINTS:
        assert "IF NOT EXISTS" in stmt
        assert "IS UNIQUE" in stmt


def test_apply_constraints_runs_every_statement() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def run(self, query: str, /, **_: object) -> None:
            self.queries.append(query)

    session = FakeSession()
    applied = schema.apply_constraints(session)
    assert applied == len(schema.NEO4J_CONSTRAINTS)
    assert session.queries == list(schema.NEO4J_CONSTRAINTS)


def test_schema_cypher_file_matches_constraints() -> None:
    text = schema.SCHEMA_CYPHER_PATH.read_text(encoding="utf-8")
    # Each constraint name in the Python list must appear in the .cypher script.
    for stmt in schema.NEO4J_CONSTRAINTS:
        name = re.search(r"CREATE CONSTRAINT (\w+)", stmt).group(1)  # type: ignore[union-attr]
        assert name in text


# --------------------------------------------------------------------------- #
# PostgreSQL migrations (design.md §6, §7; Requirements 1.5/1.9/1.10/1.11/10.6/13.1)
# --------------------------------------------------------------------------- #

REQUIRED_TABLES = (
    "documents",
    "retrieval_events",
    "portal_failures",
    "review_decisions",
    "corrections",
)


def test_migration_files_discovered_in_numeric_order() -> None:
    files = migrations.migration_files()
    assert files, "expected at least one migration file"
    names = [p.name for p in files]
    assert names == sorted(names, key=lambda n: int(n.split("_", 1)[0]))


def test_all_required_tables_are_created() -> None:
    sql = "\n".join(body for _, body in migrations.read_migrations()).lower()
    for table in REQUIRED_TABLES:
        assert f"create table if not exists {table}" in sql


def test_corrections_table_has_pgvector_embedding() -> None:
    sql = "\n".join(body for _, body in migrations.read_migrations()).lower()
    assert "create extension if not exists vector" in sql
    assert "clause_embedding vector(1024)" in sql
    assert "ivfflat" in sql
    assert "vector_cosine_ops" in sql


def test_dedup_key_and_provenance_constraints_present() -> None:
    sql = "\n".join(body for _, body in migrations.read_migrations()).lower()
    # sha256 is the dedup key (R1.10) and retrieval_events references it (R1.11).
    # Whitespace-tolerant: columns are alignment-padded in the DDL.
    assert re.search(r"sha256\s+char\(64\)\s+unique\s+not\s+null", sql)
    assert re.search(r"references\s+documents\s*\(\s*sha256\s*\)", sql)
    # review decisions are constrained to the four reviewer actions (R10.6).
    assert re.search(
        r"decision\s+in\s*\(\s*'approve',\s*'reject',\s*'flag',\s*'edit'\s*\)", sql
    )


def test_apply_migrations_executes_each_file_and_commits() -> None:
    class FakeCursor:
        def __init__(self, sink: list[str]) -> None:
            self._sink = sink

        def execute(self, query: str, /) -> None:
            self._sink.append(query)

        def close(self) -> None:
            pass

    class FakeConnection:
        def __init__(self) -> None:
            self.executed: list[str] = []
            self.committed = False

        def cursor(self) -> FakeCursor:
            return FakeCursor(self.executed)

        def commit(self) -> None:
            self.committed = True

    conn = FakeConnection()
    applied = migrations.apply_migrations(conn)
    assert applied == [p.name for p in migrations.migration_files()]
    assert len(conn.executed) == len(applied)
    assert conn.committed is True
