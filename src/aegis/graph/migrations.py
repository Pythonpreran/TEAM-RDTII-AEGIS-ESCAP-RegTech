"""PostgreSQL migration discovery and application.

The relational store backs provenance/dedup, portal failures, human review
decisions, and active-learning corrections (design.md §6, §7). Migration SQL
lives as ordered, idempotent ``.sql`` files under the repository-root
``migrations/`` directory; this module discovers them in numeric order and
applies them.

Kept driver-agnostic on purpose: :func:`apply_migrations` accepts any
DB-API-style connection exposing ``cursor()`` (e.g. ``psycopg.Connection``),
so the init container can apply migrations while unit tests can introspect the
ordered SQL without a live PostgreSQL instance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

#: Repository-root ``migrations/`` directory (``…/src/aegis/graph`` → up 3).
MIGRATIONS_DIR: Path = Path(__file__).resolve().parents[3] / "migrations"


def migration_files(migrations_dir: Path | None = None) -> list[Path]:
    """Return the ``*.sql`` migrations sorted by their leading numeric prefix.

    Files are expected to be named ``NNNN_description.sql``. Sorting by the
    integer prefix (not lexicographically) keeps ordering correct past 9999.
    """
    directory = migrations_dir or MIGRATIONS_DIR
    files = [p for p in directory.glob("*.sql") if p.is_file()]

    def _order(path: Path) -> tuple[int, str]:
        prefix = path.name.split("_", 1)[0]
        try:
            return (int(prefix), path.name)
        except ValueError:
            # Unnumbered files sort last but deterministically by name.
            return (10**9, path.name)

    return sorted(files, key=_order)


def read_migrations(migrations_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return ``(filename, sql)`` pairs in apply order."""
    return [(p.name, p.read_text(encoding="utf-8")) for p in migration_files(migrations_dir)]


class _DBAPIConnection(Protocol):
    """Minimal DB-API 2.0 connection surface used by :func:`apply_migrations`."""

    def cursor(self) -> "_DBAPICursor": ...  # pragma: no cover - protocol
    def commit(self) -> object: ...  # pragma: no cover - protocol


class _DBAPICursor(Protocol):
    def execute(self, query: str, /) -> object: ...  # pragma: no cover - protocol
    def close(self) -> object: ...  # pragma: no cover - protocol


def apply_migrations(
    connection: _DBAPIConnection,
    migrations_dir: Path | None = None,
) -> list[str]:
    """Apply every migration in order against ``connection``.

    Returns the list of applied filenames. Migrations are idempotent
    (``IF NOT EXISTS``), so this is safe to run on every deployment. Each file
    is executed as a single batch and the transaction is committed afterwards.
    """
    applied: list[str] = []
    for name, sql in read_migrations(migrations_dir):
        cursor = connection.cursor()
        try:
            cursor.execute(sql)
        finally:
            cursor.close()
        applied.append(name)
    connection.commit()
    return applied
