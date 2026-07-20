# PostgreSQL migrations

SQL DDL migrations for the RDTII-AEGIS relational store (provenance, dedup
history, portal failures, human review decisions, and active-learning
corrections with a pgvector embedding).

PostgreSQL is the transactional store around the Neo4j Evidence Graph (the
system of record for findings). See `design.md` §6 (corrections store) and §7
(provenance & audit tables).

## Conventions

- Files are named `NNNN_description.sql` and applied in ascending numeric order.
- Every migration is **idempotent** (`CREATE ... IF NOT EXISTS`) so the init
  container can apply the full set on every one-command bring-up
  (`docker compose up`) without error.

## How they are applied

The deployment init container runs the migrations after PostgreSQL becomes
reachable (alongside `ollama pull` and the Neo4j constraint application). The
ordered list and a programmatic applier live in
`src/aegis/graph/migrations.py`:

```python
from aegis.graph.migrations import apply_migrations
import psycopg

with psycopg.connect(POSTGRES_DSN) as conn:
    apply_migrations(conn)
```

Applying by hand with `psql` works too:

```bash
psql "$POSTGRES_DSN" -f migrations/0001_initial_schema.sql
```

## Requirements traceability

| Table              | Purpose                                  | Requirements      |
| ------------------ | ---------------------------------------- | ----------------- |
| `documents`        | Stored docs keyed by SHA-256 (dedup key) | 1.5, 1.10         |
| `retrieval_events` | Append-only dedup retrieval history      | 1.11              |
| `portal_failures`  | Per-portal crawl failures, crawl resumes | 1.9               |
| `review_decisions` | Human approve/reject/flag/edit decisions | 10.6              |
| `corrections`      | Human label corrections + pgvector embed | 13.1              |
