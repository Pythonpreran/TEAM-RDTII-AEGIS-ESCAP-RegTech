-- RDTII-AEGIS PostgreSQL baseline migration (R1, R10, R13).
--
-- Applied idempotently by the init container at first bring-up. PostgreSQL is
-- the transactional store for provenance, retrieval events, portal failures,
-- review/sign-off decisions, and human corrections (with pgvector embeddings).
--
-- This is the deployment baseline so the topology comes up clean; the detailed
-- column-level schema is owned by task 2.3 and may extend these tables via
-- later migrations. Every statement is idempotent (IF NOT EXISTS) so re-runs of
-- the init container are safe.

-- pgvector powers semantic retrieval of stored corrections (R13.2).
CREATE EXTENSION IF NOT EXISTS vector;

-- Discovered source documents, content-addressed by SHA-256 (R1.4, R1.10).
CREATE TABLE IF NOT EXISTS documents (
    sha256          TEXT PRIMARY KEY,
    source_url      TEXT NOT NULL,
    title           TEXT,
    jurisdiction    TEXT,
    authority_tier  SMALLINT,
    doc_format      TEXT,
    doc_status      TEXT,
    content         BYTEA,
    provenance      JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Append-only log of each time a document URL was retrieved (R1.11).
CREATE TABLE IF NOT EXISTS retrieval_events (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_sha256 TEXT NOT NULL REFERENCES documents(sha256) ON DELETE CASCADE,
    url             TEXT NOT NULL,
    retrieved_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Per-portal failures recorded so a crawl continues despite a single failure (R1.9).
CREATE TABLE IF NOT EXISTS portal_failures (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    portal        TEXT NOT NULL,
    url           TEXT,
    reason        TEXT NOT NULL,
    occurred_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Human review decisions bound to a finding (R10.6).
CREATE TABLE IF NOT EXISTS review_decisions (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    finding_id    TEXT NOT NULL,
    decision      TEXT NOT NULL,          -- approve | reject | flag | edit
    reviewer      TEXT NOT NULL,
    note          TEXT,
    decided_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- LangGraph pipeline checkpoints: the PipelineState serialized after each node so
-- a run is resumable and replayable with the same fixed seed (R15.3, R15.4).
CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id        TEXT NOT NULL,
    step          INTEGER NOT NULL,        -- monotonically increasing per run
    node          TEXT NOT NULL,           -- the node that produced this state
    state         JSONB NOT NULL,          -- serialized PipelineState
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, step)
);

-- Human corrections used as few-shot examples by the Active Learning Module (R13.1).
CREATE TABLE IF NOT EXISTS corrections (
    id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    clause_text      TEXT NOT NULL,
    original_label   TEXT,
    corrected_label  TEXT NOT NULL,
    jurisdiction     TEXT,
    reviewer         TEXT NOT NULL,
    embedding        vector(1024),         -- BGE-M3 dense dimension
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Indexes supporting the hot lookups described in the design.
CREATE INDEX IF NOT EXISTS retrieval_events_document_idx
    ON retrieval_events (document_sha256);
CREATE INDEX IF NOT EXISTS review_decisions_finding_idx
    ON review_decisions (finding_id);
CREATE INDEX IF NOT EXISTS pipeline_checkpoints_run_idx
    ON pipeline_checkpoints (run_id, step DESC);
