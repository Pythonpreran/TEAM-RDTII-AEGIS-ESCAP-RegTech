-- RDTII-AEGIS — PostgreSQL initial schema
-- Design references: design.md §6 (Corrections store) and §7 (Provenance & Audit
-- tables). Requirements: 1.5, 1.9, 1.10, 1.11, 10.6, 13.1, 15.
--
-- PostgreSQL is the transactional store for provenance, dedup history, portal
-- failures, human review decisions, and human label corrections (with a
-- pgvector embedding). Neo4j remains the system of record for findings; this
-- schema backs the integrity-critical relational state around it.
--
-- This migration is idempotent (IF NOT EXISTS throughout) so the init container
-- can apply it on every one-command bring-up (design.md "One-command deploy").

-- pgvector extension is required for the corrections.clause_embedding column.
CREATE EXTENSION IF NOT EXISTS vector;

-- --------------------------------------------------------------------------- --
-- Provenance & dedup (Requirement 1.4, 1.5, 1.10, 1.11)
-- --------------------------------------------------------------------------- --

-- One row per stored document. The SHA-256 is the dedup key (R1.10): an
-- identical hash means the content is already stored, so no re-storage occurs.
CREATE TABLE IF NOT EXISTS documents (
    document_id    TEXT PRIMARY KEY,
    sha256         CHAR(64) UNIQUE NOT NULL,    -- dedup key (R1.10)
    source_url     TEXT NOT NULL,
    jurisdiction   TEXT NOT NULL,
    document_type  TEXT NOT NULL,
    authority_tier SMALLINT NOT NULL CHECK (authority_tier IN (1, 2, 3)),  -- R1.7
    stored_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Append-only retrieval history. On a dedup hit the new retrieval is recorded
-- here against the existing stored document instead of re-storing it (R1.11).
CREATE TABLE IF NOT EXISTS retrieval_events (
    id           BIGSERIAL PRIMARY KEY,
    sha256       CHAR(64) NOT NULL REFERENCES documents (sha256) ON DELETE CASCADE,
    source_url   TEXT NOT NULL,
    retrieved_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS retrieval_events_sha256_idx
    ON retrieval_events (sha256);

-- Per-portal crawl failures. The crawler records the failure and continues
-- crawling the remaining portals (R1.9).
CREATE TABLE IF NOT EXISTS portal_failures (
    id        BIGSERIAL PRIMARY KEY,
    url       TEXT NOT NULL,
    failed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    detail    TEXT
);

-- --------------------------------------------------------------------------- --
-- Human-in-the-loop audit (Requirement 10.6)
-- --------------------------------------------------------------------------- --

-- One row per reviewer decision, bound to a finding. `edited_fields` captures
-- the EDIT payload when the reviewer changes a label or text (feeds Active
-- Learning, R13.1).
CREATE TABLE IF NOT EXISTS review_decisions (
    id            BIGSERIAL PRIMARY KEY,
    finding_id    TEXT NOT NULL,
    reviewer_id   TEXT NOT NULL,
    decision      TEXT NOT NULL
                  CHECK (decision IN ('APPROVE', 'REJECT', 'FLAG', 'EDIT')),
    edited_fields JSONB,
    decided_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS review_decisions_finding_idx
    ON review_decisions (finding_id);

-- --------------------------------------------------------------------------- --
-- Active learning corrections (Requirement 13.1)
-- --------------------------------------------------------------------------- --

-- Human label corrections persisted with a pgvector embedding of the clause
-- text. Retrieval is semantic-similarity top-k (cosine) to inject the most
-- relevant corrections as few-shot examples (R13.2, R13.3).
CREATE TABLE IF NOT EXISTS corrections (
    id               BIGSERIAL PRIMARY KEY,
    clause_text      TEXT NOT NULL,
    clause_embedding VECTOR(1024) NOT NULL,   -- BGE-M3 dim, pgvector
    original_label   TEXT NOT NULL,           -- e.g. "6.2"
    corrected_label  TEXT NOT NULL,           -- e.g. "6.4"
    jurisdiction     TEXT NOT NULL,
    reviewer_id      TEXT NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- IVFFlat index for fast approximate cosine-similarity retrieval (R13.2).
CREATE INDEX IF NOT EXISTS corrections_embedding_idx
    ON corrections USING ivfflat (clause_embedding vector_cosine_ops);
