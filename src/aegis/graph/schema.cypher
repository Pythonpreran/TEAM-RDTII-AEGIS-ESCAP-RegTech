// RDTII-AEGIS — Neo4j Evidence Graph schema (design.md §4, Requirements 7.1, 7.2)
//
// Applied at deploy time by the init container after Neo4j becomes reachable
// (design.md "One-command deploy"). Every statement is idempotent via
// `IF NOT EXISTS`, so re-running on each bring-up is safe.
//
// Node labels (with property keys):
//   (:Jurisdiction {name, region})
//   (:Act {document_id, title, source_url, sha256, authority_tier,
//          enactment_date, last_amended_date, status})
//   (:Clause {clause_id, document_id, path, text, language,
//             char_offset_start, char_offset_end})
//   (:Indicator {id, framework, pillar, name, definition})
//   (:Amendment {amendment_id, amend_date, source_sha256})
//   (:Finding {finding_id, indicator_id, finding_type, confidence, verbatim_text,
//              temporal_status, human_signoff_reviewer, human_signoff_decision,
//              human_signoff_ts, llm_found, keyword_found, paths_agree})
//
// Typed edges (R7.2 — exactly five) plus structural edges:
//   (:Jurisdiction)-[:HAS_LAW]->(:Act)
//   (:Act)-[:CONTAINS]->(:Clause)
//   (:Clause)-[:SUPPORTS]->(:Indicator)
//   (:Clause)-[:CONTRADICTS]->(:Indicator)
//   (:Amendment)-[:AMENDS]->(:Clause)
//   (:Clause)-[:REFERENCES]->(:Clause)
//   (:Clause)-[:SUPERSEDES]->(:Clause)
//   (:Finding)-[:ABOUT]->(:Indicator)
//   (:Finding)-[:CITES]->(:Clause)

// --- Uniqueness constraints --------------------------------------------------

CREATE CONSTRAINT clause_id IF NOT EXISTS
  FOR (c:Clause) REQUIRE c.clause_id IS UNIQUE;

CREATE CONSTRAINT act_id IF NOT EXISTS
  FOR (a:Act) REQUIRE a.document_id IS UNIQUE;

CREATE CONSTRAINT indicator_id IF NOT EXISTS
  FOR (i:Indicator) REQUIRE i.id IS UNIQUE;

CREATE CONSTRAINT finding_id IF NOT EXISTS
  FOR (f:Finding) REQUIRE f.finding_id IS UNIQUE;

CREATE CONSTRAINT jurisdiction_name IF NOT EXISTS
  FOR (j:Jurisdiction) REQUIRE j.name IS UNIQUE;
