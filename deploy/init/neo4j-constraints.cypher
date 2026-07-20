// RDTII-AEGIS Neo4j schema constraints (R7.1, R7.2).
//
// Applied idempotently by the init container at first bring-up. These uniqueness
// constraints back the Evidence Graph node identities described in design.md
// (section "Evidence Graph Schema — Neo4j"). `IF NOT EXISTS` makes re-runs safe.

// Documents are content-addressed by SHA-256.
CREATE CONSTRAINT document_sha256 IF NOT EXISTS
FOR (d:Document) REQUIRE d.sha256 IS UNIQUE;

// Clauses are content-addressed (content_id) within the canonical buffer.
CREATE CONSTRAINT clause_id IF NOT EXISTS
FOR (c:Clause) REQUIRE c.clause_id IS UNIQUE;

// Findings have a stable unique identifier.
CREATE CONSTRAINT finding_id IF NOT EXISTS
FOR (f:Finding) REQUIRE f.finding_id IS UNIQUE;

// RDTII indicators are uniquely keyed by their framework indicator id.
CREATE CONSTRAINT indicator_id IF NOT EXISTS
FOR (i:Indicator) REQUIRE i.id IS UNIQUE;

// Jurisdictions are uniquely keyed (e.g., ISO code / canonical name).
CREATE CONSTRAINT jurisdiction_code IF NOT EXISTS
FOR (j:Jurisdiction) REQUIRE j.code IS UNIQUE;

// Amendments are uniquely identified.
CREATE CONSTRAINT amendment_id IF NOT EXISTS
FOR (a:Amendment) REQUIRE a.amendment_id IS UNIQUE;
