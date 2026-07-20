/**
 * Wire-format types for the RDTII-AEGIS Audit UI.
 *
 * These mirror the canonical export-facing finding schema produced by the
 * backend (`src/aegis/models/finding.py`, design.md §"Example JSON instance").
 * Keeping a faithful, framework-free representation here lets the pure
 * view-model assembly (`buildAuditViewModel`) be tested without a browser.
 */

/** Source authority classification (R1.7): 1 = statute, 2 = regulation, 3 = guideline. */
export type AuthorityTier = 1 | 2 | 3;

/** The kind of classification result a finding represents (R3.3, R3.8, R6.5). */
export type FindingType = "POSITIVE" | "NO_EVIDENCE" | "NO_EVIDENCE_FOUND";

/** A reviewer decision recorded against a finding (R10.6). */
export type ReviewDecision = "APPROVE" | "REJECT" | "FLAG" | "EDIT";

/**
 * An exact, traceable citation into a stored source document (R3.4, R11.3,
 * R15.1). Character offsets refer to the canonical normalized buffer and the
 * SHA-256 binds the citation to the exact stored content.
 */
export interface Citation {
  document_title: string;
  source_url: string;
  /** ISO-8601 retrieval timestamp. */
  retrieval_timestamp: string;
  /** 64-char lowercase hex SHA-256 digest of the source document. */
  document_sha256: string;
  article: string | null;
  section: string | null;
  paragraph: string | null;
  char_offset_start: number;
  char_offset_end: number;
  authority_tier: AuthorityTier;
}

/** Dual-path verification outcome recorded for every finding (R8.4, R15.5). */
export interface VerificationPath {
  llm_found: boolean;
  keyword_baseline_found: boolean;
  paths_agree: boolean;
}

/** A recorded human-reviewer sign-off — the single export chokepoint (R8.11, R10.6). */
export interface HumanSignoff {
  reviewer_id: string;
  decision: ReviewDecision;
  /** ISO-8601 sign-off timestamp. */
  timestamp: string;
}

/**
 * A verified, export-facing finding (R11.5 — canonical citation schema), as
 * delivered to the Audit UI. `human_signoff` is `null` until a reviewer signs
 * off, at which point the finding becomes eligible for export (R8.12, R11.4).
 */
export interface Finding {
  jurisdiction: string;
  /** RDTII indicator identifier, e.g. "6.4". */
  indicator: string;
  finding: FindingType;
  /** Confidence score in [0, 1] (R3.3). */
  confidence: number;
  citation: Citation;
  /** Original-language verbatim quote (>=20 words for POSITIVE; R3.4, R14.3). */
  verbatim_text: string;
  /** English rendering for non-English findings (R14.4). */
  verbatim_text_translation?: string | null;
  /** ISO 639-1 language of `verbatim_text` (R14.1). */
  language?: string;
  /** One-sentence reasoning statement (R3.5). */
  reasoning: string;
  cross_references: string[];
  /** e.g. "CURRENT (amended 2020)". */
  temporal_status: string;
  amendment_note?: string | null;
  discovery_tags: string[];
  verification_path: VerificationPath;
  human_signoff?: HumanSignoff | null;
}

/**
 * In-force status of a document/provision version (R5.4-R5.6), mirroring the
 * backend `DocStatus` enum (`src/aegis/models/enums.py`).
 */
export type DocStatus =
  | "IN_FORCE"
  | "NOT_YET_IN_FORCE"
  | "SUPERSEDED"
  | "REPEALED";

/**
 * A cross-reference detected in a finding's clause and resolved against the
 * evidence graph (R4.1-R4.4), as returned by
 * `GET /api/v1/findings/{id}/cross-references`.
 *
 * `resolved` is `false` (and `provision_text` `null`) when the referenced
 * provision has not yet been discovered/linked; the UI still lists it but the
 * "View provision" control is disabled (R10.4).
 */
export interface ResolvedCrossReference {
  /** The citation text exactly as detected in the source clause. */
  raw_text: string;
  /** Evidence-graph node id of the resolved provision, or `null` if unresolved. */
  target_node_id: string | null;
  document_title: string | null;
  article: string | null;
  section: string | null;
  /** Verbatim text of the referenced provision, or `null` if not yet resolved. */
  provision_text: string | null;
  resolved: boolean;
}

/**
 * One version of a provision in its temporal timeline (R5.2, R5.3), as returned
 * by `GET /api/v1/findings/{id}/temporal`.
 */
export interface TemporalVersion {
  /** Evidence-graph node id of this version. */
  node_id: string;
  /** Human-readable label, e.g. "Original (2012)" or "Amendment (2020)". */
  label: string;
  /** ISO-8601 date this version took effect, or `null` if unknown. */
  effective_date: string | null;
  status: DocStatus;
  /** True for the single current effective version (R5.2). */
  is_current: boolean;
}

/**
 * The version timeline for a finding's cited provision (R10.5), as returned by
 * `GET /api/v1/findings/{id}/temporal`. Versions are ordered oldest → newest;
 * exactly one is marked `is_current`.
 */
export interface TemporalTimeline {
  versions: TemporalVersion[];
  /** Amendment note attached to the finding, if any (R5.7). */
  amendment_note: string | null;
}

/** Request body for `POST /api/v1/findings/{id}/review` (R10.3, R10.6). */
export interface ReviewRequest {
  decision: ReviewDecision;
  /**
   * Optional label/field edits applied to the finding. An `indicator` edit
   * additionally feeds the Active Learning Module (R13.1).
   */
  edits?: Record<string, string> | null;
}

/** Response from `POST /api/v1/findings/{id}/review` (R10.6). */
export interface ReviewResult {
  finding_id: string;
  decision: ReviewDecision;
  reviewer_id: string;
  /** ISO-8601 timestamp the decision was persisted. */
  timestamp: string;
}

/** Request body for `POST /api/v1/findings/{id}/signoff` (R8.11, R10.8). */
export interface SignoffRequest {
  /** Sign-off carries an explicit reviewer decision (defaults to APPROVE). */
  decision?: ReviewDecision;
}
