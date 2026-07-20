/**
 * Pure audit view-model assembly for the RDTII-AEGIS Audit UI.
 *
 * `buildAuditViewModel` maps a wire-format {@link Finding} to the flat set of
 * display fields the side-by-side audit view renders (R10.1, R10.2), together
 * with the confidence-aware approval flag (R10.7) and the color-coded
 * confidence badge (design.md §"Confidence Display").
 *
 * The function is intentionally pure and framework-free so the UI logic can be
 * exhaustively property-tested without a browser (Property 34).
 */

import type {
  AuthorityTier,
  Finding,
  FindingType,
  HumanSignoff,
  VerificationPath,
} from "./types";

/** Inclusive lower bound of the "requires approval" confidence band (R10.7). */
export const APPROVAL_BAND_MIN = 0.6;

/** Inclusive upper bound of the "requires approval" confidence band (R10.7). */
export const APPROVAL_BAND_MAX = 0.8;

/**
 * Confidence band a finding falls into (design.md §"Confidence Display", R10.7).
 *
 * - `rejected`        — `< 0.6`; never surfaced (filtered upstream), included
 *                       here so the mapping is total.
 * - `requiresApproval`— `[0.6, 0.8]`; amber badge.
 * - `highConfidence`  — `> 0.8`; green badge (still requires sign-off, R10.8).
 */
export type ConfidenceBand = "rejected" | "requiresApproval" | "highConfidence";

/** Tailwind-ish color tokens for rendering the badge; UI maps these to classes. */
export type BadgeColor = "amber" | "green" | "gray";

/** Display descriptor for the color-coded confidence badge (R10.7). */
export interface ConfidenceBadge {
  band: ConfidenceBand;
  /** Human-readable label shown on the badge. */
  label: string;
  /** Semantic color token used by the badge component. */
  color: BadgeColor;
}

/** Flattened, display-ready projection of a {@link Finding} (R10.1, R10.2, R10.7). */
export interface AuditViewModel {
  // --- Indicator / classification (R10.1) ---
  jurisdiction: string;
  indicator: string;
  finding: FindingType;
  reasoning: string;

  // --- Provenance metadata (R10.2) ---
  documentTitle: string;
  article: string | null;
  section: string | null;
  verbatimQuote: string;
  /** English translation when the source quote is non-English (R14.4). */
  verbatimQuoteTranslation: string | null;
  sourceUrl: string;
  retrievalTimestamp: string;
  sha256: string;
  authorityTier: AuthorityTier;
  confidence: number;

  // --- Confidence-aware review state (R10.7) ---
  /** True iff confidence ∈ [0.6, 0.8] inclusive (R10.7). */
  requiresApproval: boolean;
  confidenceBadge: ConfidenceBadge;

  // --- Supporting panels (R10.4, R10.5) ---
  crossReferences: string[];
  temporalStatus: string;
  verificationPath: VerificationPath;

  // --- Sign-off / export gating (R10.6, R10.8) ---
  humanSignoff: HumanSignoff | null;
  /** A finding is export-eligible iff a human sign-off exists (R8.12, R11.4). */
  isExportable: boolean;
}

/**
 * True iff `confidence` lies in the inclusive approval band [0.6, 0.8] (R10.7).
 */
export function requiresApproval(confidence: number): boolean {
  return confidence >= APPROVAL_BAND_MIN && confidence <= APPROVAL_BAND_MAX;
}

/**
 * Classify a confidence score into its display band
 * (design.md §"Confidence Display", R10.7).
 */
export function confidenceBand(confidence: number): ConfidenceBand {
  if (confidence < APPROVAL_BAND_MIN) {
    return "rejected";
  }
  if (confidence <= APPROVAL_BAND_MAX) {
    return "requiresApproval";
  }
  return "highConfidence";
}

/**
 * Build the color-coded confidence badge for a score (R10.7).
 *
 * - amber "Requires approval" for `[0.6, 0.8]`
 * - green "High confidence" for `> 0.8`
 * - gray "Below threshold" for `< 0.6` (defensive; such findings are filtered
 *   upstream and should not normally reach the UI)
 */
export function buildConfidenceBadge(confidence: number): ConfidenceBadge {
  switch (confidenceBand(confidence)) {
    case "requiresApproval":
      return { band: "requiresApproval", label: "Requires approval", color: "amber" };
    case "highConfidence":
      return { band: "highConfidence", label: "High confidence", color: "green" };
    case "rejected":
    default:
      return { band: "rejected", label: "Below threshold", color: "gray" };
  }
}

/**
 * Assemble the pure {@link AuditViewModel} for a finding (R10.1, R10.2, R10.7).
 *
 * Pulls every required display field out of the nested wire schema, derives the
 * confidence-aware approval flag and badge, and computes export eligibility from
 * the presence of a human sign-off. No I/O, no side effects.
 */
export function buildAuditViewModel(finding: Finding): AuditViewModel {
  const { citation } = finding;
  const signoff = finding.human_signoff ?? null;

  return {
    jurisdiction: finding.jurisdiction,
    indicator: finding.indicator,
    finding: finding.finding,
    reasoning: finding.reasoning,

    documentTitle: citation.document_title,
    article: citation.article,
    section: citation.section,
    verbatimQuote: finding.verbatim_text,
    verbatimQuoteTranslation: finding.verbatim_text_translation ?? null,
    sourceUrl: citation.source_url,
    retrievalTimestamp: citation.retrieval_timestamp,
    sha256: citation.document_sha256,
    authorityTier: citation.authority_tier,
    confidence: finding.confidence,

    requiresApproval: requiresApproval(finding.confidence),
    confidenceBadge: buildConfidenceBadge(finding.confidence),

    crossReferences: finding.cross_references,
    temporalStatus: finding.temporal_status,
    verificationPath: finding.verification_path,

    humanSignoff: signoff,
    isExportable: signoff !== null,
  };
}
