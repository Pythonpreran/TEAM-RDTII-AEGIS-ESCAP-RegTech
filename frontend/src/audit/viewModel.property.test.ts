/**
 * Property-based test (fast-check) for the pure audit view-model.
 *
 * Feature: rdtii-aegis, Property 34
 *
 * Property 34: Audit view-model is complete and confidence-aware.
 * *For any* Finding, `buildAuditViewModel` includes the document title, article
 * and section identifiers, verbatim quote, source URL, retrieval timestamp,
 * SHA-256 hash, authority tier, and confidence score; and its
 * `requiresApproval` flag is true if and only if the confidence lies in
 * [0.6, 0.8].
 *
 * Validates: Requirements 10.2, 10.7
 */

import fc from "fast-check";
import { describe, expect, it } from "vitest";

import type {
  AuthorityTier,
  Citation,
  Finding,
  FindingType,
  HumanSignoff,
  ReviewDecision,
  VerificationPath,
} from "./types";
import {
  APPROVAL_BAND_MAX,
  APPROVAL_BAND_MIN,
  buildAuditViewModel,
} from "./viewModel";

const NUM_RUNS = 100;

/** Arbitrary 64-char lowercase hex SHA-256 digest. */
const sha256Arb: fc.Arbitrary<string> = fc
  .array(fc.integer({ min: 0, max: 15 }), { minLength: 64, maxLength: 64 })
  .map((nibbles) => nibbles.map((n) => n.toString(16)).join(""));

const authorityTierArb: fc.Arbitrary<AuthorityTier> = fc.constantFrom<
  AuthorityTier
>(1, 2, 3);

const findingTypeArb: fc.Arbitrary<FindingType> = fc.constantFrom<FindingType>(
  "POSITIVE",
  "NO_EVIDENCE",
  "NO_EVIDENCE_FOUND",
);

const reviewDecisionArb: fc.Arbitrary<ReviewDecision> = fc.constantFrom<
  ReviewDecision
>("APPROVE", "REJECT", "FLAG", "EDIT");

/** ISO-8601-ish timestamp string. */
const timestampArb: fc.Arbitrary<string> = fc
  .date({ min: new Date("2000-01-01T00:00:00Z"), max: new Date("2100-01-01T00:00:00Z") })
  .map((d) => d.toISOString());

const verificationPathArb: fc.Arbitrary<VerificationPath> = fc.record({
  llm_found: fc.boolean(),
  keyword_baseline_found: fc.boolean(),
  paths_agree: fc.boolean(),
});

const citationArb: fc.Arbitrary<Citation> = fc.record({
  document_title: fc.string(),
  source_url: fc.webUrl(),
  retrieval_timestamp: timestampArb,
  document_sha256: sha256Arb,
  article: fc.option(fc.string(), { nil: null }),
  section: fc.option(fc.string(), { nil: null }),
  paragraph: fc.option(fc.string(), { nil: null }),
  char_offset_start: fc.nat(),
  char_offset_end: fc.nat(),
  authority_tier: authorityTierArb,
});

const signoffArb: fc.Arbitrary<HumanSignoff> = fc.record({
  reviewer_id: fc.string({ minLength: 1 }),
  decision: reviewDecisionArb,
  timestamp: timestampArb,
});

/**
 * Smart Finding generator: confidence is drawn across the full [0, 1] range
 * and deliberately seeded with the [0.6, 0.8] band boundaries so the iff
 * assertion is exercised on and around the threshold.
 */
const findingArb: fc.Arbitrary<Finding> = fc.record({
  jurisdiction: fc.string(),
  indicator: fc.string({ minLength: 1 }),
  finding: findingTypeArb,
  confidence: fc.oneof(
    fc.double({ min: 0, max: 1, noNaN: true, noDefaultInfinity: true }),
    fc.constantFrom(
      0,
      APPROVAL_BAND_MIN,
      APPROVAL_BAND_MAX,
      0.5999999999,
      0.7,
      0.8000000001,
      1,
    ),
  ),
  citation: citationArb,
  verbatim_text: fc.string(),
  verbatim_text_translation: fc.option(fc.string(), { nil: null }),
  language: fc.constantFrom("en", "th", "pt", "hi"),
  reasoning: fc.string(),
  cross_references: fc.array(fc.string()),
  temporal_status: fc.string(),
  amendment_note: fc.option(fc.string(), { nil: null }),
  discovery_tags: fc.array(fc.string()),
  verification_path: verificationPathArb,
  human_signoff: fc.option(signoffArb, { nil: null }),
});

describe("Property 34: Audit view-model is complete and confidence-aware", () => {
  it("(a) projects every required display field for any Finding", () => {
    fc.assert(
      fc.property(findingArb, (finding) => {
        const vm = buildAuditViewModel(finding);

        // Indicator / classification detail (R10.1).
        expect(vm.jurisdiction).toBe(finding.jurisdiction);
        expect(vm.indicator).toBe(finding.indicator);
        expect(vm.finding).toBe(finding.finding);
        expect(vm.reasoning).toBe(finding.reasoning);

        // Required provenance display fields (R10.2). Each key must be present;
        // article/section may legitimately be null but the key still exists.
        expect(vm.documentTitle).toBe(finding.citation.document_title);
        expect(vm).toHaveProperty("article");
        expect(vm.article).toBe(finding.citation.article);
        expect(vm).toHaveProperty("section");
        expect(vm.section).toBe(finding.citation.section);
        expect(vm.verbatimQuote).toBe(finding.verbatim_text);
        expect(vm.sourceUrl).toBe(finding.citation.source_url);
        expect(vm.retrievalTimestamp).toBe(finding.citation.retrieval_timestamp);
        expect(vm.sha256).toBe(finding.citation.document_sha256);
        expect(vm.authorityTier).toBe(finding.citation.authority_tier);
        expect(typeof vm.confidence).toBe("number");
        expect(vm.confidence).toBe(finding.confidence);

        // Confidence badge is always assembled (R10.7).
        expect(vm.confidenceBadge).toBeDefined();
        expect(vm.confidenceBadge.band).toBeDefined();
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("(b) requiresApproval is true iff confidence ∈ [0.6, 0.8]", () => {
    fc.assert(
      fc.property(findingArb, (finding) => {
        const vm = buildAuditViewModel(finding);
        const inBand =
          finding.confidence >= APPROVAL_BAND_MIN &&
          finding.confidence <= APPROVAL_BAND_MAX;
        expect(vm.requiresApproval).toBe(inBand);
      }),
      { numRuns: NUM_RUNS },
    );
  });
});
