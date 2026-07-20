import { describe, expect, it } from "vitest";

import type { Finding } from "./types";
import {
  APPROVAL_BAND_MAX,
  APPROVAL_BAND_MIN,
  buildAuditViewModel,
  buildConfidenceBadge,
  confidenceBand,
  requiresApproval,
} from "./viewModel";

/** A complete, valid POSITIVE finding to clone-and-tweak in tests. */
function makeFinding(overrides: Partial<Finding> = {}): Finding {
  const base: Finding = {
    jurisdiction: "Singapore",
    indicator: "6.4",
    finding: "POSITIVE",
    confidence: 0.94,
    citation: {
      document_title: "Personal Data Protection Act 2012",
      source_url: "https://sso.agc.gov.sg/Act/PDPA2012",
      retrieval_timestamp: "2026-06-15T10:23:00Z",
      document_sha256: "a".repeat(64),
      article: "26",
      section: "1",
      paragraph: null,
      char_offset_start: 45230,
      char_offset_end: 45498,
      authority_tier: 1,
    },
    verbatim_text:
      "An organisation shall not transfer any personal data to a country or " +
      "territory outside Singapore except in accordance with requirements " +
      "prescribed under this Act.",
    verbatim_text_translation: null,
    language: "en",
    reasoning: "Establishes an adequacy-based conditional transfer regime.",
    cross_references: ["Second Schedule", "S.65 Regulations"],
    temporal_status: "CURRENT (amended 2020)",
    amendment_note: null,
    discovery_tags: ["cross-border", "data transfer"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: null,
  };
  return { ...base, ...overrides };
}

describe("buildAuditViewModel — required display fields (R10.2)", () => {
  it("projects every required provenance and indicator field", () => {
    const vm = buildAuditViewModel(makeFinding());

    expect(vm.jurisdiction).toBe("Singapore");
    expect(vm.indicator).toBe("6.4");
    expect(vm.finding).toBe("POSITIVE");
    expect(vm.reasoning).toBe(
      "Establishes an adequacy-based conditional transfer regime.",
    );

    expect(vm.documentTitle).toBe("Personal Data Protection Act 2012");
    expect(vm.article).toBe("26");
    expect(vm.section).toBe("1");
    expect(vm.verbatimQuote).toContain("An organisation shall not transfer");
    expect(vm.sourceUrl).toBe("https://sso.agc.gov.sg/Act/PDPA2012");
    expect(vm.retrievalTimestamp).toBe("2026-06-15T10:23:00Z");
    expect(vm.sha256).toBe("a".repeat(64));
    expect(vm.authorityTier).toBe(1);
    expect(vm.confidence).toBe(0.94);

    expect(vm.crossReferences).toEqual(["Second Schedule", "S.65 Regulations"]);
    expect(vm.temporalStatus).toBe("CURRENT (amended 2020)");
    expect(vm.verificationPath).toEqual({
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    });
  });

  it("carries the English translation when present (R14.4)", () => {
    const vm = buildAuditViewModel(
      makeFinding({
        language: "th",
        verbatim_text_translation: "An English rendering of the Thai clause.",
      }),
    );
    expect(vm.verbatimQuoteTranslation).toBe(
      "An English rendering of the Thai clause.",
    );
  });

  it("normalizes a missing translation to null", () => {
    const finding = makeFinding();
    delete finding.verbatim_text_translation;
    expect(buildAuditViewModel(finding).verbatimQuoteTranslation).toBeNull();
  });

  it("preserves null article/section identifiers", () => {
    const finding = makeFinding();
    finding.citation.article = null;
    finding.citation.section = null;
    const vm = buildAuditViewModel(finding);
    expect(vm.article).toBeNull();
    expect(vm.section).toBeNull();
  });
});

describe("requiresApproval — confidence band [0.6, 0.8] (R10.7)", () => {
  it("is true exactly on the inclusive band boundaries", () => {
    expect(requiresApproval(APPROVAL_BAND_MIN)).toBe(true);
    expect(requiresApproval(APPROVAL_BAND_MAX)).toBe(true);
    expect(requiresApproval(0.7)).toBe(true);
  });

  it("is false just outside the band", () => {
    expect(requiresApproval(0.59)).toBe(false);
    expect(requiresApproval(0.81)).toBe(false);
  });

  it("is false for clearly low and clearly high confidence", () => {
    expect(requiresApproval(0.0)).toBe(false);
    expect(requiresApproval(1.0)).toBe(false);
  });

  it("matches the flag computed by buildAuditViewModel", () => {
    for (const confidence of [0.5, 0.6, 0.7, 0.8, 0.9]) {
      const vm = buildAuditViewModel(makeFinding({ confidence }));
      expect(vm.requiresApproval).toBe(requiresApproval(confidence));
    }
  });
});

describe("confidence badge mapping (R10.7, design §Confidence Display)", () => {
  it("returns amber 'Requires approval' inside the band", () => {
    expect(buildConfidenceBadge(0.6)).toEqual({
      band: "requiresApproval",
      label: "Requires approval",
      color: "amber",
    });
    expect(buildConfidenceBadge(0.8)).toEqual({
      band: "requiresApproval",
      label: "Requires approval",
      color: "amber",
    });
  });

  it("returns green 'High confidence' above the band", () => {
    expect(buildConfidenceBadge(0.81)).toEqual({
      band: "highConfidence",
      label: "High confidence",
      color: "green",
    });
  });

  it("returns gray 'Below threshold' below the band", () => {
    expect(buildConfidenceBadge(0.59)).toEqual({
      band: "rejected",
      label: "Below threshold",
      color: "gray",
    });
  });

  it("classifies bands consistently with requiresApproval", () => {
    expect(confidenceBand(0.3)).toBe("rejected");
    expect(confidenceBand(0.7)).toBe("requiresApproval");
    expect(confidenceBand(0.95)).toBe("highConfidence");
  });
});

describe("export eligibility from sign-off (R10.6, R10.8)", () => {
  it("is not exportable without a recorded sign-off", () => {
    const vm = buildAuditViewModel(makeFinding({ human_signoff: null }));
    expect(vm.humanSignoff).toBeNull();
    expect(vm.isExportable).toBe(false);
  });

  it("is exportable once a sign-off is recorded, even at high confidence", () => {
    const vm = buildAuditViewModel(
      makeFinding({
        confidence: 0.99,
        human_signoff: {
          reviewer_id: "analyst-07",
          decision: "APPROVE",
          timestamp: "2026-06-16T09:00:00Z",
        },
      }),
    );
    expect(vm.isExportable).toBe(true);
    expect(vm.humanSignoff?.reviewer_id).toBe("analyst-07");
  });
});
