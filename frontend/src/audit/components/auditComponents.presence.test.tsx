/**
 * UI presence tests for the side-by-side audit components (task 18.4).
 *
 * These tests render each audit panel in isolation and assert that the mandated
 * pieces of the human-in-the-loop review interface are present in the DOM:
 *
 * - the RDTII indicator detail beside the source evidence text (R10.1);
 * - the approve / reject / flag / edit review controls (R10.3);
 * - the detected cross-references with a "view provision" control (R10.4);
 * - the version timeline with the current version marked (R10.5).
 *
 * They complement `FindingDetail.test.tsx` (which exercises the composite plus
 * its API wiring) by pinning down the per-component render contract that the
 * panels expose, independent of data loading.
 */
import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";

import type {
  Finding,
  ResolvedCrossReference,
  TemporalTimeline,
} from "../types";
import { buildAuditViewModel } from "../viewModel";
import { CrossReferencePanel } from "./CrossReferencePanel";
import { IndicatorPanel } from "./IndicatorPanel";
import { ReviewActions } from "./ReviewActions";
import { SourceEvidencePanel } from "./SourceEvidencePanel";
import { TemporalHistoryPanel } from "./TemporalHistoryPanel";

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
      "An organisation shall not transfer any personal data to a country " +
      "outside Singapore except in accordance with prescribed requirements.",
    verbatim_text_translation: null,
    language: "en",
    reasoning: "Establishes an adequacy-based conditional transfer regime.",
    cross_references: ["Second Schedule"],
    temporal_status: "CURRENT (amended 2020)",
    amendment_note: null,
    discovery_tags: ["cross-border"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: null,
  };
  return { ...base, ...overrides };
}

const REFS: ResolvedCrossReference[] = [
  {
    raw_text: "Second Schedule",
    target_node_id: "clause-99",
    document_title: "PDPA 2012",
    article: null,
    section: "Second Schedule",
    provision_text: "Prescribed conditions for cross-border transfer.",
    resolved: true,
  },
];

const TIMELINE: TemporalTimeline = {
  versions: [
    {
      node_id: "v1",
      label: "Original (2012)",
      effective_date: "2012-01-02",
      status: "SUPERSEDED",
      is_current: false,
    },
    {
      node_id: "v2",
      label: "Amendment (2020)",
      effective_date: "2020-02-01",
      status: "IN_FORCE",
      is_current: true,
    },
  ],
  amendment_note: "Amended by Act 40 of 2020, s.26.",
};

describe("Audit components — indicator + source display (R10.1)", () => {
  it("renders the indicator panel with the RDTII indicator detail", () => {
    const vm = buildAuditViewModel(makeFinding());

    render(
      <IndicatorPanel vm={vm} onReview={vi.fn()} onEdit={vi.fn()} />,
    );

    const panel = screen.getByTestId("indicator-panel");
    expect(panel).toBeInTheDocument();
    expect(within(panel).getByText("Indicator 6.4")).toBeInTheDocument();
    expect(within(panel).getByText("Singapore")).toBeInTheDocument();
    expect(
      within(panel).getByText(/conditional transfer regime/i),
    ).toBeInTheDocument();
  });

  it("renders the source evidence panel with the verbatim quote and provenance", () => {
    const vm = buildAuditViewModel(makeFinding());

    render(<SourceEvidencePanel vm={vm} language="en" />);

    const panel = screen.getByTestId("source-evidence-panel");
    expect(panel).toBeInTheDocument();

    // Verbatim highlight (R10.1) and provenance metadata (R10.2) both present.
    expect(within(panel).getByTestId("verbatim-highlight")).toBeInTheDocument();
    expect(
      within(panel).getByText(/An organisation shall not transfer/i),
    ).toBeInTheDocument();

    const provenance = within(panel).getByTestId("provenance-meta");
    expect(
      within(provenance).getByText("Personal Data Protection Act 2012"),
    ).toBeInTheDocument();
    expect(within(provenance).getByText("a".repeat(64))).toBeInTheDocument();
    expect(
      within(provenance).getByText(/Tier 1 — Primary statute/),
    ).toBeInTheDocument();
  });
});

describe("Audit components — review controls (R10.3)", () => {
  it("renders approve, reject, flag, and edit controls", () => {
    render(
      <ReviewActions indicator="6.4" onReview={vi.fn()} onEdit={vi.fn()} />,
    );

    const actions = screen.getByTestId("review-actions");
    expect(actions).toBeInTheDocument();
    for (const label of ["Approve", "Reject", "Flag", "Edit"]) {
      expect(
        within(actions).getByRole("button", { name: label }),
      ).toBeInTheDocument();
    }
  });
});

describe("Audit components — cross-reference panel (R10.4)", () => {
  it("renders detected cross-references with a view-provision control", () => {
    render(<CrossReferencePanel crossReferences={REFS} />);

    const panel = screen.getByTestId("cross-reference-panel");
    expect(panel).toBeInTheDocument();
    expect(
      within(panel).getByText("PDPA 2012, s. Second Schedule"),
    ).toBeInTheDocument();
    expect(
      within(panel).getByRole("button", { name: /view provision/i }),
    ).toBeEnabled();
  });

  it("still renders the panel when there are no cross-references", () => {
    render(<CrossReferencePanel crossReferences={[]} />);

    const panel = screen.getByTestId("cross-reference-panel");
    expect(panel).toBeInTheDocument();
    expect(
      within(panel).getByText(/No cross-references detected/i),
    ).toBeInTheDocument();
  });
});

describe("Audit components — temporal history panel (R10.5)", () => {
  it("renders the version timeline and marks the current version", () => {
    render(<TemporalHistoryPanel timeline={TIMELINE} />);

    const panel = screen.getByTestId("temporal-history-panel");
    expect(panel).toBeInTheDocument();

    // Both versions appear, ordered oldest → newest.
    expect(within(panel).getByText("Original (2012)")).toBeInTheDocument();
    expect(within(panel).getByText("Amendment (2020)")).toBeInTheDocument();

    // The single current version is explicitly marked (R10.5).
    expect(within(panel).getByText("Current")).toBeInTheDocument();
    expect(
      within(panel).getByText(/Amended by Act 40 of 2020/),
    ).toBeInTheDocument();
  });
});
