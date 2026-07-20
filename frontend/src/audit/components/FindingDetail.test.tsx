import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";

import { AuditApiClient } from "../api";
import type {
  Finding,
  ResolvedCrossReference,
  TemporalTimeline,
} from "../types";
import { FindingDetail } from "./FindingDetail";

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

/** Build a client whose network methods are stubbed for the given finding. */
function stubClient(finding: Finding) {
  const client = new AuditApiClient({ fetchImpl: vi.fn() });
  vi.spyOn(client, "getFinding").mockResolvedValue(finding);
  vi.spyOn(client, "getCrossReferences").mockResolvedValue(REFS);
  vi.spyOn(client, "getTemporal").mockResolvedValue(TIMELINE);
  return client;
}

describe("FindingDetail — side-by-side audit view (R10.1, R10.2)", () => {
  it("renders indicator detail beside the source evidence and provenance", async () => {
    const finding = makeFinding();
    const client = stubClient(finding);

    render(<FindingDetail findingId="f-1" client={client} />);

    await screen.findByTestId("finding-detail");

    // Indicator detail (left panel).
    const indicator = screen.getByTestId("indicator-panel");
    expect(within(indicator).getByText("Indicator 6.4")).toBeInTheDocument();
    expect(
      within(indicator).getByText(/conditional transfer regime/i),
    ).toBeInTheDocument();

    // Source evidence + verbatim highlight (right panel).
    const source = screen.getByTestId("source-evidence-panel");
    expect(
      within(source).getByText(/An organisation shall not transfer/i),
    ).toBeInTheDocument();

    // Provenance metadata (R10.2): title, section, URL, timestamp, sha, tier.
    const provenance = screen.getByTestId("provenance-meta");
    expect(
      within(provenance).getByText("Personal Data Protection Act 2012"),
    ).toBeInTheDocument();
    expect(
      within(provenance).getByText("https://sso.agc.gov.sg/Act/PDPA2012"),
    ).toBeInTheDocument();
    expect(within(provenance).getByText("a".repeat(64))).toBeInTheDocument();
    expect(
      within(provenance).getByText(/Tier 1 — Primary statute/),
    ).toBeInTheDocument();
  });

  it("renders cross-reference and temporal panels with the current version marked (R10.4, R10.5)", async () => {
    const client = stubClient(makeFinding());
    render(<FindingDetail findingId="f-2" client={client} />);
    await screen.findByTestId("finding-detail");

    const xref = screen.getByTestId("cross-reference-panel");
    expect(
      within(xref).getByRole("button", { name: /view provision/i }),
    ).toBeEnabled();

    const temporal = screen.getByTestId("temporal-history-panel");
    expect(within(temporal).getByText("Current")).toBeInTheDocument();
    expect(
      within(temporal).getByText(/Amended by Act 40 of 2020/),
    ).toBeInTheDocument();
  });
});

describe("FindingDetail — review actions (R10.3, R10.6)", () => {
  it("provides approve/reject/flag/edit controls and persists a decision", async () => {
    const finding = makeFinding();
    const client = stubClient(finding);
    const review = vi.spyOn(client, "review").mockResolvedValue({
      finding_id: "f-3",
      decision: "APPROVE",
      reviewer_id: "analyst-07",
      timestamp: "2026-06-16T09:00:00Z",
    });

    render(<FindingDetail findingId="f-3" client={client} />);
    await screen.findByTestId("finding-detail");

    const actions = screen.getByTestId("review-actions");
    expect(
      within(actions).getByRole("button", { name: "Approve" }),
    ).toBeInTheDocument();
    expect(
      within(actions).getByRole("button", { name: "Reject" }),
    ).toBeInTheDocument();
    expect(
      within(actions).getByRole("button", { name: "Flag" }),
    ).toBeInTheDocument();
    expect(
      within(actions).getByRole("button", { name: "Edit" }),
    ).toBeInTheDocument();

    await fireEvent.click(
      within(actions).getByRole("button", { name: "Approve" }),
    );

    await waitFor(() =>
      expect(review).toHaveBeenCalledWith("f-3", { decision: "APPROVE" }),
    );
    expect(screen.getByText(/Recorded decision:/)).toBeInTheDocument();
  });

  it("sends an EDIT review with the new indicator label (feeds Active Learning, R13.1)", async () => {
    const client = stubClient(makeFinding());
    const review = vi.spyOn(client, "review").mockResolvedValue({
      finding_id: "f-4",
      decision: "EDIT",
      reviewer_id: "analyst-07",
      timestamp: "2026-06-16T09:00:00Z",
    });

    render(<FindingDetail findingId="f-4" client={client} />);
    await screen.findByTestId("finding-detail");

    await fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    const input = screen.getByLabelText("Indicator label");
    fireEvent.change(input, { target: { value: "6.5" } });
    await fireEvent.click(screen.getByRole("button", { name: "Save edit" }));

    await waitFor(() =>
      expect(review).toHaveBeenCalledWith("f-4", {
        decision: "EDIT",
        edits: { indicator: "6.5" },
      }),
    );
  });
});

describe("FindingDetail — mandatory sign-off gates export (R10.8, R8.11)", () => {
  it("disables export until a sign-off is recorded, then enables it", async () => {
    const finding = makeFinding({ human_signoff: null });
    const client = stubClient(finding);
    const signoff = vi.spyOn(client, "signoff").mockResolvedValue({
      reviewer_id: "analyst-07",
      decision: "APPROVE",
      timestamp: "2026-06-16T09:00:00Z",
    });
    const onExport = vi.fn();

    render(
      <FindingDetail findingId="f-5" client={client} onExport={onExport} />,
    );
    await screen.findByTestId("finding-detail");

    const control = screen.getByTestId("signoff-control");
    const exportBtn = within(control).getByRole("button", { name: "Export" });

    // Export is blocked before sign-off (R10.8).
    expect(exportBtn).toBeDisabled();
    expect(
      within(control).getByText(/Not signed off — export is blocked/),
    ).toBeInTheDocument();

    // Sign off.
    await fireEvent.click(
      within(control).getByRole("button", { name: "Sign off" }),
    );
    await waitFor(() => expect(signoff).toHaveBeenCalledWith("f-5", {
      decision: "APPROVE",
    }));

    // Now export is enabled and invokes the handler.
    await waitFor(() => expect(exportBtn).toBeEnabled());
    expect(within(control).getByText(/Signed off by/)).toBeInTheDocument();
    await fireEvent.click(exportBtn);
    expect(onExport).toHaveBeenCalledTimes(1);
  });

  it("does not export and shows a notice when sign-off is missing", async () => {
    const finding = makeFinding({ human_signoff: null });
    const client = stubClient(finding);
    const onExport = vi.fn();

    render(
      <FindingDetail findingId="f-6" client={client} onExport={onExport} />,
    );
    await screen.findByTestId("finding-detail");

    const exportBtn = within(screen.getByTestId("signoff-control")).getByRole(
      "button",
      { name: "Export" },
    );
    // Disabled buttons swallow clicks; the handler must never fire.
    await fireEvent.click(exportBtn);
    expect(onExport).not.toHaveBeenCalled();
  });
});

describe("FindingDetail — confidence-aware approval notice (R10.7)", () => {
  it("shows the requires-approval notice inside the [0.6, 0.8] band", async () => {
    const client = stubClient(makeFinding({ confidence: 0.7 }));
    render(<FindingDetail findingId="f-7" client={client} />);
    await screen.findByTestId("finding-detail");
    expect(
      screen.getByTestId("requires-approval-notice"),
    ).toBeInTheDocument();
  });

  it("omits the notice above the band", async () => {
    const client = stubClient(makeFinding({ confidence: 0.95 }));
    render(<FindingDetail findingId="f-8" client={client} />);
    await screen.findByTestId("finding-detail");
    expect(
      screen.queryByTestId("requires-approval-notice"),
    ).not.toBeInTheDocument();
  });
});
