/**
 * Mock data for the AEGIS Audit UI demo mode.
 * Used when no backend is running — provides realistic findings for screenshots/demos.
 */
import type {
  Finding,
  ResolvedCrossReference,
  TemporalTimeline,
  ReviewResult,
  HumanSignoff,
  ReviewDecision,
} from "./types";
import type { AuditApiClient } from "./api";

const MOCK_FINDINGS: Record<string, Finding> = {
  "f-00421": {
    jurisdiction: "Malaysia",
    indicator: "P6-I1",
    finding: "POSITIVE",
    confidence: 0.93,
    citation: {
      document_title: "Personal Data Protection Act 2010 (Act 709)",
      source_url: "https://lom.agc.gov.my/ilims/upload/portal/akta/outputaktap/1709_1.pdf",
      retrieval_timestamp: "2026-07-18T14:32:00Z",
      document_sha256: "a3f8b2c1d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1",
      article: "Section 129",
      section: "Part III — Transfer of Personal Data to Places Outside Malaysia",
      paragraph: "(1)",
      char_offset_start: 28450,
      char_offset_end: 28692,
      authority_tier: 1,
    },
    verbatim_text:
      "A data user shall not transfer any personal data of a data subject to a place outside Malaysia unless to that country or to a place that has been specified by the Minister, upon the recommendation of the Commissioner, by notification published in the Gazette.",
    verbatim_text_translation: null,
    language: "en",
    reasoning:
      "Section 129(1) establishes a baseline prohibition on cross-border transfer of personal data. The default position is restriction — transfers are only permitted to Minister-approved destinations. This maps directly to P6-I1 (ban on data transfer / local processing requirements) as it creates a conditional cross-border data flow regime.",
    cross_references: ["Section 2 — Interpretation", "Section 45 — Commissioner's Powers"],
    temporal_status: "CURRENT (amended 2024)",
    amendment_note: "Section 129 amended by Act A1645 (2024) expanding Commissioner powers.",
    discovery_tags: ["NEW"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: null,
  },
  "f-00420": {
    jurisdiction: "Singapore",
    indicator: "P7-I3",
    finding: "POSITIVE",
    confidence: 0.87,
    citation: {
      document_title: "Personal Data Protection Act 2012 (No. 26 of 2012)",
      source_url: "https://sso.agc.gov.sg/Act/PDPA2012",
      retrieval_timestamp: "2026-07-18T13:45:00Z",
      document_sha256: "b4c9d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0",
      article: "Section 24",
      section: "Part IV — Collection, Use and Disclosure of Personal Data",
      paragraph: "(1)-(3)",
      char_offset_start: 15200,
      char_offset_end: 15580,
      authority_tier: 1,
    },
    verbatim_text:
      "An organisation shall designate one or more individuals to be responsible as data protection officers for ensuring that the organisation complies with this Act. The organisation shall make available to the public the contact information of at least one of its data protection officers.",
    verbatim_text_translation: null,
    language: "en",
    reasoning:
      "Section 24 mandates the appointment of Data Protection Officers (DPOs) and requires their contact details to be publicly accessible. This directly satisfies P7-I3 (DPO/DPIA requirements).",
    cross_references: ["Section 11 — Consent", "Fourth Schedule"],
    temporal_status: "CURRENT (amended 2021)",
    amendment_note: "Amended by Personal Data Protection (Amendment) Act 2020.",
    discovery_tags: ["KNOWN"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: null,
  },
  "f-00419": {
    jurisdiction: "Australia",
    indicator: "P6-I4",
    finding: "POSITIVE",
    confidence: 0.72,
    citation: {
      document_title: "Privacy Act 1988 (Cth)",
      source_url: "https://www.legislation.gov.au/C2004A03712/latest/text",
      retrieval_timestamp: "2026-07-18T12:10:00Z",
      document_sha256: "c5d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0",
      article: "Australian Privacy Principle 8",
      section: "Schedule 1 — Australian Privacy Principles",
      paragraph: "8.1",
      char_offset_start: 42100,
      char_offset_end: 42450,
      authority_tier: 1,
    },
    verbatim_text:
      "Before an APP entity discloses personal information about an individual to a person who is not in Australia or an external Territory, the entity must take such steps as are reasonable in the circumstances to ensure that the overseas recipient does not breach the Australian Privacy Principles.",
    verbatim_text_translation: null,
    language: "en",
    reasoning:
      "APP 8.1 establishes a conditional cross-border disclosure regime — entities may transfer data overseas only if they take reasonable steps to ensure the recipient complies with APPs. This maps to P6-I4 (conditional flow regimes / adequacy).",
    cross_references: ["APP 6 — Use or disclosure", "Section 16C — Enforcement"],
    temporal_status: "CURRENT (amended 2022)",
    amendment_note: "Updated by Privacy Legislation Amendment (Enforcement and Other Measures) Act 2022.",
    discovery_tags: ["NEW"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: false,
      paths_agree: false,
    },
    human_signoff: null,
  },
  "f-00418": {
    jurisdiction: "Malaysia",
    indicator: "P7-I2",
    finding: "POSITIVE",
    confidence: 0.88,
    citation: {
      document_title: "Personal Data Protection Act 2010 (Act 709)",
      source_url: "https://lom.agc.gov.my/ilims/upload/portal/akta/outputaktap/1709_1.pdf",
      retrieval_timestamp: "2026-07-18T11:55:00Z",
      document_sha256: "a3f8b2c1d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1",
      article: "Section 10",
      section: "Part II — Personal Data Protection Principles",
      paragraph: "(1)-(2)",
      char_offset_start: 8200,
      char_offset_end: 8520,
      authority_tier: 1,
    },
    verbatim_text:
      "A data user shall not keep personal data processed for any purpose longer than is necessary for the fulfilment of that purpose. A data user shall take all reasonable steps to ensure that all personal data is destroyed or permanently deleted if it is no longer required for the purpose for which it was to be processed.",
    verbatim_text_translation: null,
    language: "en",
    reasoning:
      "Section 10 (Retention Principle) establishes a mandatory minimum standard for data retention — data must not be kept longer than necessary and must be destroyed when no longer needed. Maps to P7-I2 (minimum data retention period requirements).",
    cross_references: ["Section 7 — General Principle"],
    temporal_status: "CURRENT (original 2010)",
    amendment_note: null,
    discovery_tags: ["KNOWN"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: {
      reviewer_id: "analyst-01",
      decision: "APPROVE",
      timestamp: "2026-07-18T12:30:00Z",
    },
  },
  "f-00417": {
    jurisdiction: "Singapore",
    indicator: "P6-I5",
    finding: "NO_EVIDENCE_FOUND",
    confidence: 0.81,
    citation: {
      document_title: "Comprehensive corpus scan — Singapore",
      source_url: "https://sso.agc.gov.sg",
      retrieval_timestamp: "2026-07-18T10:20:00Z",
      document_sha256: "0000000000000000000000000000000000000000000000000000000000000000",
      article: null,
      section: null,
      paragraph: null,
      char_offset_start: 0,
      char_offset_end: 0,
      authority_tier: 1,
    },
    verbatim_text:
      "[NEGATIVE EVIDENCE] Exhaustive search across 14 Singapore statutes and 3 subsidiary instruments found no provision indicating Singapore is NOT party to a binding cross-border data transfer agreement. Singapore participates in APEC CBPR and ASEAN Framework on Digital Data Governance.",
    verbatim_text_translation: null,
    language: "en",
    reasoning:
      "No evidence found that Singapore lacks participation in binding data transfer agreements. Singapore is an active participant in APEC CBPR, DEPA, and ASEAN frameworks — therefore P6-I5 (not in binding data transfer agreement) scores as absence confirmed.",
    cross_references: [],
    temporal_status: "CURRENT",
    amendment_note: null,
    discovery_tags: ["KNOWN"],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: {
      reviewer_id: "analyst-01",
      decision: "APPROVE",
      timestamp: "2026-07-18T11:00:00Z",
    },
  },
};

const MOCK_CROSS_REFS: Record<string, ResolvedCrossReference[]> = {
  "f-00421": [
    {
      raw_text: "Section 2 — Interpretation",
      target_node_id: "node-pdpa-my-s2",
      document_title: "Personal Data Protection Act 2010",
      article: "Section 2",
      section: "Part I",
      provision_text: "\"Personal data\" means any information in respect of commercial transactions, which— (a) is being processed wholly or partly by means of equipment operating automatically in response to instructions given for that purpose...",
      resolved: true,
    },
    {
      raw_text: "Section 45 — Commissioner's Powers",
      target_node_id: "node-pdpa-my-s45",
      document_title: "Personal Data Protection Act 2010",
      article: "Section 45",
      section: "Part IV",
      provision_text: "The Commissioner shall have the power to issue enforcement notices, conduct investigations, and impose administrative fines for non-compliance with this Act.",
      resolved: true,
    },
  ],
  "f-00420": [
    {
      raw_text: "Section 11 — Consent",
      target_node_id: "node-pdpa-sg-s11",
      document_title: "Personal Data Protection Act 2012",
      article: "Section 11",
      section: "Part III",
      provision_text: null,
      resolved: false,
    },
  ],
  "f-00419": [
    {
      raw_text: "APP 6 — Use or disclosure",
      target_node_id: "node-privacy-au-app6",
      document_title: "Privacy Act 1988",
      article: "APP 6",
      section: "Schedule 1",
      provision_text: "If an APP entity holds personal information about an individual that was collected for a particular purpose, the entity must not use or disclose the information for another purpose unless an exception applies.",
      resolved: true,
    },
  ],
};

const MOCK_TEMPORAL: Record<string, TemporalTimeline> = {
  "f-00421": {
    versions: [
      { node_id: "v1", label: "Original (2010)", effective_date: "2010-06-10", status: "SUPERSEDED", is_current: false },
      { node_id: "v2", label: "Amendment (2016)", effective_date: "2016-11-15", status: "SUPERSEDED", is_current: false },
      { node_id: "v3", label: "Amendment (2024)", effective_date: "2024-03-01", status: "IN_FORCE", is_current: true },
    ],
    amendment_note: "Section 129 amended by Act A1645 (2024) expanding Commissioner powers for cross-border transfer approvals.",
  },
  "f-00420": {
    versions: [
      { node_id: "v1", label: "Original (2012)", effective_date: "2012-10-15", status: "SUPERSEDED", is_current: false },
      { node_id: "v2", label: "Amendment (2021)", effective_date: "2021-02-01", status: "IN_FORCE", is_current: true },
    ],
    amendment_note: "Amended by Personal Data Protection (Amendment) Act 2020, effective 1 Feb 2021.",
  },
  "f-00419": {
    versions: [
      { node_id: "v1", label: "Original (1988)", effective_date: "1988-12-01", status: "SUPERSEDED", is_current: false },
      { node_id: "v2", label: "APP Schedule (2014)", effective_date: "2014-03-12", status: "SUPERSEDED", is_current: false },
      { node_id: "v3", label: "Amendment (2022)", effective_date: "2022-12-13", status: "IN_FORCE", is_current: true },
    ],
    amendment_note: "Privacy Legislation Amendment (Enforcement and Other Measures) Act 2022 strengthened APP 8.",
  },
};

/**
 * Creates a mock API client that returns demo data without network requests.
 * Use this when no backend is available (demo/screenshot mode).
 */
export function createMockClient(): AuditApiClient {
  const mockClient = {
    async getFinding(findingId: string): Promise<Finding> {
      await delay(300);
      const finding = MOCK_FINDINGS[findingId];
      if (!finding) {
        throw new Error(`Finding "${findingId}" not found in demo data.`);
      }
      return { ...finding };
    },

    async getCrossReferences(findingId: string): Promise<ResolvedCrossReference[]> {
      await delay(200);
      return MOCK_CROSS_REFS[findingId] ?? [];
    },

    async getTemporal(findingId: string): Promise<TemporalTimeline> {
      await delay(150);
      return MOCK_TEMPORAL[findingId] ?? { versions: [], amendment_note: null };
    },

    async review(findingId: string, request: { decision: ReviewDecision }): Promise<ReviewResult> {
      await delay(200);
      return {
        finding_id: findingId,
        decision: request.decision,
        reviewer_id: "demo-reviewer",
        timestamp: new Date().toISOString(),
      };
    },

    async signoff(findingId: string): Promise<HumanSignoff> {
      await delay(250);
      const signoff: HumanSignoff = {
        reviewer_id: "demo-reviewer",
        decision: "APPROVE",
        timestamp: new Date().toISOString(),
      };
      // Update the mock finding in place
      if (MOCK_FINDINGS[findingId]) {
        MOCK_FINDINGS[findingId].human_signoff = signoff;
      }
      return signoff;
    },
  };

  return mockClient as unknown as AuditApiClient;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
