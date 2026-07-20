import { describe, expect, it, vi } from "vitest";

import { ApiError, AuditApiClient } from "./api";
import type { Finding } from "./types";

/** Build a minimal fetch stub returning a JSON body with the given status. */
function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeFinding(): Finding {
  return {
    jurisdiction: "Singapore",
    indicator: "6.4",
    finding: "POSITIVE",
    confidence: 0.94,
    citation: {
      document_title: "PDPA 2012",
      source_url: "https://sso.agc.gov.sg/Act/PDPA2012",
      retrieval_timestamp: "2026-06-15T10:23:00Z",
      document_sha256: "a".repeat(64),
      article: "26",
      section: "1",
      paragraph: null,
      char_offset_start: 1,
      char_offset_end: 2,
      authority_tier: 1,
    },
    verbatim_text: "An organisation shall not transfer personal data abroad.",
    verbatim_text_translation: null,
    language: "en",
    reasoning: "Conditional transfer regime.",
    cross_references: [],
    temporal_status: "CURRENT",
    amendment_note: null,
    discovery_tags: [],
    verification_path: {
      llm_found: true,
      keyword_baseline_found: true,
      paths_agree: true,
    },
    human_signoff: null,
  };
}

describe("AuditApiClient", () => {
  it("GETs a finding from the versioned path and parses JSON", async () => {
    const finding = makeFinding();
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(finding));
    const client = new AuditApiClient({ baseUrl: "/api/v1", fetchImpl });

    const result = await client.getFinding("f-1");

    expect(result).toEqual(finding);
    expect(fetchImpl).toHaveBeenCalledWith(
      "/api/v1/findings/f-1",
      expect.objectContaining({ headers: expect.any(Object) }),
    );
  });

  it("attaches a bearer token when configured", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse([]));
    const client = new AuditApiClient({ fetchImpl, token: "secret-token" });

    await client.getCrossReferences("f-2");

    const [, init] = fetchImpl.mock.calls[0];
    expect(init.headers.Authorization).toBe("Bearer secret-token");
  });

  it("omits the Authorization header when no token is set", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse([]));
    const client = new AuditApiClient({ fetchImpl });

    await client.getCrossReferences("f-3");

    const [, init] = fetchImpl.mock.calls[0];
    expect(init.headers.Authorization).toBeUndefined();
  });

  it("POSTs a review decision with a JSON body", async () => {
    const review = {
      finding_id: "f-4",
      decision: "APPROVE",
      reviewer_id: "analyst-07",
      timestamp: "2026-06-16T09:00:00Z",
    };
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(review));
    const client = new AuditApiClient({ fetchImpl });

    const result = await client.review("f-4", { decision: "APPROVE" });

    expect(result).toEqual(review);
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe("/api/v1/findings/f-4/review");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ decision: "APPROVE" });
  });

  it("POSTs a sign-off and returns the recorded HumanSignoff", async () => {
    const signoff = {
      reviewer_id: "analyst-07",
      decision: "APPROVE",
      timestamp: "2026-06-16T09:00:00Z",
    };
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(signoff));
    const client = new AuditApiClient({ fetchImpl });

    const result = await client.signoff("f-5");

    expect(result).toEqual(signoff);
    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/findings/f-5/signoff");
  });

  it("throws ApiError carrying status and structured detail on failure", async () => {
    const fetchImpl = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(
          jsonResponse({ error: "not found", detail: "no such finding" }, 404),
        ),
      );
    const client = new AuditApiClient({ fetchImpl });

    const caught = await client.getFinding("missing").catch((err) => err);

    expect(caught).toBeInstanceOf(ApiError);
    expect(caught).toMatchObject({
      name: "ApiError",
      status: 404,
      message: "not found",
      detail: "no such finding",
    });
  });

  it("encodes finding ids that contain URL-significant characters", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(makeFinding()));
    const client = new AuditApiClient({ fetchImpl });

    await client.getFinding("a/b 7");

    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/findings/a%2Fb%207");
  });
});
