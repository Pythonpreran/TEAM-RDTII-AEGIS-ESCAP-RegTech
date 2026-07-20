/**
 * Typed REST client for the RDTII-AEGIS Audit UI (design.md §"API Design").
 *
 * The Audit UI's sole backend contract is the FastAPI REST layer, reverse-
 * proxied under `/api/v1` (see `frontend/nginx.conf`). This module wraps the
 * finding-detail read endpoints and the two audit-action write endpoints used
 * by {@link FindingDetail}:
 *
 * - `GET  /findings/{id}`                  — finding detail (R10.1, R10.2)
 * - `GET  /findings/{id}/cross-references` — resolved cross-references (R10.4)
 * - `GET  /findings/{id}/temporal`         — version timeline (R10.5)
 * - `POST /findings/{id}/review`           — approve/reject/flag/edit (R10.3, R10.6)
 * - `POST /findings/{id}/signoff`          — mandatory sign-off, gates export (R10.8)
 *
 * Authentication uses a bearer token taken from the authenticated principal
 * (design.md §"API Design"); reviewer identity is recorded server-side on every
 * decision. The client only attaches the token when one is configured.
 */

import type {
  Finding,
  ResolvedCrossReference,
  ReviewRequest,
  ReviewResult,
  SignoffRequest,
  HumanSignoff,
  TemporalTimeline,
} from "./types";

/** Base path for the versioned REST API, proxied to the FastAPI backend. */
export const API_BASE = "/api/v1";

/** An error carrying the HTTP status and any structured `{error, detail}` body. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string | null;

  constructor(message: string, status: number, detail: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

/** Optional configuration for the API client (bearer token, fetch impl, base). */
export interface ApiClientOptions {
  /** Bearer token for `Authorization`; omitted from requests when absent. */
  token?: string | null;
  /** Override the base path (mainly for tests). Defaults to {@link API_BASE}. */
  baseUrl?: string;
  /** Injectable `fetch` (defaults to the global) to keep the client testable. */
  fetchImpl?: typeof fetch;
}

function authHeaders(token?: string | null): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * Parse a JSON response, raising {@link ApiError} on non-2xx status. Honors the
 * structured `{error, detail}` body the backend returns on failures
 * (design.md §"API Design").
 */
async function parseJson<T>(response: Response): Promise<T> {
  const text = await response.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }

  if (!response.ok) {
    const record = (body ?? {}) as { error?: string; detail?: string };
    const message = record.error ?? `Request failed with status ${response.status}`;
    throw new ApiError(message, response.status, record.detail ?? null);
  }

  return body as T;
}

/**
 * REST client bound to a base URL and optional bearer token. A single instance
 * is created per app session (see {@link createApiClient}).
 */
export class AuditApiClient {
  private readonly baseUrl: string;
  private readonly token: string | null;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ApiClientOptions = {}) {
    this.baseUrl = options.baseUrl ?? API_BASE;
    this.token = options.token ?? null;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private url(path: string): string {
    return `${this.baseUrl}${path}`;
  }

  /** Fetch a single finding's detail (R10.1, R10.2, R15.2). */
  async getFinding(findingId: string): Promise<Finding> {
    const response = await this.fetchImpl(
      this.url(`/findings/${encodeURIComponent(findingId)}`),
      { headers: { Accept: "application/json", ...authHeaders(this.token) } },
    );
    const envelope = await parseJson<{ finding_id: string; finding: Finding }>(response);
    return envelope.finding;
  }

  /** Fetch the finding's resolved cross-references (R10.4). */
  async getCrossReferences(findingId: string): Promise<ResolvedCrossReference[]> {
    const response = await this.fetchImpl(
      this.url(`/findings/${encodeURIComponent(findingId)}/cross-references`),
      { headers: { Accept: "application/json", ...authHeaders(this.token) } },
    );
    const data = await parseJson<{ cross_references?: string[] }>(response);
    // Backend returns string[] of reference labels; adapt to ResolvedCrossReference[]
    return (data.cross_references ?? []).map((ref) => ({
      raw_text: ref,
      target_node_id: null,
      document_title: null,
      article: null,
      section: null,
      provision_text: null,
      resolved: false,
    }));
  }

  /** Fetch the finding's temporal version timeline (R10.5). */
  async getTemporal(findingId: string): Promise<TemporalTimeline> {
    const response = await this.fetchImpl(
      this.url(`/findings/${encodeURIComponent(findingId)}/temporal`),
      { headers: { Accept: "application/json", ...authHeaders(this.token) } },
    );
    const data = await parseJson<{ temporal_status?: string; amendment_note?: string | null }>(response);
    // Backend returns flat status + note; adapt to TemporalTimeline shape
    return {
      versions: data.temporal_status
        ? [{ node_id: "current", label: data.temporal_status, effective_date: null, status: "IN_FORCE" as const, is_current: true }]
        : [],
      amendment_note: data.amendment_note ?? null,
    };
  }

  /**
   * Persist an approve/reject/flag/edit decision against the finding
   * (R10.3, R10.6). An `indicator` edit additionally feeds Active Learning
   * server-side (R13.1).
   */
  async review(findingId: string, request: ReviewRequest): Promise<ReviewResult> {
    const body = {
      decision: request.decision.toLowerCase(),
      reviewer_id: "audit-ui-reviewer",
      edits: request.edits ?? null,
    };
    const response = await this.fetchImpl(
      this.url(`/findings/${encodeURIComponent(findingId)}/review`),
      {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
          ...authHeaders(this.token),
        },
        body: JSON.stringify(body),
      },
    );
    return parseJson<ReviewResult>(response);
  }

  /**
   * Record the mandatory human sign-off — the only path to export eligibility
   * (R8.11, R10.8). Returns the persisted {@link HumanSignoff}.
   */
  async signoff(
    findingId: string,
    request: SignoffRequest = {},
  ): Promise<HumanSignoff> {
    const body = {
      reviewer_id: "audit-ui-reviewer",
      decision: (request.decision ?? "APPROVE").toUpperCase(),
    };
    const response = await this.fetchImpl(
      this.url(`/findings/${encodeURIComponent(findingId)}/signoff`),
      {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
          ...authHeaders(this.token),
        },
        body: JSON.stringify(body),
      },
    );
    return parseJson<HumanSignoff>(response);
  }
}

/** Construct an {@link AuditApiClient} (convenience factory). */
export function createApiClient(options: ApiClientOptions = {}): AuditApiClient {
  return new AuditApiClient(options);
}
