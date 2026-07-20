/**
 * `<FindingDetail>` — the side-by-side audit view (design.md §"Audit UI Design").
 *
 * This is the signature component of the Audit UI. It assembles the full
 * component tree for a single finding and wires the read/write REST endpoints:
 *
 * ```
 * <FindingDetail>
 *   ├── <IndicatorPanel>        // left: indicator detail + review actions (R10.1, R10.3)
 *   ├── <SourceEvidencePanel>   // right: verbatim highlight + provenance (R10.1, R10.2)
 *   ├── <CrossReferencePanel>   // detected cross-refs + view controls (R10.4)
 *   ├── <TemporalHistoryPanel>  // version timeline, current marked (R10.5)
 *   └── <SignoffControl>        // mandatory sign-off, gates export (R10.8)
 * ```
 *
 * Behaviour:
 * - On mount (and when `findingId` changes) it loads the finding, its resolved
 *   cross-references, and its temporal timeline from the REST API.
 * - Review actions persist via `POST /findings/{id}/review` (R10.6); an
 *   indicator-label edit additionally feeds Active Learning server-side (R13.1).
 * - The sign-off action persists via `POST /findings/{id}/signoff` and is the
 *   only path to export eligibility (R10.8); `Export` stays disabled until a
 *   sign-off is recorded.
 *
 * Data loading and request orchestration live here so the panels stay pure and
 * presentational. The finding may also be supplied directly via `initialFinding`
 * (used by the queue/tests) to avoid an initial fetch.
 */
import { useCallback, useEffect, useState } from "react";
import type { AuditApiClient } from "../api";
import { ApiError } from "../api";
import type {
  Finding,
  HumanSignoff,
  ResolvedCrossReference,
  ReviewDecision,
  ReviewResult,
  TemporalTimeline,
} from "../types";
import { buildAuditViewModel } from "../viewModel";
import { CrossReferencePanel } from "./CrossReferencePanel";
import { IndicatorPanel } from "./IndicatorPanel";
import { SignoffControl } from "./SignoffControl";
import { SourceEvidencePanel } from "./SourceEvidencePanel";
import { TemporalHistoryPanel } from "./TemporalHistoryPanel";

const EMPTY_TIMELINE: TemporalTimeline = { versions: [], amendment_note: null };

export interface FindingDetailProps {
  /** The finding to audit. */
  findingId: string;
  /** REST client bound to the API base + bearer token. */
  client: AuditApiClient;
  /** Optional pre-loaded finding to render without an initial fetch. */
  initialFinding?: Finding;
  /** Optional handler invoked when a signed-off finding is exported (R11). */
  onExport?: (finding: Finding) => void;
}

export function FindingDetail({
  findingId,
  client,
  initialFinding,
  onExport,
}: FindingDetailProps): JSX.Element {
  const [finding, setFinding] = useState<Finding | null>(initialFinding ?? null);
  const [crossReferences, setCrossReferences] = useState<
    ResolvedCrossReference[]
  >([]);
  const [timeline, setTimeline] = useState<TemporalTimeline>(EMPTY_TIMELINE);
  const [lastDecision, setLastDecision] = useState<ReviewDecision | null>(null);
  const [loading, setLoading] = useState(initialFinding == null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load finding (unless supplied) + cross-references + temporal timeline.
  useEffect(() => {
    let cancelled = false;

    async function load(): Promise<void> {
      setError(null);
      setLoading(initialFinding == null);
      try {
        const [loadedFinding, refs, temporal] = await Promise.all([
          initialFinding
            ? Promise.resolve(initialFinding)
            : client.getFinding(findingId),
          client.getCrossReferences(findingId),
          client.getTemporal(findingId),
        ]);
        if (cancelled) {
          return;
        }
        setFinding(loadedFinding);
        setCrossReferences(refs);
        setTimeline(temporal);
      } catch (err) {
        if (cancelled) {
          return;
        }
        setError(
          err instanceof ApiError
            ? `${err.message}${err.detail ? `: ${err.detail}` : ""}`
            : "Failed to load finding.",
        );
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
  }, [client, findingId, initialFinding]);

  const handleReview = useCallback(
    async (decision: ReviewDecision): Promise<ReviewResult | void> => {
      setBusy(true);
      setError(null);
      try {
        const result = await client.review(findingId, { decision });
        setLastDecision(result.decision);
        return result;
      } catch (err) {
        setError(
          err instanceof ApiError ? err.message : "Failed to record decision.",
        );
      } finally {
        setBusy(false);
      }
    },
    [client, findingId],
  );

  const handleEdit = useCallback(
    async (newIndicator: string): Promise<ReviewResult | void> => {
      setBusy(true);
      setError(null);
      try {
        const result = await client.review(findingId, {
          decision: "EDIT",
          edits: { indicator: newIndicator },
        });
        setLastDecision(result.decision);
        // Reflect the edited label locally so the panels stay consistent.
        setFinding((prev) =>
          prev ? { ...prev, indicator: newIndicator } : prev,
        );
        return result;
      } catch (err) {
        setError(
          err instanceof ApiError ? err.message : "Failed to save edit.",
        );
      } finally {
        setBusy(false);
      }
    },
    [client, findingId],
  );

  const handleSignoff = useCallback(async (): Promise<HumanSignoff | void> => {
    setBusy(true);
    setError(null);
    try {
      const signoff = await client.signoff(findingId, { decision: "APPROVE" });
      setFinding((prev) => (prev ? { ...prev, human_signoff: signoff } : prev));
      return signoff;
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to sign off.");
    } finally {
      setBusy(false);
    }
  }, [client, findingId]);

  const handleExport = useCallback(() => {
    if (finding && finding.human_signoff) {
      onExport?.(finding);
    }
  }, [finding, onExport]);

  if (loading) {
    return (
      <div
        role="status"
        data-testid="finding-detail-loading"
        className="p-6 text-slate-500"
      >
        Loading finding…
      </div>
    );
  }

  if (!finding) {
    return (
      <div role="alert" className="p-6 text-rose-700">
        {error ?? "Finding not found."}
      </div>
    );
  }

  const vm = buildAuditViewModel(finding);

  return (
    <article
      aria-label={`Finding ${vm.indicator} — ${vm.jurisdiction}`}
      data-testid="finding-detail"
      className="flex flex-col gap-4"
    >
      {error && (
        <p
          role="alert"
          className="rounded-md bg-rose-50 px-3 py-2 text-sm text-rose-700"
        >
          {error}
        </p>
      )}

      {/* Side-by-side: indicator detail (left) and source evidence (right) (R10.1). */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <IndicatorPanel
          vm={vm}
          onReview={handleReview}
          onEdit={handleEdit}
          busy={busy}
          lastDecision={lastDecision}
        />
        <SourceEvidencePanel vm={vm} language={finding.language} />
      </div>

      <CrossReferencePanel crossReferences={crossReferences} />
      <TemporalHistoryPanel timeline={timeline} />

      <SignoffControl
        signoff={vm.humanSignoff}
        onSignoff={handleSignoff}
        onExport={handleExport}
        busy={busy}
      />
    </article>
  );
}
