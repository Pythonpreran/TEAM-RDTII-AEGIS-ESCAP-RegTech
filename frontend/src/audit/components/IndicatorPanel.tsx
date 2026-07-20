/**
 * `<IndicatorPanel>` — left side of the audit view: RDTII indicator detail (R10.1).
 *
 * Composes the finding classification (`<FindingClassification>`), the
 * color-coded confidence badge (R10.7), and the review action controls
 * (`<ReviewActions>`, R10.3). When confidence is in the [0.6, 0.8] band the
 * panel surfaces an explicit "requires human approval" notice (R10.7).
 */
import type { ReviewDecision, ReviewResult } from "../types";
import type { AuditViewModel } from "../viewModel";
import { ConfidenceBadge } from "./ConfidenceBadge";
import { ReviewActions } from "./ReviewActions";

export interface IndicatorPanelProps {
  vm: AuditViewModel;
  onReview: (decision: ReviewDecision) => Promise<ReviewResult | void> | void;
  onEdit: (newIndicator: string) => Promise<ReviewResult | void> | void;
  busy?: boolean;
  lastDecision?: ReviewDecision | null;
}

/** Human-readable labels for the finding classification (R3.3, R3.8, R6.5). */
const FINDING_LABELS: Record<AuditViewModel["finding"], string> = {
  POSITIVE: "Positive — evidence found",
  NO_EVIDENCE: "No evidence",
  NO_EVIDENCE_FOUND: "No evidence found (absence confirmed)",
};

export function IndicatorPanel({
  vm,
  onReview,
  onEdit,
  busy = false,
  lastDecision = null,
}: IndicatorPanelProps): JSX.Element {
  return (
    <section
      aria-label="Indicator detail"
      data-testid="indicator-panel"
      className="flex flex-col gap-4 rounded-lg border border-slate-200 bg-white p-4"
    >
      <header className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
            {vm.jurisdiction}
          </p>
          <h2 className="text-lg font-semibold text-slate-900">
            Indicator {vm.indicator}
          </h2>
        </div>
        <ConfidenceBadge badge={vm.confidenceBadge} confidence={vm.confidence} />
      </header>

      {/* FindingClassification: finding type + reasoning */}
      <div data-testid="finding-classification">
        <p className="text-sm font-medium text-slate-700">
          {FINDING_LABELS[vm.finding]}
        </p>
        <p className="mt-1 text-sm text-slate-600">{vm.reasoning}</p>
      </div>

      {vm.requiresApproval && (
        <p
          role="alert"
          data-testid="requires-approval-notice"
          className="rounded-md bg-amber-50 px-3 py-2 text-sm font-medium text-amber-800"
        >
          This finding falls in the [0.6, 0.8] confidence band and requires
          human approval before it is eligible for export.
        </p>
      )}

      <ReviewActions
        indicator={vm.indicator}
        onReview={onReview}
        onEdit={onEdit}
        busy={busy}
        lastDecision={lastDecision}
      />
    </section>
  );
}
