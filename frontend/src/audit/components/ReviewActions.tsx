/**
 * `<ReviewActions>` — approve / reject / flag / edit controls (R10.3, R10.6).
 *
 * Each control issues `POST /findings/{id}/review` via the parent handler,
 * which persists the decision and binds it to the finding (R10.6). `Edit`
 * reveals an inline indicator-label editor; saving an edited label additionally
 * feeds the Active Learning Module server-side (R13.1).
 *
 * This component is presentational + interaction-only: it delegates the network
 * call to `onReview`/`onEdit` props so the side-by-side container owns request
 * state, and so the control logic stays unit-testable.
 */
import { useState } from "react";
import type { ReviewDecision, ReviewResult } from "../types";

export interface ReviewActionsProps {
  /** Current indicator label, used to seed the inline editor. */
  indicator: string;
  /** Persist a plain approve/reject/flag decision (R10.3, R10.6). */
  onReview: (decision: ReviewDecision) => Promise<ReviewResult | void> | void;
  /** Persist an indicator-label edit; also feeds Active Learning (R13.1). */
  onEdit: (newIndicator: string) => Promise<ReviewResult | void> | void;
  /** Disable all controls while a request is in flight. */
  busy?: boolean;
  /** The decision most recently persisted, surfaced for reviewer feedback. */
  lastDecision?: ReviewDecision | null;
}

/** Per-decision button styling. */
const DECISION_STYLES: Record<Exclude<ReviewDecision, "EDIT">, string> = {
  APPROVE: "bg-green-600 hover:bg-green-700 focus-visible:outline-green-600",
  REJECT: "bg-rose-600 hover:bg-rose-700 focus-visible:outline-rose-600",
  FLAG: "bg-amber-500 hover:bg-amber-600 focus-visible:outline-amber-500",
};

export function ReviewActions({
  indicator,
  onReview,
  onEdit,
  busy = false,
  lastDecision = null,
}: ReviewActionsProps): JSX.Element {
  const [editing, setEditing] = useState(false);
  const [draftIndicator, setDraftIndicator] = useState(indicator);

  const decisions: Exclude<ReviewDecision, "EDIT">[] = [
    "APPROVE",
    "REJECT",
    "FLAG",
  ];

  return (
    <section aria-label="Review actions" data-testid="review-actions">
      <h3 className="text-sm font-semibold text-slate-700">Review</h3>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        {decisions.map((decision) => (
          <button
            key={decision}
            type="button"
            disabled={busy}
            aria-pressed={lastDecision === decision}
            onClick={() => onReview(decision)}
            className={`rounded-md px-3 py-1.5 text-sm font-medium text-white shadow-sm transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 disabled:opacity-50 ${DECISION_STYLES[decision]}`}
          >
            {decision.charAt(0) + decision.slice(1).toLowerCase()}
          </button>
        ))}
        <button
          type="button"
          disabled={busy}
          aria-expanded={editing}
          onClick={() => {
            setDraftIndicator(indicator);
            setEditing((open) => !open);
          }}
          className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-400 disabled:opacity-50"
        >
          Edit
        </button>
      </div>

      {editing && (
        <form
          className="mt-3 flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            const next = draftIndicator.trim();
            if (next.length === 0 || next === indicator) {
              setEditing(false);
              return;
            }
            void Promise.resolve(onEdit(next)).then(() => setEditing(false));
          }}
        >
          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-600">Indicator label</span>
            <input
              type="text"
              value={draftIndicator}
              disabled={busy}
              onChange={(event) => setDraftIndicator(event.target.value)}
              className="w-40 rounded-md border border-slate-300 px-2 py-1 text-sm focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
            />
          </label>
          <button
            type="submit"
            disabled={busy}
            className="rounded-md bg-sky-600 px-3 py-1.5 text-sm font-medium text-white shadow-sm transition hover:bg-sky-700 disabled:opacity-50"
          >
            Save edit
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => setEditing(false)}
            className="rounded-md px-3 py-1.5 text-sm font-medium text-slate-600 transition hover:text-slate-900 disabled:opacity-50"
          >
            Cancel
          </button>
        </form>
      )}

      {lastDecision && (
        <p className="mt-2 text-sm text-slate-500" role="status">
          Recorded decision:{" "}
          <span className="font-medium text-slate-700">
            {lastDecision.charAt(0) + lastDecision.slice(1).toLowerCase()}
          </span>
        </p>
      )}
    </section>
  );
}
