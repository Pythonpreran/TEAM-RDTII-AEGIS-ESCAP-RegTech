/**
 * `<SignoffControl>` — mandatory human sign-off that gates export (R10.8, R8.11).
 *
 * Sign-off is the single chokepoint to export eligibility, required on *every*
 * finding regardless of confidence — including findings above 0.8
 * (design.md §"Review Actions", Property 30). This control:
 *
 * - shows whether a sign-off has been recorded and by whom;
 * - exposes a "Sign off" action that calls `POST /findings/{id}/signoff`;
 * - renders the `Export` controls **disabled** until a sign-off exists, so the
 *   UI itself enforces `is_exportable ⇔ human_signoff !== null` (R11.4, R8.12).
 */
import type { HumanSignoff } from "../types";

export interface SignoffControlProps {
  /** The recorded sign-off, or `null` if none yet (R8.12). */
  signoff: HumanSignoff | null;
  /** Record the mandatory sign-off (R8.11, R10.8). */
  onSignoff: () => Promise<HumanSignoff | void> | void;
  /** Trigger export of this signed-off finding (R11). */
  onExport?: () => void;
  /** Disable controls while a request is in flight. */
  busy?: boolean;
}

export function SignoffControl({
  signoff,
  onSignoff,
  onExport,
  busy = false,
}: SignoffControlProps): JSX.Element {
  const isSignedOff = signoff !== null;
  // Export is gated entirely on the presence of a recorded sign-off (R10.8).
  const exportDisabled = busy || !isSignedOff;

  return (
    <section
      aria-label="Sign-off and export"
      data-testid="signoff-control"
      className="rounded-lg border border-slate-200 bg-white p-4"
    >
      <h3 className="text-sm font-semibold text-slate-700">
        Sign-off <span className="text-rose-600">*</span>
      </h3>
      <p className="mt-1 text-xs text-slate-500">
        Every finding requires a reviewer sign-off before it can be exported,
        regardless of confidence.
      </p>

      {isSignedOff ? (
        <p
          className="mt-3 flex flex-wrap items-center gap-2 text-sm text-green-700"
          data-testid="signoff-status"
        >
          <span aria-hidden="true">✓</span>
          <span>
            Signed off by{" "}
            <span className="font-medium">{signoff.reviewer_id}</span>
            {" · "}
            <time dateTime={signoff.timestamp}>{signoff.timestamp}</time>
          </span>
        </p>
      ) : (
        <p
          className="mt-3 text-sm text-slate-500"
          data-testid="signoff-status"
        >
          Not signed off — export is blocked.
        </p>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={busy || isSignedOff}
          onClick={() => onSignoff()}
          className="rounded-md bg-indigo-600 px-3 py-1.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600 disabled:opacity-50"
        >
          {isSignedOff ? "Signed off" : "Sign off"}
        </button>
        <button
          type="button"
          disabled={exportDisabled}
          aria-disabled={exportDisabled}
          title={
            isSignedOff
              ? "Export this finding"
              : "Sign off first to enable export"
          }
          onClick={() => onExport?.()}
          className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Export
        </button>
      </div>
    </section>
  );
}
