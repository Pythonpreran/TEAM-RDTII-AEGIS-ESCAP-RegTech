/**
 * `<TemporalHistoryPanel>` — version timeline with current version marked (R10.5).
 *
 * Renders the provision's version timeline (oldest → newest) and visually marks
 * the current effective version, de-emphasizing superseded versions
 * (design.md §"Cross-Reference & Temporal Panels"). Any amendment note attached
 * to the finding is surfaced beneath the timeline (R5.7).
 *
 * Accepts the already-fetched {@link TemporalTimeline}; presentational only.
 */
import type { DocStatus, TemporalTimeline, TemporalVersion } from "../types";

export interface TemporalHistoryPanelProps {
  timeline: TemporalTimeline;
}

/** Reviewer-facing status labels for each {@link DocStatus}. */
const STATUS_LABELS: Record<DocStatus, string> = {
  IN_FORCE: "In force",
  NOT_YET_IN_FORCE: "Not yet in force",
  SUPERSEDED: "Superseded",
  REPEALED: "Repealed",
};

function VersionItem({ version }: { version: TemporalVersion }): JSX.Element {
  const superseded = version.status === "SUPERSEDED";
  return (
    <li
      data-current={version.is_current}
      className={`relative flex items-start gap-3 py-2 ${superseded ? "opacity-60" : ""}`}
    >
      <span
        aria-hidden="true"
        className={`mt-1 h-2.5 w-2.5 shrink-0 rounded-full ${version.is_current ? "bg-green-500 ring-2 ring-green-200" : "bg-slate-300"}`}
      />
      <div className="min-w-0">
        <p className="flex items-center gap-2 text-sm font-medium text-slate-800">
          {version.label}
          {version.is_current && (
            <span className="rounded-full bg-green-100 px-2 py-0.5 text-xs font-semibold text-green-800">
              Current
            </span>
          )}
        </p>
        <p className="text-xs text-slate-500">
          <span>{STATUS_LABELS[version.status]}</span>
          {version.effective_date && (
            <>
              {" · effective "}
              <time dateTime={version.effective_date}>
                {version.effective_date}
              </time>
            </>
          )}
        </p>
      </div>
    </li>
  );
}

export function TemporalHistoryPanel({
  timeline,
}: TemporalHistoryPanelProps): JSX.Element {
  const { versions, amendment_note } = timeline;

  return (
    <section
      aria-label="Temporal history"
      data-testid="temporal-history-panel"
      className="rounded-lg border border-slate-200 bg-white p-4"
    >
      <h3 className="text-sm font-semibold text-slate-700">Temporal history</h3>

      {versions.length === 0 ? (
        <p className="mt-2 text-sm text-slate-500">
          No version history recorded for this provision.
        </p>
      ) : (
        <ol className="mt-2">
          {versions.map((version) => (
            <VersionItem key={version.node_id} version={version} />
          ))}
        </ol>
      )}

      {amendment_note && (
        <p className="mt-3 rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-800">
          {amendment_note}
        </p>
      )}
    </section>
  );
}
