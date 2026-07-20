/**
 * `<CrossReferencePanel>` — detected cross-references with view controls (R10.4).
 *
 * Lists each inter-law citation detected in the finding's clause. Resolved
 * references expose a "View provision" control that reveals the referenced
 * clause text inline; unresolved references (provision not yet discovered) are
 * listed but their control is disabled (design.md §"Cross-Reference & Temporal
 * Panels").
 *
 * The panel accepts the already-fetched {@link ResolvedCrossReference} list so
 * the container owns data loading and this component stays presentational.
 */
import { useState } from "react";
import type { ResolvedCrossReference } from "../types";

export interface CrossReferencePanelProps {
  crossReferences: ResolvedCrossReference[];
}

function citationLabel(ref: ResolvedCrossReference): string {
  const parts = [ref.document_title, ref.article && `Art. ${ref.article}`, ref.section && `s. ${ref.section}`]
    .filter((part): part is string => Boolean(part));
  return parts.length > 0 ? parts.join(", ") : ref.raw_text;
}

export function CrossReferencePanel({
  crossReferences,
}: CrossReferencePanelProps): JSX.Element {
  const [openIndex, setOpenIndex] = useState<number | null>(null);

  return (
    <section
      aria-label="Cross-references"
      data-testid="cross-reference-panel"
      className="rounded-lg border border-slate-200 bg-white p-4"
    >
      <h3 className="text-sm font-semibold text-slate-700">
        Cross-references{" "}
        <span className="font-normal text-slate-400">
          ({crossReferences.length})
        </span>
      </h3>

      {crossReferences.length === 0 ? (
        <p className="mt-2 text-sm text-slate-500">
          No cross-references detected in this provision.
        </p>
      ) : (
        <ul className="mt-2 divide-y divide-slate-100">
          {crossReferences.map((ref, index) => {
            const open = openIndex === index;
            return (
              <li key={`${ref.raw_text}-${index}`} className="py-2">
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-slate-800">
                      {citationLabel(ref)}
                    </p>
                    <p className="truncate text-xs text-slate-500">
                      “{ref.raw_text}”
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={!ref.resolved}
                    aria-expanded={open}
                    title={
                      ref.resolved
                        ? "View the referenced provision"
                        : "Referenced provision not yet resolved"
                    }
                    onClick={() => setOpenIndex(open ? null : index)}
                    className="shrink-0 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {open ? "Hide" : "View provision"}
                  </button>
                </div>
                {open && ref.provision_text && (
                  <blockquote className="mt-2 border-l-2 border-slate-300 pl-3 text-sm text-slate-700">
                    {ref.provision_text}
                  </blockquote>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
