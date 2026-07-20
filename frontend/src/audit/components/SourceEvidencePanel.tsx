/**
 * `<SourceEvidencePanel>` — right side of the audit view: source evidence (R10.1).
 *
 * Pairs the highlighted verbatim quote (`<VerbatimHighlight>`) with the full
 * provenance metadata block (`<ProvenanceMeta>`, R10.2). Rendering this beside
 * the {@link IndicatorPanel} produces the mandated side-by-side layout (R10.1).
 */
import type { AuditViewModel } from "../viewModel";
import { ProvenanceMeta } from "./ProvenanceMeta";
import { VerbatimHighlight } from "./VerbatimHighlight";

export interface SourceEvidencePanelProps {
  vm: AuditViewModel;
  /** ISO 639-1 language of the verbatim quote, for correct `lang` tagging. */
  language?: string;
}

export function SourceEvidencePanel({
  vm,
  language,
}: SourceEvidencePanelProps): JSX.Element {
  return (
    <section
      aria-label="Source evidence"
      data-testid="source-evidence-panel"
      className="flex flex-col gap-4 rounded-lg border border-slate-200 bg-white p-4"
    >
      <div>
        <h3 className="text-sm font-semibold text-slate-700">Source evidence</h3>
        <div className="mt-2">
          <VerbatimHighlight
            quote={vm.verbatimQuote}
            translation={vm.verbatimQuoteTranslation}
            language={language}
          />
        </div>
      </div>

      <div className="border-t border-slate-100 pt-3">
        <ProvenanceMeta vm={vm} />
      </div>
    </section>
  );
}
