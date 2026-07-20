/**
 * `<ProvenanceMeta>` — provenance metadata block (R10.2).
 *
 * Shows every mandated provenance field for a displayed finding: document
 * title, article and section identifiers, source URL, retrieval timestamp,
 * SHA-256 hash, Authority_Tier, and Confidence_Score. Confidence is rendered by
 * {@link ConfidenceBadge}; the remaining fields are listed here as a definition
 * list so each label/value pair is individually addressable.
 */
import type { AuthorityTier } from "../types";
import type { AuditViewModel } from "../viewModel";
import { ConfidenceBadge } from "./ConfidenceBadge";

/** Human-readable authority-tier descriptions (R1.7). */
const TIER_LABELS: Record<AuthorityTier, string> = {
  1: "Tier 1 — Primary statute",
  2: "Tier 2 — Regulation / secondary",
  3: "Tier 3 — Guideline (non-authoritative)",
};

export interface ProvenanceMetaProps {
  vm: AuditViewModel;
}

function MetaRow({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}): JSX.Element {
  return (
    <div className="flex flex-col gap-0.5 sm:flex-row sm:gap-2">
      <dt className="w-40 shrink-0 text-sm font-medium text-slate-500">
        {label}
      </dt>
      <dd className="min-w-0 break-words text-sm text-slate-900">{children}</dd>
    </div>
  );
}

export function ProvenanceMeta({ vm }: ProvenanceMetaProps): JSX.Element {
  return (
    <dl className="space-y-2" data-testid="provenance-meta">
      <MetaRow label="Document">{vm.documentTitle}</MetaRow>
      <MetaRow label="Article">{vm.article ?? "—"}</MetaRow>
      <MetaRow label="Section">{vm.section ?? "—"}</MetaRow>
      <MetaRow label="Source URL">
        <a
          href={vm.sourceUrl}
          target="_blank"
          rel="noreferrer noopener"
          className="text-sky-700 underline underline-offset-2 hover:text-sky-900"
        >
          {vm.sourceUrl}
        </a>
      </MetaRow>
      <MetaRow label="Retrieved">
        <time dateTime={vm.retrievalTimestamp}>{vm.retrievalTimestamp}</time>
      </MetaRow>
      <MetaRow label="SHA-256">
        <code className="break-all font-mono text-xs text-slate-700">
          {vm.sha256}
        </code>
      </MetaRow>
      <MetaRow label="Authority tier">{TIER_LABELS[vm.authorityTier]}</MetaRow>
      <MetaRow label="Confidence">
        <ConfidenceBadge badge={vm.confidenceBadge} confidence={vm.confidence} />
      </MetaRow>
    </dl>
  );
}
