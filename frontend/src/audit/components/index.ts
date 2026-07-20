/**
 * Barrel exports for the RDTII-AEGIS side-by-side audit components (task 18.3).
 *
 * The composite `FindingDetail` is the entry point; the sub-panels are exported
 * for direct use by the findings queue and for focused testing.
 */
export { ConfidenceBadge } from "./ConfidenceBadge";
export type { ConfidenceBadgeProps } from "./ConfidenceBadge";

export { VerbatimHighlight } from "./VerbatimHighlight";
export type { VerbatimHighlightProps } from "./VerbatimHighlight";

export { ProvenanceMeta } from "./ProvenanceMeta";
export type { ProvenanceMetaProps } from "./ProvenanceMeta";

export { ReviewActions } from "./ReviewActions";
export type { ReviewActionsProps } from "./ReviewActions";

export { CrossReferencePanel } from "./CrossReferencePanel";
export type { CrossReferencePanelProps } from "./CrossReferencePanel";

export { TemporalHistoryPanel } from "./TemporalHistoryPanel";
export type { TemporalHistoryPanelProps } from "./TemporalHistoryPanel";

export { SignoffControl } from "./SignoffControl";
export type { SignoffControlProps } from "./SignoffControl";

export { IndicatorPanel } from "./IndicatorPanel";
export type { IndicatorPanelProps } from "./IndicatorPanel";

export { SourceEvidencePanel } from "./SourceEvidencePanel";
export type { SourceEvidencePanelProps } from "./SourceEvidencePanel";

export { FindingDetail } from "./FindingDetail";
export type { FindingDetailProps } from "./FindingDetail";
