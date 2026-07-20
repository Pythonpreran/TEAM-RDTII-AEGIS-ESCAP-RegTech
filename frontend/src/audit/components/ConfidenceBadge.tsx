/**
 * `<ConfidenceBadge>` — color-coded confidence indicator (R10.7).
 *
 * Renders the {@link ConfidenceBadge} descriptor produced by the pure
 * view-model (design.md §"Confidence Display"):
 *
 * - amber "Requires approval" for confidence ∈ [0.6, 0.8]
 * - green "High confidence" for confidence > 0.8
 * - gray "Below threshold" for confidence < 0.6 (defensive; filtered upstream)
 *
 * The numeric score is shown alongside the band label so reviewers see the
 * exact `Confidence_Score` (R10.2).
 */
import type { BadgeColor, ConfidenceBadge as ConfidenceBadgeModel } from "../viewModel";

/** Tailwind class sets for each semantic badge color token. */
const BADGE_CLASSES: Record<BadgeColor, string> = {
  amber: "bg-amber-100 text-amber-800 ring-amber-300",
  green: "bg-green-100 text-green-800 ring-green-300",
  gray: "bg-slate-100 text-slate-700 ring-slate-300",
};

export interface ConfidenceBadgeProps {
  badge: ConfidenceBadgeModel;
  /** Confidence score in [0, 1], shown as a percentage next to the label. */
  confidence: number;
}

export function ConfidenceBadge({
  badge,
  confidence,
}: ConfidenceBadgeProps): JSX.Element {
  const pct = `${(confidence * 100).toFixed(0)}%`;
  return (
    <span
      role="status"
      aria-label={`Confidence ${pct}: ${badge.label}`}
      data-band={badge.band}
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-sm font-medium ring-1 ring-inset ${BADGE_CLASSES[badge.color]}`}
    >
      <span className="tabular-nums font-semibold">{pct}</span>
      <span>{badge.label}</span>
    </span>
  );
}
