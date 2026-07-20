/**
 * `<VerbatimHighlight>` — highlighted verbatim quote (R10.1, R10.2).
 *
 * Displays the exact, verbatim-locked source quote (the ≥20-word slice for
 * POSITIVE findings; design.md §"Layer 2"). The quote is rendered as a
 * highlighted `<mark>` so reviewers can visually anchor it to the source text,
 * and — for non-English findings — the English translation is shown beneath it
 * (R14.4).
 */
export interface VerbatimHighlightProps {
  /** Original-language verbatim quote, locked to the source (R8.2). */
  quote: string;
  /** English rendering for non-English findings, or `null` (R14.4). */
  translation?: string | null;
  /** ISO 639-1 language tag of `quote`, used for `lang`/labeling (R14.1). */
  language?: string;
}

export function VerbatimHighlight({
  quote,
  translation,
  language,
}: VerbatimHighlightProps): JSX.Element {
  const showTranslation =
    translation != null && translation.trim().length > 0;

  return (
    <figure className="m-0" data-testid="verbatim-highlight">
      <blockquote
        lang={language}
        className="border-l-4 border-amber-400 pl-3"
      >
        <mark className="bg-amber-100 px-1 py-0.5 leading-relaxed text-slate-900">
          {quote}
        </mark>
      </blockquote>
      {showTranslation && (
        <figcaption className="mt-2 text-sm text-slate-600">
          <span className="font-medium text-slate-500">
            English translation:
          </span>{" "}
          <span lang="en">{translation}</span>
        </figcaption>
      )}
    </figure>
  );
}
