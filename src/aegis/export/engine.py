"""Export Engine — JSON / CSV / XLSX of signed-off findings (R11).

The Export Engine is the final stage of the pipeline. It takes verified
:class:`~aegis.models.Finding` objects and renders them in three
machine-readable formats for integration into UN reporting workflows:

- **JSON** organized per RDTII indicator, where every finding object conforms to
  the canonical citation schema (the :class:`~aegis.models.Finding` model in
  ``design.md`` §3 / ``MASTER_PLAN.md`` §Q4) so it round-trips back into a
  ``Finding`` (R11.1, R11.5). Each finding is additionally enriched with the
  recommended extra fields from the Round-1 brief (``MASTER_PLAN.md`` §0.5):
  ``source_pdf_path``, ``ocr_quality_cer``, ``processing_time``,
  ``model_version``, ``provisions[]`` and ``raw_context`` — included as
  ``null``/empty where the pipeline has no source for them, never omitted.
- **CSV** — one flat row per finding using the brief's recommended, human-facing
  column schema (``MASTER_PLAN.md`` §0.5) (R11.2).
- **XLSX** — one worksheet row per finding, same columns as the CSV (R11.2).

Every exported finding carries its verbatim quote, its *exact* citation
(document title, article, section, source URL) and its discovery tag — the
``NEW`` vs ``KNOWN`` classification from the Discovery-Tag agent
(``MASTER_PLAN.md`` §0.4 item 5), surfaced as its own ``Discovery Tag`` column
(R11.3).

The single most important invariant is the **sign-off gate** (R11.4, R8.12): a
finding is exported **iff** it has a recorded :class:`~aegis.models.HumanSignoff`.
Findings without recorded sign-off are silently excluded from every format. This
mirrors :attr:`Finding.is_exportable` and the Anti-Hallucination Framework's
export gate, so the Export Engine can never leak an unreviewed finding.

The engine has no external service dependencies: JSON and CSV use the standard
library, and XLSX uses ``openpyxl`` (a declared project dependency, imported
lazily so importing this module never requires the library). All output is
deterministic — indicators are emitted in natural numeric order and findings
keep their input order within each indicator — which supports reproducibility
(R15.3).
"""

from __future__ import annotations

import csv
import io
import json
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from urllib.parse import unquote, urlsplit

from aegis.models import Citation, Finding

__all__ = ["ExportEngine", "EXPORT_COLUMNS", "natural_indicator_key"]


# Flat, human-facing CSV/XLSX column order mandated by the Round-1 brief
# (``MASTER_PLAN.md`` §0.5). These exact names are what judges scan, so the order
# and spelling are fixed. Every row carries the verbatim snippet, the exact
# citation, and the NEW/KNOWN discovery tag (R11.3).
# NOTE: This is the exact 13-column schema the official Round-1
# OUTPUT_TEMPLATE_31MAY.xlsx mandates ("Column names and order must match this
# template exactly. Judges validate programmatically."). Do NOT add or reorder
# columns here. The ESCAP data-collection "Coverage" (Horizontal/Sectoral) field
# is master-database metadata, not a tool-output column, so it is surfaced in the
# JSON extras (see JSON_EXTRA_FIELDS / _finding_json) rather than the CSV.
EXPORT_COLUMNS: tuple[str, ...] = (
    "Economy",
    "Law Name",
    "Law Number / Ref",
    "Last Amended",
    "Indicator ID",
    "Article / Section",
    "Discovery Tag",
    "Location Reference",
    "Verbatim Snippet",
    "Mapping Rationale",
    "Source URL",
    "Confidence",
    "Notes",
)

# The recommended JSON-only extra fields beyond the CSV columns (brief §0.5).
# Included on every exported finding as null/empty where the pipeline has no
# source, rather than omitted, so the schema is stable for downstream consumers.
JSON_EXTRA_FIELDS: tuple[str, ...] = (
    "source_pdf_path",
    "ocr_quality_cer",
    "processing_time",
    "model_version",
    "provisions",
    "raw_context",
    # ESCAP data-collection "Coverage" (Horizontal/Sectoral). Not a required
    # output-template CSV column, so it rides in the JSON extras for downstream
    # data-structuring/validation without breaking the mandated CSV schema.
    "coverage",
)

# File extensions whose source URL path we treat as a usable source_pdf_path.
_SOURCE_DOC_EXTS = (".pdf", ".html", ".htm", ".txt", ".md", ".xml", ".doc", ".docx")

# Separator used to flatten multi-part note text into a single CSV/XLSX cell.
_NOTE_SEP = "; "


def natural_indicator_key(indicator: str) -> tuple[object, ...]:
    """Sort key giving natural numeric ordering of indicator ids.

    Handles both the legacy dotted ids (``"6.2"`` before ``"6.10"``) and the
    Round-1 ``P6-I#`` / ``P7-I#`` convention (``"P6-I2"`` before ``"P6-I10"``,
    ``"P6-I5"`` before ``"P7-I1"``). The id is split on ``.``, ``-`` and ``/``;
    digit runs compare numerically and are ordered ahead of string runs, and a
    numeric/string tie-break flag keeps the key total so ``sorted`` never raises
    on mixed segment types.
    """
    parts: list[tuple[int, object]] = []
    for segment in _split_indicator(str(indicator)):
        if segment.isdigit():
            # (0, int) so numeric segments order before string segments and
            # compare numerically among themselves.
            parts.append((0, int(segment)))
        else:
            parts.append((1, segment.casefold()))
    return tuple(parts)


def _split_indicator(indicator: str) -> list[str]:
    """Split an indicator id into digit / non-digit runs for natural ordering.

    ``"P6-I10"`` -> ``["p", "6", "i", "10"]`` and ``"6.10"`` -> ``["6", "10"]``,
    so numeric runs everywhere in the id compare numerically.
    """
    runs: list[str] = []
    current = ""
    current_is_digit: bool | None = None
    for char in indicator:
        if char in "._-/ ":
            if current:
                runs.append(current)
                current = ""
                current_is_digit = None
            continue
        is_digit = char.isdigit()
        if current and is_digit != current_is_digit:
            runs.append(current)
            current = ""
        current += char
        current_is_digit = is_digit
    if current:
        runs.append(current)
    return runs


class ExportEngine:
    """Render signed-off findings to JSON (per-indicator), CSV, and XLSX (R11).

    Parameters
    ----------
    framework:
        Framework label embedded in the JSON envelope (defaults to ``"RDTII"``).
        Indicators are data-driven, so this is configurable for bonus frameworks.
    model_version, processing_time, ocr_quality_cer:
        Optional run-level metadata surfaced both in the JSON envelope and on each
        exported finding as the recommended extra fields (``MASTER_PLAN.md``
        §0.5). Default ``None`` (rendered as ``null``) when the pipeline has no
        value to report.

        ``ocr_quality_cer`` is the scanned-document OCR character-error rate. As
        there is no ground-truth transcription for a real scan, it is reported as
        the **raw-vs-corrected proxy**: the normalized Levenshtein distance
        between the raw Surya OCR text and the legal-vocabulary-corrected text —
        i.e. how much the correction pass had to rewrite — a reproducible,
        dependency-free estimate of OCR noise computed by
        :mod:`aegis.extraction.ocr_quality` on the scanned path. It is ``None``
        (``null``) for non-OCR documents (HTML / native-PDF text layers).
    """

    def __init__(
        self,
        framework: str = "RDTII",
        *,
        model_version: str | None = None,
        processing_time: float | None = None,
        ocr_quality_cer: float | None = None,
    ) -> None:
        self._framework = framework
        self._model_version = model_version
        self._processing_time = processing_time
        self._ocr_quality_cer = ocr_quality_cer

    # ------------------------------------------------------------------ #
    # Sign-off gate (R11.4, R8.12)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _eligible(findings: Iterable[Finding]) -> list[Finding]:
        """Filter to findings with a recorded human sign-off (R11.4, R8.12).

        This is the export chokepoint: a finding is eligible **iff**
        :attr:`Finding.is_exportable` (i.e. ``human_signoff is not None``).
        """
        return [f for f in findings if f.is_exportable]

    @staticmethod
    def _sorted(findings: Iterable[Finding]) -> list[Finding]:
        """Deterministic ordering: natural indicator, then title, then offset.

        Shared by the CSV/XLSX renderings so their row order is stable and
        grouped by indicator like the JSON form (R15.3).
        """
        return sorted(
            findings,
            key=lambda f: (
                natural_indicator_key(f.indicator),
                f.citation.document_title,
                f.citation.char_offset_start,
            ),
        )

    # ------------------------------------------------------------------ #
    # JSON (per-indicator, schema-conformant) — R11.1, R11.3, R11.5
    # ------------------------------------------------------------------ #

    def _finding_json(self, finding: Finding) -> dict:
        """Canonical Finding serialization enriched with the brief's extras.

        The canonical :class:`~aegis.models.Finding` ``model_dump`` is preserved
        unchanged (so the object still round-trips against the citation schema,
        R11.5); the recommended extra fields (``MASTER_PLAN.md`` §0.5) are added
        as additional keys, null/empty where the pipeline has no source for them.
        """
        payload = finding.model_dump(mode="json")
        payload["source_pdf_path"] = _source_pdf_path(finding.citation)
        payload["ocr_quality_cer"] = self._ocr_quality_cer
        payload["processing_time"] = self._processing_time
        payload["model_version"] = self._model_version
        payload["provisions"] = _provisions(finding.citation)
        payload["raw_context"] = finding.verbatim_text
        payload["coverage"] = finding.coverage
        return payload

    def export_json(self, findings: Sequence[Finding]) -> dict:
        """Build the per-indicator JSON envelope of signed-off findings (R11.1).

        Returns a JSON-serializable ``dict`` whose ``indicators`` map is keyed by
        RDTII indicator id, each value listing the findings for that indicator in
        input order. Every finding object is the canonical
        :class:`~aegis.models.Finding` serialization (``mode="json"``) — so it
        conforms to and round-trips against the citation schema (R11.5) — plus
        the recommended extra fields. Findings without recorded sign-off are
        excluded (R11.4).
        """
        eligible = self._eligible(findings)

        grouped: dict[str, list[dict]] = {}
        for finding in eligible:
            grouped.setdefault(finding.indicator, []).append(
                self._finding_json(finding)
            )

        indicators: OrderedDict[str, dict] = OrderedDict()
        for indicator in sorted(grouped, key=natural_indicator_key):
            findings_json = grouped[indicator]
            indicators[indicator] = {
                "indicator": indicator,
                "finding_count": len(findings_json),
                "findings": findings_json,
            }

        return {
            "framework": self._framework,
            "model_version": self._model_version,
            "processing_time": self._processing_time,
            "ocr_quality_cer": self._ocr_quality_cer,
            "indicator_count": len(indicators),
            "finding_count": len(eligible),
            "indicators": indicators,
        }

    def export_json_str(self, findings: Sequence[Finding], *, indent: int = 2) -> str:
        """Serialize :meth:`export_json` to a JSON string (stable key order)."""
        return json.dumps(
            self.export_json(findings), indent=indent, ensure_ascii=False
        )

    def export_json_bytes(self, findings: Sequence[Finding]) -> bytes:
        """UTF-8 bytes of :meth:`export_json_str`, for file/HTTP responses."""
        return self.export_json_str(findings).encode("utf-8")

    # ------------------------------------------------------------------ #
    # Row projection shared by CSV and XLSX (brief §0.5 column schema)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _row(finding: Finding) -> OrderedDict[str, object]:
        """Project a finding onto the flat :data:`EXPORT_COLUMNS` row (R11.3).

        Maps the canonical :class:`~aegis.models.Finding` fields onto the
        human-facing column names the Round-1 brief mandates (``MASTER_PLAN.md``
        §0.5). The verbatim snippet is the exact cited text (never paraphrased),
        and the discovery tag is the NEW/KNOWN classification.
        """
        citation = finding.citation

        return OrderedDict(
            (
                ("Economy", finding.jurisdiction),
                ("Law Name", citation.document_title),
                ("Law Number / Ref", citation.law_number or ""),
                ("Last Amended", _last_amended(finding)),
                ("Indicator ID", finding.indicator),
                ("Article / Section", _article_section(citation)),
                ("Discovery Tag", finding.discovery_tag or ""),
                ("Location Reference", _location_ref(citation)),
                ("Verbatim Snippet", finding.verbatim_text),
                ("Mapping Rationale", finding.reasoning),
                ("Source URL", str(citation.source_url)),
                ("Confidence", finding.confidence),
                ("Notes", _notes(finding)),
            )
        )

    def _rows(self, findings: Sequence[Finding]) -> list[OrderedDict[str, object]]:
        """Eligible findings projected to flat rows in deterministic order."""
        return [self._row(f) for f in self._sorted(self._eligible(findings))]

    # ------------------------------------------------------------------ #
    # CSV — R11.2, R11.3
    # ------------------------------------------------------------------ #

    def export_csv(self, findings: Sequence[Finding]) -> bytes:
        """Render signed-off findings to CSV bytes (UTF-8 with BOM) (R11.2).

        One row per finding with the :data:`EXPORT_COLUMNS` header. The UTF-8 BOM
        keeps multilingual verbatim quotes (Thai, Hindi, Portuguese) legible in
        spreadsheet applications. Findings without sign-off are excluded (R11.4).
        """
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer, fieldnames=list(EXPORT_COLUMNS), extrasaction="raise"
        )
        writer.writeheader()
        for row in self._rows(findings):
            writer.writerow(
                {key: ("" if value is None else value) for key, value in row.items()}
            )
        # utf-8-sig prepends the BOM so Excel detects UTF-8 for non-Latin text.
        return buffer.getvalue().encode("utf-8-sig")

    # ------------------------------------------------------------------ #
    # XLSX — R11.2, R11.3
    # ------------------------------------------------------------------ #

    def export_xlsx(self, findings: Sequence[Finding]) -> bytes:
        """Render signed-off findings to XLSX bytes (R11.2).

        Produces a single ``Findings`` worksheet with the :data:`EXPORT_COLUMNS`
        header row followed by one row per signed-off finding (R11.4). ``openpyxl``
        is imported lazily so importing this module never requires the library.
        """
        from openpyxl import Workbook  # lazy import (declared project dependency)

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Findings"
        sheet.append(list(EXPORT_COLUMNS))

        for row in self._rows(findings):
            sheet.append(
                [_xlsx_cell(row[column]) for column in EXPORT_COLUMNS]
            )

        # Freeze the header row for readability in spreadsheet applications.
        sheet.freeze_panes = "A2"

        out = io.BytesIO()
        workbook.save(out)
        return out.getvalue()


# --------------------------------------------------------------------------- #
# Column projection helpers (brief §0.5 mapping)
# --------------------------------------------------------------------------- #


def _article_section(citation: Citation) -> str:
    """Combine article/section/paragraph into one human locator (e.g. "Section 26(2)")."""
    parts: list[str] = []
    if citation.article:
        parts.append(f"Article {str(citation.article).strip()}")
    if citation.section:
        parts.append(f"Section {str(citation.section).strip()}")
    base = ", ".join(parts)
    if citation.paragraph:
        para = str(citation.paragraph).strip()
        base = f"{base}({para})" if base else f"Paragraph {para}"
    return base


def _location_ref(citation: Citation) -> str:
    """Page-level Location Reference (e.g. ``p.62``); empty when no page is known."""
    if citation.page is not None:
        return f"p.{citation.page}"
    return ""


def _last_amended(finding: Finding) -> str:
    """Return only a sourced amendment display at its original precision.

    A document status or enactment date is not an amendment value and must
    never be written to the official ``Last Amended`` column. Unknown temporal
    metadata therefore renders blank for human resolution.
    """
    return finding.last_amended or ""


def _notes(finding: Finding) -> str:
    """Build the Notes cell from the amendment note plus a translation note."""
    notes: list[str] = []
    if finding.amendment_note:
        notes.append(finding.amendment_note)
    if (finding.language or "").lower() != "en" and (
        finding.verbatim_text_translation or ""
    ).strip():
        notes.append("English translation provided alongside original snippet.")
    return _NOTE_SEP.join(notes)


def _source_pdf_path(citation: Citation) -> str | None:
    """Recover the source document path from the citation URL (else ``None``).

    The sample-kit / portal source URL embeds the document path; we surface its
    decoded path component as ``source_pdf_path`` when it points at a document
    file. Returns ``None`` (rendered ``null``) when the URL is not a file URL, so
    the field is never fabricated.
    """
    path = unquote(urlsplit(str(citation.source_url)).path)
    if path.lower().endswith(_SOURCE_DOC_EXTS):
        return path.lstrip("/") or None
    return None


def _provisions(citation: Citation) -> list[dict]:
    """One structured provision record derived from the citation (brief §0.5).

    Surfaces the law number and the article/section/paragraph locators plus the
    character offsets as a machine-readable ``provisions[]`` entry alongside the
    human-readable ``Article / Section`` column.
    """
    return [
        {
            "law_number": citation.law_number,
            "article": citation.article,
            "section": citation.section,
            "paragraph": citation.paragraph,
            "article_section": _article_section(citation),
            "page": citation.page,
            "char_offset_start": citation.char_offset_start,
            "char_offset_end": citation.char_offset_end,
        }
    ]


def _xlsx_cell(value: object) -> object:
    """Coerce a row value to a type ``openpyxl`` can write to a cell.

    ``None`` becomes an empty string; primitives (str/int/float/bool) pass
    through unchanged; everything else is stringified for safety.
    """
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
