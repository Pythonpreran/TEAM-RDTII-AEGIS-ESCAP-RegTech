"""Unit tests for the Export Engine (task 15.1).

Covers the machine-readable export of signed-off findings (R11):
- the sign-off gate excludes findings without recorded human sign-off
  (R11.4, R8.12);
- JSON is organized per RDTII indicator and each finding conforms to — and
  round-trips against — the citation schema (R11.1, R11.5);
- every exported finding carries its verbatim quote, exact citation, and
  discovery tags (R11.3);
- CSV and XLSX are produced with one row per signed-off finding (R11.2).

External services are not involved; XLSX is read back with ``openpyxl``.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

from aegis.export import EXPORT_COLUMNS, ExportEngine, natural_indicator_key
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)

# A 20+ word verbatim quote satisfying the POSITIVE finding invariant (R3.4).
VERBATIM = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with the requirements "
    "prescribed under this Act to ensure a comparable standard of protection."
)


def make_citation(
    *,
    title: str = "Personal Data Protection Act 2012",
    url: str = "https://sso.agc.gov.sg/Act/PDPA2012.pdf",
    article: str | None = None,
    section: str | None = "26",
    paragraph: str | None = "2",
    law_number: str | None = "Act 26 of 2012",
    page: int | None = 14,
    start: int = 45230,
    end: int = 45498,
    tier: AuthorityTier = AuthorityTier.TIER_1,
) -> Citation:
    return Citation(
        document_title=title,
        source_url=url,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=timezone.utc),
        document_sha256="a" * 64,
        law_number=law_number,
        article=article,
        section=section,
        paragraph=paragraph,
        page=page,
        char_offset_start=start,
        char_offset_end=end,
        authority_tier=tier,
    )


def make_signoff(decision: str = "APPROVE") -> HumanSignoff:
    return HumanSignoff(
        reviewer_id="analyst-07",
        decision=decision,
        timestamp=datetime(2026, 6, 16, 9, 0, tzinfo=timezone.utc),
    )


def make_finding(
    *,
    indicator: str = "P6-I4",
    jurisdiction: str = "Singapore",
    signed_off: bool = True,
    citation: Citation | None = None,
    discovery_tags: list[str] | None = None,
    discovery_tag: str | None = "NEW",
    cross_references: list[str] | None = None,
) -> Finding:
    return Finding(
        jurisdiction=jurisdiction,
        indicator=indicator,
        finding=FindingType.POSITIVE,
        confidence=0.94,
        citation=citation or make_citation(),
        verbatim_text=VERBATIM,
        reasoning="Establishes an adequacy-based conditional transfer regime.",
        cross_references=cross_references
        if cross_references is not None
        else ["Second Schedule", "S.65 Regulations"],
        temporal_status="CURRENT (amended 2020)",
        discovery_tags=discovery_tags
        if discovery_tags is not None
        else ["cross-border", "data transfer"],
        discovery_tag=discovery_tag,
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=make_signoff() if signed_off else None,
    )


# --------------------------------------------------------------------------- #
# natural_indicator_key
# --------------------------------------------------------------------------- #


def test_natural_indicator_key_orders_numerically() -> None:
    indicators = ["6.10", "6.2", "7.1", "6.5", "12.3"]
    assert sorted(indicators, key=natural_indicator_key) == [
        "6.2",
        "6.5",
        "6.10",
        "7.1",
        "12.3",
    ]


def test_natural_indicator_key_handles_non_numeric_segments() -> None:
    # Should not raise on mixed numeric/string segments.
    indicators = ["8.a", "8.1", "8.b"]
    ordered = sorted(indicators, key=natural_indicator_key)
    # Numeric segment sorts ahead of string segments.
    assert ordered[0] == "8.1"


# --------------------------------------------------------------------------- #
# Sign-off gate (R11.4, R8.12)
# --------------------------------------------------------------------------- #


def test_json_excludes_findings_without_signoff() -> None:
    engine = ExportEngine()
    signed = make_finding(indicator="P6-I4", signed_off=True)
    unsigned = make_finding(indicator="P6-I5", signed_off=False)

    result = engine.export_json([signed, unsigned])

    assert result["finding_count"] == 1
    assert set(result["indicators"]) == {"P6-I4"}


def test_all_formats_exclude_unsigned_findings() -> None:
    engine = ExportEngine()
    findings = [make_finding(signed_off=False) for _ in range(3)]

    assert engine.export_json(findings)["finding_count"] == 0

    csv_text = engine.export_csv(findings).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows == []

    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(engine.export_xlsx(findings)))
    sheet = workbook.active
    # Header row only, no data rows.
    assert sheet.max_row == 1


# --------------------------------------------------------------------------- #
# JSON per-indicator grouping + schema conformance (R11.1, R11.3, R11.5)
# --------------------------------------------------------------------------- #


def test_json_grouped_per_indicator_in_numeric_order() -> None:
    engine = ExportEngine()
    findings = [
        make_finding(indicator="P7-I1"),
        make_finding(indicator="P6-I10"),
        make_finding(indicator="P6-I2"),
    ]

    result = engine.export_json(findings)

    assert list(result["indicators"]) == ["P6-I2", "P6-I10", "P7-I1"]
    assert result["indicator_count"] == 3
    assert result["finding_count"] == 3
    assert result["framework"] == "RDTII"


def test_json_groups_multiple_findings_under_same_indicator() -> None:
    engine = ExportEngine()
    findings = [
        make_finding(indicator="P6-I4", jurisdiction="Singapore"),
        make_finding(indicator="P6-I4", jurisdiction="India"),
    ]

    result = engine.export_json(findings)

    assert set(result["indicators"]) == {"P6-I4"}
    group = result["indicators"]["P6-I4"]
    assert group["finding_count"] == 2
    assert len(group["findings"]) == 2


def test_json_finding_roundtrips_to_finding_model() -> None:
    """Each exported finding object conforms to the citation schema (R11.5)."""
    engine = ExportEngine()
    finding = make_finding(indicator="P6-I4")

    result = engine.export_json([finding])
    payload = result["indicators"]["P6-I4"]["findings"][0]

    # Round-trip back through the canonical model => schema-conformant.
    restored = Finding.model_validate(payload)
    assert restored.indicator == "P6-I4"
    assert restored.verbatim_text == VERBATIM
    assert restored.is_exportable
    assert restored.discovery_tag == "NEW"


def test_json_includes_verbatim_citation_and_tags() -> None:
    """Every exported finding carries verbatim, exact citation, tags (R11.3)."""
    engine = ExportEngine()
    finding = make_finding(indicator="P6-I4")

    payload = engine.export_json([finding])["indicators"]["P6-I4"]["findings"][0]

    assert payload["verbatim_text"] == VERBATIM
    citation = payload["citation"]
    assert citation["document_title"] == "Personal Data Protection Act 2012"
    assert citation["section"] == "26"
    assert citation["paragraph"] == "2"
    assert citation["char_offset_start"] == 45230
    assert citation["char_offset_end"] == 45498
    assert citation["source_url"].startswith("https://sso.agc.gov.sg")
    assert payload["discovery_tags"] == ["cross-border", "data transfer"]
    # The NEW/KNOWN discovery tag rides along on the finding (MASTER_PLAN 0.4 §5).
    assert payload["discovery_tag"] == "NEW"


def test_json_includes_recommended_extra_fields() -> None:
    """Each exported finding carries the brief's recommended extras (§0.5)."""
    engine = ExportEngine(
        model_version="aegis=0.1.0", processing_time=1.5, ocr_quality_cer=0.02
    )
    payload = engine.export_json([make_finding(indicator="P6-I4")])["indicators"][
        "P6-I4"
    ]["findings"][0]

    # All recommended extra fields are present (null/empty rather than omitted).
    for field in (
        "source_pdf_path",
        "ocr_quality_cer",
        "processing_time",
        "model_version",
        "provisions",
        "raw_context",
    ):
        assert field in payload

    assert payload["model_version"] == "aegis=0.1.0"
    assert payload["processing_time"] == 1.5
    assert payload["ocr_quality_cer"] == 0.02
    # source_pdf_path is recovered from the citation URL path (a .pdf here).
    assert payload["source_pdf_path"].endswith("PDPA2012.pdf")
    assert payload["raw_context"] == VERBATIM
    assert isinstance(payload["provisions"], list) and payload["provisions"]
    assert payload["provisions"][0]["section"] == "26"


def test_json_str_is_valid_json() -> None:
    engine = ExportEngine()
    text = engine.export_json_str([make_finding()])
    parsed = json.loads(text)
    assert parsed["finding_count"] == 1


# --------------------------------------------------------------------------- #
# CSV (R11.2, R11.3)
# --------------------------------------------------------------------------- #


def test_csv_has_header_and_one_row_per_signed_finding() -> None:
    engine = ExportEngine()
    findings = [
        make_finding(indicator="P6-I4"),
        make_finding(indicator="P6-I5"),
        make_finding(indicator="P6-I1", signed_off=False),
    ]

    csv_text = engine.export_csv(findings).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(csv_text))

    assert tuple(reader.fieldnames) == EXPORT_COLUMNS
    rows = list(reader)
    assert len(rows) == 2  # the unsigned finding is excluded


def test_csv_columns_match_recommended_schema() -> None:
    """CSV header is exactly the official OUTPUT_TEMPLATE 13-column schema.

    The Round-1 OUTPUT_TEMPLATE_31MAY.xlsx mandates these exact names and order
    ("Judges validate programmatically"); no extra columns (e.g. Coverage) may be
    added to the CSV.
    """
    assert EXPORT_COLUMNS == (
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
    assert "Coverage" not in EXPORT_COLUMNS


def test_csv_row_carries_verbatim_citation_and_tags() -> None:
    engine = ExportEngine()
    csv_text = engine.export_csv([make_finding(indicator="P6-I4")]).decode("utf-8-sig")
    row = next(csv.DictReader(io.StringIO(csv_text)))

    assert row["Economy"] == "Singapore"
    assert row["Indicator ID"] == "P6-I4"
    assert row["Verbatim Snippet"] == VERBATIM
    assert row["Law Name"] == "Personal Data Protection Act 2012"
    assert row["Law Number / Ref"] == "Act 26 of 2012"
    assert row["Last Amended"] == ""
    assert row["Article / Section"] == "Section 26(2)"
    assert row["Discovery Tag"] == "NEW"
    assert row["Location Reference"] == "p.14"
    assert row["Mapping Rationale"].startswith("Establishes an adequacy")
    assert row["Source URL"].startswith("https://sso.agc.gov.sg")
    assert row["Confidence"] == "0.94"
    # Coverage is NOT a CSV column (it would break the mandated template schema);
    # it is surfaced in the JSON extras instead (see the JSON coverage test).
    assert "Coverage" not in row


def test_json_carries_coverage_extra_field() -> None:
    """The ESCAP Coverage (Horizontal/Sectoral) rides in the JSON extras, not the CSV."""
    engine = ExportEngine()
    horizontal = make_finding(indicator="P6-I4").model_copy(
        update={"coverage": "Horizontal"}
    )
    payload = engine.export_json([horizontal])
    entry = payload["indicators"]["P6-I4"]["findings"][0]
    assert entry["coverage"] == "Horizontal"


def test_json_coverage_null_when_unset() -> None:
    """Coverage is null (never fabricated) in JSON when the finding has none."""
    engine = ExportEngine()
    payload = engine.export_json([make_finding(indicator="P6-I4")])
    entry = payload["indicators"]["P6-I4"]["findings"][0]
    assert entry["coverage"] is None


def test_csv_renders_structured_law_number_and_last_amended() -> None:
    """Both populated columns render from the structured fields (MASTER_PLAN §0.5).

    "Law Number / Ref" comes from ``citation.law_number`` and "Last Amended" from
    the structured ``finding.last_amended`` (a year), in preference to
    ``temporal_status``.
    """
    engine = ExportEngine()
    citation = make_citation(law_number="No. 31")
    finding = make_finding(indicator="P6-I4", citation=citation).model_copy(
        update={"last_amended": "2020", "temporal_status": "IN_FORCE"}
    )

    csv_text = engine.export_csv([finding]).decode("utf-8-sig")
    row = next(csv.DictReader(io.StringIO(csv_text)))

    assert row["Law Number / Ref"] == "No. 31"
    # Structured last_amended ("2020") wins over the temporal_status string.
    assert row["Last Amended"] == "2020"


def test_csv_last_amended_does_not_use_temporal_status() -> None:
    """Without a sourced amendment date, Last Amended is blank."""
    engine = ExportEngine()
    finding = make_finding(indicator="P6-I4")
    assert finding.last_amended is None

    csv_text = engine.export_csv([finding]).decode("utf-8-sig")
    row = next(csv.DictReader(io.StringIO(csv_text)))

    assert row["Last Amended"] == ""


def test_csv_law_number_blank_when_absent() -> None:
    """Law Number / Ref is blank (never fabricated) when the citation has none."""
    engine = ExportEngine()
    citation = make_citation(law_number=None)
    finding = make_finding(indicator="P6-I4", citation=citation)

    csv_text = engine.export_csv([finding]).decode("utf-8-sig")
    row = next(csv.DictReader(io.StringIO(csv_text)))

    assert row["Law Number / Ref"] == ""


def test_csv_preserves_multilingual_text() -> None:
    engine = ExportEngine()
    # Thai is space-separated here only so the >=20-word POSITIVE invariant
    # (which counts whitespace tokens) is satisfied by the test fixture.
    thai_quote = (
        "องค์กร จะ ต้อง ไม่ โอน ข้อมูล ส่วนบุคคล ใด ไป ยัง ประเทศ หรือ "
        "ดินแดน ภายนอก เว้นแต่ จะ เป็น ไป ตาม ข้อกำหนด ที่ บัญญัติ ไว้ "
        "ภายใต้ พระราชบัญญัติ นี้ เพื่อ ความ คุ้มครอง"
    )
    finding = Finding(
        jurisdiction="Thailand",
        indicator="P6-I4",
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=make_citation(),
        verbatim_text=thai_quote,
        verbatim_text_translation=VERBATIM,
        language="th",
        reasoning="Establishes a conditional cross-border transfer regime.",
        temporal_status="CURRENT",
        discovery_tag="KNOWN",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=make_signoff(),
    )

    csv_text = engine.export_csv([finding]).decode("utf-8-sig")
    row = next(csv.DictReader(io.StringIO(csv_text)))
    assert row["Verbatim Snippet"] == thai_quote
    assert row["Discovery Tag"] == "KNOWN"
    # The Notes column flags that an English translation accompanies the snippet.
    assert "translation" in row["Notes"].lower()


# --------------------------------------------------------------------------- #
# XLSX (R11.2, R11.3)
# --------------------------------------------------------------------------- #


def test_xlsx_has_header_and_one_row_per_signed_finding() -> None:
    engine = ExportEngine()
    findings = [
        make_finding(indicator="P6-I4"),
        make_finding(indicator="P6-I5"),
        make_finding(indicator="P6-I1", signed_off=False),
    ]

    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(engine.export_xlsx(findings)))
    sheet = workbook.active

    header = [cell.value for cell in sheet[1]]
    assert tuple(header) == EXPORT_COLUMNS
    # Header + 2 signed findings (unsigned excluded).
    assert sheet.max_row == 3


def test_xlsx_row_carries_verbatim_and_citation() -> None:
    engine = ExportEngine()

    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(engine.export_xlsx([make_finding(indicator="P6-I4")])))
    sheet = workbook.active

    header = [cell.value for cell in sheet[1]]
    values = [cell.value for cell in sheet[2]]
    record = dict(zip(header, values, strict=False))

    assert record["Indicator ID"] == "P6-I4"
    assert record["Verbatim Snippet"] == VERBATIM
    assert record["Law Name"] == "Personal Data Protection Act 2012"
    assert record["Article / Section"] == "Section 26(2)"
    assert record["Discovery Tag"] == "NEW"
    assert record["Confidence"] == 0.94


def test_empty_input_produces_valid_empty_outputs() -> None:
    engine = ExportEngine()

    assert engine.export_json([]) == {
        "framework": "RDTII",
        "model_version": None,
        "processing_time": None,
        "ocr_quality_cer": None,
        "indicator_count": 0,
        "finding_count": 0,
        "indicators": {},
    }

    csv_text = engine.export_csv([]).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(csv_text))
    assert tuple(reader.fieldnames) == EXPORT_COLUMNS
    assert list(reader) == []

    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(engine.export_xlsx([])))
    assert workbook.active.max_row == 1


def test_custom_framework_label_in_json_envelope() -> None:
    engine = ExportEngine(framework="DIGITAL-TRADE")
    result = engine.export_json([make_finding()])
    assert result["framework"] == "DIGITAL-TRADE"


def test_official_workbook_header_matches_exact_csv_schema() -> None:
    """Generated columns equal the literal worksheet-row-4 header tuple."""
    from pathlib import Path

    from openpyxl import load_workbook

    workbook = Path(__file__).resolve().parents[2] / "Round 1 Submission Templates" / "Round 1 Submission Templates" / "OUTPUT_TEMPLATE_31MAY.xlsx"
    sheet = load_workbook(workbook, read_only=True, data_only=True)["Output Data"]
    official = tuple(cell.value for cell in sheet[4])

    assert official == EXPORT_COLUMNS
    assert len(EXPORT_COLUMNS) == 13
