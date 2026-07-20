from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import run
from aegis.export import EXPORT_COLUMNS
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    VerificationPath,
)


class Log:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.ocr_quality_cer = None

    def log(self, message: str) -> None:
        self.messages.append(message)


def _finding() -> Finding:
    quote = (
        "Personal data may be transferred to a place outside Malaysia only where "
        "that place ensures an adequate level of protection comparable to this Act "
        "and the data user complies with every prescribed safeguard before transfer."
    )
    return Finding(
        jurisdiction="Malaysia",
        indicator="P6-I4",
        finding=FindingType.POSITIVE,
        confidence=0.9,
        citation=Citation(
            document_title="Personal Data Protection Act (Act 709) 2010",
            law_number="Act 709",
            source_url="https://example.gov.my/act709.pdf",
            retrieval_timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            document_sha256="a" * 64,
            section="129",
            char_offset_start=0,
            char_offset_end=len(quote),
            authority_tier=AuthorityTier.TIER_1,
        ),
        verbatim_text=quote,
        reasoning="A transfer is conditioned on comparable protection.",
        temporal_status="IN_FORCE",
        last_amended="2024",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
    )


def test_country_safe_ingestion_rejects_renamed_malaysia_law_for_singapore(
    monkeypatch, tmp_path: Path
) -> None:
    source = tmp_path / "Telecommunications Act 1999.pdf"
    source.write_bytes(b"renamed-malaysia-pdf")
    malaysia_text = (
        "LAWS OF MALAYSIA ACT 709 PERSONAL DATA PROTECTION ACT 2010 "
        "ENACTED by the Parliament of Malaysia as follows. "
    ) * 4
    monkeypatch.setattr(run, "_read_pdf_pages", lambda *args: [(1, malaysia_text)])
    log = Log()

    documents, cache = run.build_sample_corpus(
        tmp_path, jurisdiction="Singapore", max_pages=1, log=log
    )

    assert documents == []
    assert cache == {}
    assert any("detected jurisdiction=Malaysia" in message for message in log.messages)


def test_country_safe_ingestion_rejects_malaysia_law_for_australia(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "PERSONAL DATA PROTECTION ACT 2010.pdf"
    source.write_bytes(b"pdf")
    malaysia_text = (
        "LAWS OF MALAYSIA ACT 709 PERSONAL DATA PROTECTION ACT 2010 "
        "ENACTED by the Parliament of Malaysia as follows. "
    ) * 4
    monkeypatch.setattr(run, "_read_pdf_pages", lambda *args: [(1, malaysia_text)])
    documents, _ = run.build_sample_corpus(
        tmp_path, jurisdiction="Australia", max_pages=1, log=Log()
    )
    assert documents == []


def test_filename_without_matching_content_does_not_resolve(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "Telecommunications Act 1999.pdf"
    source.write_bytes(b"unrelated")
    monkeypatch.setattr(
        run,
        "_read_pdf_pages",
        lambda *args: [(1, "LAWS OF MALAYSIA ACT 709 PERSONAL DATA PROTECTION ACT 2010")],
    )

    documents, _ = run.build_sample_corpus(
        tmp_path, jurisdiction="Singapore", max_pages=1, log=Log()
    )

    assert documents == []


def test_default_output_requires_human_signoff(tmp_path: Path) -> None:
    log = Log()
    state = {"accepted_findings": [_finding()]}
    csv_path, json_path = run.write_outputs(state, tmp_path, log)

    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8-sig"))))
    assert rows == []
    assert tuple(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8-sig"))).fieldnames) == EXPORT_COLUMNS
    assert '"finding_count": 0' in json_path.read_text(encoding="utf-8")
    assert any("human signoff required" in message for message in log.messages)


def test_demo_signoff_is_explicit_and_conspicuous(tmp_path: Path) -> None:
    log = Log()
    state = {"accepted_findings": [_finding()]}
    csv_path, json_path = run.write_outputs(
        state, tmp_path, log, demo_auto_signoff=True
    )
    assert len(list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8-sig"))))) == 1
    assert "demo-only-synthetic-reviewer" in json_path.read_text(encoding="utf-8")
    assert any("DEMO ONLY" in message for message in log.messages)


def test_indicator_specific_semantics_reject_generic_words() -> None:
    cls = run.DeterministicStubClassifier
    assert not cls._indicator_semantics_ok(
        "P6-I4", "Unless otherwise agreed, the goods transfer to the buyer on delivery."
    )
    assert not cls._indicator_semantics_ok(
        "P7-I3", "The organisation has a general data retention policy."
    )
    assert not cls._indicator_semantics_ok(
        "P7-I5", "An organisation may disclose personal data to its ordinary service provider."
    )
    assert not cls._indicator_semantics_ok(
        "P7-I1", "The Personal Data Protection Act applies across all sectors."
    )
    assert not cls._indicator_semantics_ok(
        "P7-I2", "The Cybersecurity Act establishes obligations across sectors."
    )


def test_indicator_specific_semantics_accept_required_legal_relationships() -> None:
    cls = run.DeterministicStubClassifier
    assert cls._indicator_semantics_ok(
        "P6-I4",
        "Personal data may be transferred abroad only where the recipient ensures an adequate level of protection.",
    )
    assert cls._indicator_semantics_ok(
        "P7-I3", "A provider shall retain personal data for a period of not less than two years."
    )
    assert cls._indicator_semantics_ok(
        "P7-I5", "An authorised officer may require the provider to disclose personal data to law enforcement."
    )


def test_authoritative_sample_metadata_preserves_supported_precision_and_references() -> None:
    from aegis.source_metadata import KNOWN_SAMPLE_SOURCES

    by_country = {entry.metadata.jurisdiction: entry.metadata for entry in KNOWN_SAMPLE_SOURCES}

    malaysia = by_country["Malaysia"]
    assert malaysia.law_number == "Act 709"
    assert malaysia.last_amended_date is None
    assert malaysia.last_amended_display == "2024"
    assert malaysia.source_reference_type == "escap_inventory"

    singapore = by_country["Singapore"]
    assert singapore.law_number == "Chapter 323"
    assert singapore.last_amended_date is None
    assert singapore.last_amended_display == "December 2021"
    assert singapore.source_reference_type == "official_government"
    assert singapore.source_url == "https://sso.agc.gov.sg/Act/TA1999"

    australia = by_country["Australia"]
    assert australia.law_number == "Act 12 of 1995"
    assert australia.last_amended_date is None
    assert australia.last_amended_display == "October 2024"
    assert australia.source_reference_type == "official_government"
    assert australia.source_url == "https://www.legislation.gov.au/C2004A04868/latest/versions"
