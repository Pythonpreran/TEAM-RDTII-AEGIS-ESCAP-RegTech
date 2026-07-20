"""Unit tests for the FastAPI REST layer (task 17.1).

Exercises the API surface with FastAPI's ``TestClient`` and deterministic fakes
(no Ollama/Neo4j/Postgres/Playwright):

- bearer-token auth: ``/health`` is open; every ``/api/v1`` route requires a
  valid token (SECURITY — no unauthenticated functional routes);
- analyses start/status/resume run the orchestrator core loop and surface its
  documents, portal failures, and accepted findings (R1.1, R1.9, R15.3);
- findings list/detail/cross-references/temporal (R3.1, R4.1, R5.1);
- graph node/compare incl. the query-error structured response (R7.3, R7.5,
  R7.6);
- negative evidence (R6), validation/compare (R16.1), export (R11);
- indicator upload returns 422 naming the missing required field (R9.6) and 201
  on a well-formed definition (R9.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from aegis.agents.negative_evidence import CrawlStats
from aegis.api import AegisServices, create_app
from aegis.citation import CitationEngine
from aegis.classifier.pass2 import Pass2Classifier
from aegis.classifier.retrieval import InMemoryVectorStore, Pass1Retriever
from aegis.config import AegisSettings
from aegis.discovery.crawler import DiscoveryResult, PortalFailure
from aegis.export import ExportEngine
from aegis.graph import InMemoryEvidenceGraph, make_finding_id
from aegis.indicators.compiler import IndicatorEngine
from aegis.indicators.models import DeonticSignals, FewShotExample, Indicator
from aegis.models import (
    AuthorityTier,
    Citation,
    DocFormat,
    Finding,
    FindingType,
    HumanSignoff,
    Provenance,
    StoredDocument,
    VerificationPath,
)
from aegis.validation import (
    GroundTruthValidator,
    InMemoryProfileRegistry,
    ProfileScore,
    PublishedProfile,
)

TOKEN = "test-secret-token"
SOURCE_URL = "https://sso.agc.gov.sg/Act/PDPA2012"

CLAUSE_BODY = (
    "An organisation shall not transfer any personal data to a country or "
    "territory outside Singapore except in accordance with requirements "
    "prescribed under this Act to ensure a comparable standard of protection "
    "for the personal data so transferred to the receiving jurisdiction."
)

HTML_DOC = (
    "<html><head><title>Personal Data Protection Act 2012</title></head>"
    "<body>"
    "<h2>Section 26. Transfer of personal data outside Singapore</h2>"
    f"<p>{CLAUSE_BODY}</p>"
    "</body></html>"
).encode()

VALID_YAML = """
framework: "RDTII 2.1"
pillar: 6
name: "Cross-Border Data Policies"
indicators:
  - id: "6.4"
    name: "Cross-border data transfer"
    definition: "Whether the law restricts cross-border transfer of personal data."
    keywords:
      - "transfer"
      - "personal data"
    deontic_signals:
      mandatory: ["shall", "must"]
      advisory: ["should"]
    few_shot_examples:
      - text: "Data may be sent abroad freely."
        finding: "NO"
        reasoning: "No restriction."
"""

# Same definition but missing the required ``pillar`` field (R9.6).
YAML_MISSING_FIELD = """
framework: "RDTII 2.1"
name: "Cross-Border Data Policies"
indicators:
  - id: "6.4"
    name: "Cross-border data transfer"
    definition: "Whether the law restricts cross-border transfer of personal data."
    keywords:
      - "transfer"
    deontic_signals:
      mandatory: ["shall"]
      advisory: ["should"]
    few_shot_examples:
      - text: "Data may be sent abroad freely."
        finding: "NO"
        reasoning: "No restriction."
"""


# --------------------------------------------------------------------------- #
# Fakes / helpers
# --------------------------------------------------------------------------- #


def make_stored_document(
    *, document_id: str = "pdpa-2012", tier: AuthorityTier = AuthorityTier.TIER_1
) -> StoredDocument:
    provenance = Provenance(
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_type=DocFormat.HTML,
        jurisdiction="Singapore",
        authority_tier=tier,
        sha256="0" * 64,
    )
    return StoredDocument.create(
        document_id=document_id, content=HTML_DOC, provenance=provenance
    )


def make_indicator(indicator_id: str = "6.4"):
    indicator = Indicator(
        id=indicator_id,
        name="Cross-border data transfer",
        definition="Whether the law restricts cross-border transfer of personal data.",
        keywords=["transfer", "personal data", "outside"],
        deontic_signals=DeonticSignals(mandatory=["shall"], advisory=["should"]),
        few_shot_examples=[
            FewShotExample(
                text="Data may be sent abroad freely.",
                finding="NO",
                reasoning="No restriction is imposed.",
            )
        ],
    )
    return IndicatorEngine().compile_indicator("RDTII", 6, indicator)


class FakeReasoner:
    """Deterministic reasoner backbone replaying a positive verdict."""

    def __init__(self, *, quote: str, confidence: float = 0.9) -> None:
        self._quote = quote
        self._confidence = confidence

    def generate(self, role, prompt, *, options=None, **kwargs):  # noqa: ANN001
        return {
            "response": (
                f'{{"indicator": "6.4", "finding": "POSITIVE", '
                f'"confidence": {self._confidence}, "quote": "{self._quote}", '
                f'"reasoning": "Restricts cross-border transfer."}}'
            )
        }


def _unit_embedder(texts: Sequence[str]) -> list[list[float]]:
    return [[1.0, 0.0, 0.0] for _ in texts]


def build_classifier() -> Pass2Classifier:
    return Pass2Classifier(
        reasoner=FakeReasoner(quote=CLAUSE_BODY),
        retriever=Pass1Retriever(embedder=_unit_embedder, store=InMemoryVectorStore()),
        citation_engine=CitationEngine(),
    )


def make_finding(
    *, indicator: str = "6.4", jurisdiction: str = "Singapore", signed_off: bool = True
) -> Finding:
    citation = Citation(
        document_title="Personal Data Protection Act 2012",
        source_url=SOURCE_URL,
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_sha256="a" * 64,
        article="26",
        section="1",
        paragraph=None,
        char_offset_start=100,
        char_offset_end=400,
        authority_tier=AuthorityTier.TIER_1,
    )
    signoff = (
        HumanSignoff(
            reviewer_id="analyst-07",
            decision="APPROVE",
            timestamp=datetime(2026, 6, 16, 9, 0, tzinfo=UTC),
        )
        if signed_off
        else None
    )
    return Finding(
        jurisdiction=jurisdiction,
        indicator=indicator,
        finding=FindingType.POSITIVE,
        confidence=0.94,
        citation=citation,
        verbatim_text=CLAUSE_BODY,
        reasoning="Establishes a conditional cross-border transfer regime.",
        cross_references=["Second Schedule", "S.65 Regulations"],
        temporal_status="CURRENT (amended 2020)",
        amendment_note="Amended in 2020.",
        discovery_tags=["cross-border"],
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=signoff,
    )


def build_services(*, analyses: bool = True, profiles=None) -> AegisServices:
    graph = InMemoryEvidenceGraph()
    validator = GroundTruthValidator(
        InMemoryProfileRegistry(profiles or [])
    )

    def discover(jurisdiction: str, indicator_ids: list[str]) -> DiscoveryResult:
        return DiscoveryResult(
            documents=[make_stored_document()],
            stats=CrawlStats(docs_scanned=1, portals_crawled=1),
            failures=[
                PortalFailure(
                    url="https://example.gov/down",
                    failed_at=datetime(2026, 6, 15, 10, 0, tzinfo=UTC),
                    detail="HTTP 503",
                )
            ],
        )

    return AegisServices(
        graph=graph,
        export_engine=ExportEngine(),
        validator=validator,
        indicator_engine=IndicatorEngine(),
        indicators=[make_indicator("6.4")],
        discover=discover if analyses else None,
        classifier=build_classifier() if analyses else None,
    )


def make_client(services: AegisServices | None = None) -> TestClient:
    settings = AegisSettings(api_bearer_token=TOKEN)
    services = services or build_services()
    app = create_app(services=services, settings=settings)
    return TestClient(app)


def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


# --------------------------------------------------------------------------- #
# Auth (SECURITY)
# --------------------------------------------------------------------------- #


def test_health_is_open() -> None:
    client = make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/v1/indicators"),
        ("get", "/api/v1/findings"),
        ("post", "/api/v1/analyses"),
        ("get", "/api/v1/graph/compare?indicator=6.4"),
        ("post", "/api/v1/negative-evidence"),
        ("get", "/api/v1/export"),
    ],
)
def test_protected_routes_require_token(method: str, path: str) -> None:
    client = make_client()
    resp = getattr(client, method)(path)
    assert resp.status_code == 401
    assert resp.headers.get("WWW-Authenticate") == "Bearer"


def test_wrong_token_is_rejected() -> None:
    client = make_client()
    resp = client.get("/api/v1/indicators", headers={"Authorization": "Bearer nope"})
    assert resp.status_code == 401


def test_non_bearer_scheme_is_rejected() -> None:
    client = make_client()
    resp = client.get("/api/v1/indicators", headers={"Authorization": "Basic abc"})
    assert resp.status_code == 401


def test_valid_token_is_accepted() -> None:
    client = make_client()
    resp = client.get("/api/v1/indicators", headers=auth())
    assert resp.status_code == 200


# --------------------------------------------------------------------------- #
# Indicators (R9.1, R9.6)
# --------------------------------------------------------------------------- #


def test_list_indicators() -> None:
    client = make_client()
    resp = client.get("/api/v1/indicators", headers=auth())
    assert resp.status_code == 200
    ids = {i["indicator_id"] for i in resp.json()}
    assert "6.4" in ids


def test_indicator_upload_succeeds() -> None:
    client = make_client()
    resp = client.post("/api/v1/indicators", content=VALID_YAML, headers=auth())
    assert resp.status_code == 201
    body = resp.json()
    assert body["framework"] == "RDTII 2.1"
    assert body["indicator_count"] == 1
    assert body["indicators"][0]["indicator_id"] == "6.4"


def test_indicator_upload_missing_field_returns_422() -> None:
    client = make_client()
    resp = client.post("/api/v1/indicators", content=YAML_MISSING_FIELD, headers=auth())
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["error"] == "missing_field"
    assert detail["field"] == "pillar"


# --------------------------------------------------------------------------- #
# Analyses (R1.1, R1.9, R15.3)
# --------------------------------------------------------------------------- #


def test_start_status_documents_and_failures() -> None:
    client = make_client()
    start = client.post(
        "/api/v1/analyses",
        json={"jurisdiction": "Singapore", "indicators": ["6.4"], "seed": 7},
        headers=auth(),
    )
    assert start.status_code == 201
    record = start.json()
    run_id = record["run_id"]
    assert record["status"] == "COMPLETED"
    assert record["docs_scanned"] == 1
    assert record["portals_crawled"] == 1
    assert len(record["finding_ids"]) == 1

    # Status endpoint.
    status_resp = client.get(f"/api/v1/analyses/{run_id}", headers=auth())
    assert status_resp.status_code == 200
    assert status_resp.json()["run_id"] == run_id

    # Documents endpoint (R1.5, R2.5).
    docs = client.get(f"/api/v1/analyses/{run_id}/documents", headers=auth())
    assert docs.status_code == 200
    assert docs.json()[0]["document_id"] == "pdpa-2012"
    assert docs.json()[0]["title"]  # title derived by the extractor

    # Portal failures (R1.9).
    failures = client.get(f"/api/v1/analyses/{run_id}/portal-failures", headers=auth())
    assert failures.status_code == 200
    assert failures.json()[0]["url"] == "https://example.gov/down"

    # Document structure (R2.5, R2.6).
    structure = client.get(
        "/api/v1/documents/pdpa-2012/structure", headers=auth()
    )
    assert structure.status_code == 200
    assert structure.json()["normalized_text"]
    assert structure.json()["structure"]


def test_resume_analysis() -> None:
    client = make_client()
    start = client.post(
        "/api/v1/analyses",
        json={"jurisdiction": "Singapore", "indicators": ["6.4"]},
        headers=auth(),
    )
    run_id = start.json()["run_id"]
    resume = client.post(f"/api/v1/analyses/{run_id}/resume", headers=auth())
    assert resume.status_code == 200
    assert resume.json()["run_id"] == run_id


def test_analysis_status_unknown_run_404() -> None:
    client = make_client()
    resp = client.get("/api/v1/analyses/does-not-exist", headers=auth())
    assert resp.status_code == 404


def test_analyses_disabled_returns_503() -> None:
    client = make_client(build_services(analyses=False))
    resp = client.post(
        "/api/v1/analyses",
        json={"jurisdiction": "Singapore"},
        headers=auth(),
    )
    assert resp.status_code == 503


# --------------------------------------------------------------------------- #
# Findings (R3.1, R4.1, R5.1)
# --------------------------------------------------------------------------- #


def test_findings_list_detail_crossrefs_temporal() -> None:
    client = make_client()
    run = client.post(
        "/api/v1/analyses",
        json={"jurisdiction": "Singapore", "indicators": ["6.4"]},
        headers=auth(),
    ).json()
    finding_id = run["finding_ids"][0]

    listing = client.get("/api/v1/findings", headers=auth())
    assert listing.status_code == 200
    assert any(f["finding_id"] == finding_id for f in listing.json())

    # Filter by indicator.
    filtered = client.get("/api/v1/findings?indicator=6.4", headers=auth())
    assert all(f["finding"]["indicator"] == "6.4" for f in filtered.json())

    detail = client.get(f"/api/v1/findings/{finding_id}", headers=auth())
    assert detail.status_code == 200
    assert detail.json()["finding"]["indicator"] == "6.4"

    xrefs = client.get(
        f"/api/v1/findings/{finding_id}/cross-references", headers=auth()
    )
    assert xrefs.status_code == 200
    assert xrefs.json()["finding_id"] == finding_id

    temporal = client.get(f"/api/v1/findings/{finding_id}/temporal", headers=auth())
    assert temporal.status_code == 200
    assert "temporal_status" in temporal.json()


def test_finding_detail_unknown_404() -> None:
    client = make_client()
    resp = client.get("/api/v1/findings/unknown", headers=auth())
    assert resp.status_code == 404


# --------------------------------------------------------------------------- #
# Graph (R7.3-R7.7, R15.2)
# --------------------------------------------------------------------------- #


def test_graph_node_and_compare() -> None:
    graph = InMemoryEvidenceGraph()
    finding = make_finding(indicator="6.4", jurisdiction="Singapore")
    node_id = graph.upsert_finding(finding)
    services = build_services()
    services.graph = graph
    # Register the finding so it is discoverable too.
    services._findings[make_finding_id(finding)] = finding  # type: ignore[attr-defined]
    client = make_client(services)

    node = client.get(f"/api/v1/graph/nodes/{node_id}", headers=auth())
    assert node.status_code == 200
    assert node.json()["node_id"] == node_id
    assert node.json()["provenance"]["jurisdiction"] == "Singapore"

    compare = client.get(
        "/api/v1/graph/compare",
        params={"indicator": "6.4", "jurisdictions": ["Singapore"]},
        headers=auth(),
    )
    assert compare.status_code == 200
    assert compare.json()["indicator"] == "6.4"
    assert compare.json()["results"][0]["jurisdiction"] == "Singapore"


def test_graph_node_unknown_404() -> None:
    client = make_client()
    resp = client.get("/api/v1/graph/nodes/nope", headers=auth())
    assert resp.status_code == 404


def test_graph_compare_query_error_returns_502() -> None:
    class BoomGraph(InMemoryEvidenceGraph):
        def compare(self, indicator, jurisdictions):  # noqa: ANN001
            from aegis.graph import ComparativeResult

            return ComparativeResult(
                indicator=indicator,
                jurisdictions=jurisdictions,
                error="QueryError",
                detail="boom",
            )

    services = build_services()
    services.graph = BoomGraph()
    client = make_client(services)
    resp = client.get(
        "/api/v1/graph/compare",
        params={"indicator": "6.4", "jurisdictions": ["Singapore"]},
        headers=auth(),
    )
    assert resp.status_code == 502
    assert resp.json()["detail"]["error"] == "QueryError"


# --------------------------------------------------------------------------- #
# Negative evidence (R6)
# --------------------------------------------------------------------------- #


def test_negative_evidence_confirmed_absence() -> None:
    client = make_client()
    resp = client.post(
        "/api/v1/negative-evidence",
        json={
            "jurisdiction": "Atlantis",
            "indicator": "6.4",
            "docs_scanned": 12,
            "portals_crawled": 3,
            "relevant_clause_count": 0,
        },
        headers=auth(),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "NO_EVIDENCE_FOUND"
    assert body["positive_for_absence"] is True
    assert body["audit_trail"]["documents_scanned"] == 12


def test_negative_evidence_insufficient_coverage() -> None:
    client = make_client()
    resp = client.post(
        "/api/v1/negative-evidence",
        json={
            "jurisdiction": "Atlantis",
            "indicator": "6.4",
            "docs_scanned": 0,
            "portals_crawled": 0,
            "relevant_clause_count": 0,
        },
        headers=auth(),
    )
    assert resp.status_code == 200
    assert resp.json()["outcome"] == "INSUFFICIENT_COVERAGE"


# --------------------------------------------------------------------------- #
# Validation (R16.1)
# --------------------------------------------------------------------------- #


def test_validation_compare() -> None:
    profile = PublishedProfile(
        jurisdiction="Singapore",
        scores=[ProfileScore(indicator="6.4", regulated=True)],
    )
    services = build_services(profiles=[profile])
    # Seed a signed-off positive finding for Singapore/6.4.
    finding = make_finding(indicator="6.4", jurisdiction="Singapore")
    services._findings[make_finding_id(finding)] = finding  # type: ignore[attr-defined]
    client = make_client(services)

    resp = client.get("/api/v1/validation/Singapore", headers=auth())
    assert resp.status_code == 200
    body = resp.json()
    assert body["jurisdiction"] == "Singapore"
    assert body["agreement_count"] == 1
    assert body["disagreement_count"] == 0


def test_validation_no_profile_404() -> None:
    client = make_client(build_services(profiles=[]))
    resp = client.get("/api/v1/validation/Narnia", headers=auth())
    assert resp.status_code == 404


# --------------------------------------------------------------------------- #
# Export (R11)
# --------------------------------------------------------------------------- #


def test_export_json_only_signed_off() -> None:
    services = build_services()
    signed = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=True)
    unsigned = make_finding(indicator="6.5", jurisdiction="Singapore", signed_off=False)
    services._findings[make_finding_id(signed)] = signed  # type: ignore[attr-defined]
    services._findings[make_finding_id(unsigned)] = unsigned  # type: ignore[attr-defined]
    client = make_client(services)

    resp = client.get("/api/v1/export?format=json", headers=auth())
    assert resp.status_code == 200
    body = resp.json()
    # Only the signed-off finding is exported (R11.4).
    assert body["finding_count"] == 1
    assert set(body["indicators"]) == {"6.4"}


def test_export_csv_content_type() -> None:
    services = build_services()
    signed = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=True)
    services._findings[make_finding_id(signed)] = signed  # type: ignore[attr-defined]
    client = make_client(services)

    resp = client.get("/api/v1/export?format=csv", headers=auth())
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert "findings.csv" in resp.headers.get("content-disposition", "")


# --------------------------------------------------------------------------- #
# Review & sign-off (R10.3, R10.6, R8.11, R10.8, R13.1)
# --------------------------------------------------------------------------- #


def _seed_finding(
    services: AegisServices, finding: Finding
) -> str:
    """Register a finding on the services (and graph) and return its node id."""
    finding_id = make_finding_id(finding)
    services._findings[finding_id] = finding  # type: ignore[attr-defined]
    services.graph.upsert_finding(finding)
    return finding_id


@pytest.mark.parametrize("action", ["approve", "reject", "flag", "edit"])
def test_review_persists_decision_bound_to_finding(action: str) -> None:
    """Every reviewer action is persisted bound to the finding id (R10.3, R10.6)."""
    services = build_services()
    finding = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=False)
    finding_id = _seed_finding(services, finding)
    client = make_client(services)

    body = {"decision": action, "reviewer_id": "analyst-07"}
    if action == "edit":
        body["edits"] = {"reasoning": "Tightened wording."}

    resp = client.post(
        f"/api/v1/findings/{finding_id}/review", json=body, headers=auth()
    )
    assert resp.status_code == 201
    payload = resp.json()
    assert payload["finding_id"] == finding_id
    assert payload["decision"] == action.upper()
    assert payload["reviewer_id"] == "analyst-07"
    assert payload["decision_id"] is not None
    assert payload["decided_at"]

    # The decision round-trips out of the review store bound to the finding (R10.6).
    stored = services.review_repository.list_for_finding(finding_id)
    assert len(stored) == 1
    assert stored[0].decision == action.upper()
    assert stored[0].reviewer_id == "analyst-07"


def test_review_edit_of_indicator_feeds_active_learning() -> None:
    """An EDIT that changes the indicator label is fed to Active Learning (R13.1)."""
    services = build_services()
    finding = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=False)
    finding_id = _seed_finding(services, finding)
    client = make_client(services)

    resp = client.post(
        f"/api/v1/findings/{finding_id}/review",
        json={
            "decision": "edit",
            "reviewer_id": "analyst-07",
            "edits": {"indicator": "6.5"},
        },
        headers=auth(),
    )
    assert resp.status_code == 201
    assert resp.json()["correction_recorded"] is True

    # The correction is persisted in the Active Learning correction store (R13.1).
    corrections = services.active_learning._repository.all_corrections()  # type: ignore[attr-defined]
    assert len(corrections) == 1
    correction = corrections[0]
    assert correction.original_label == "6.4"
    assert correction.corrected_label == "6.5"
    assert correction.jurisdiction == "Singapore"
    assert correction.reviewer_id == "analyst-07"
    assert correction.clause_text == finding.verbatim_text


def test_review_edit_without_label_change_does_not_feed_learning() -> None:
    """An EDIT that leaves the indicator unchanged records no correction (R13.1)."""
    services = build_services()
    finding = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=False)
    finding_id = _seed_finding(services, finding)
    client = make_client(services)

    resp = client.post(
        f"/api/v1/findings/{finding_id}/review",
        json={
            "decision": "edit",
            "reviewer_id": "analyst-07",
            "edits": {"indicator": "6.4", "reasoning": "No label change."},
        },
        headers=auth(),
    )
    assert resp.status_code == 201
    assert resp.json()["correction_recorded"] is False
    assert services.active_learning._repository.all_corrections() == []  # type: ignore[attr-defined]


def test_review_unknown_finding_404() -> None:
    """A decision can never bind to a non-existent finding (R10.6)."""
    client = make_client()
    resp = client.post(
        "/api/v1/findings/does-not-exist/review",
        json={"decision": "approve", "reviewer_id": "analyst-07"},
        headers=auth(),
    )
    assert resp.status_code == 404


def test_review_requires_token() -> None:
    client = make_client()
    resp = client.post(
        "/api/v1/findings/any/review",
        json={"decision": "approve", "reviewer_id": "analyst-07"},
    )
    assert resp.status_code == 401


def test_signoff_records_mandatory_signoff_and_enables_export() -> None:
    """Sign-off is recorded and makes the finding exportable (R8.11, R10.8)."""
    services = build_services()
    finding = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=False)
    finding_id = _seed_finding(services, finding)
    assert finding.is_exportable is False
    client = make_client(services)

    resp = client.post(
        f"/api/v1/findings/{finding_id}/signoff",
        json={"reviewer_id": "analyst-07", "decision": "APPROVE"},
        headers=auth(),
    )
    assert resp.status_code == 201
    payload = resp.json()
    assert payload["finding_id"] == finding_id
    assert payload["is_exportable"] is True
    assert payload["human_signoff"]["reviewer_id"] == "analyst-07"
    assert payload["human_signoff"]["decision"] == "APPROVE"

    # The stored finding now carries the sign-off and is exportable (R8.12, R11.4).
    signed = services.get_finding(finding_id).finding
    assert signed.is_exportable is True
    assert signed.human_signoff is not None


def test_signoff_makes_finding_appear_in_export() -> None:
    """A signed-off finding becomes exportable via the export endpoint (R10.8, R11.4)."""
    services = build_services()
    finding = make_finding(indicator="6.4", jurisdiction="Singapore", signed_off=False)
    finding_id = _seed_finding(services, finding)
    client = make_client(services)

    # Before sign-off the finding is excluded from export.
    before = client.get("/api/v1/export?format=json", headers=auth())
    assert before.json()["finding_count"] == 0

    client.post(
        f"/api/v1/findings/{finding_id}/signoff",
        json={"reviewer_id": "analyst-07"},
        headers=auth(),
    )

    after = client.get("/api/v1/export?format=json", headers=auth())
    assert after.json()["finding_count"] == 1


def test_signoff_unknown_finding_404() -> None:
    client = make_client()
    resp = client.post(
        "/api/v1/findings/does-not-exist/signoff",
        json={"reviewer_id": "analyst-07"},
        headers=auth(),
    )
    assert resp.status_code == 404


def test_signoff_requires_token() -> None:
    client = make_client()
    resp = client.post(
        "/api/v1/findings/any/signoff",
        json={"reviewer_id": "analyst-07"},
    )
    assert resp.status_code == 401
