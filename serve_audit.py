#!/usr/bin/env python3
"""Start the AEGIS API server with findings pre-loaded from output.json files.

Usage:
    python serve_audit.py
    python serve_audit.py --load output_sg/output.json output_au/output.json output_my/output.json
    python serve_audit.py --load-dir submission_output

Opens on http://127.0.0.1:8000 with findings ready for the Audit UI.
The frontend (npm run dev) connects to this API when VITE_AEGIS_DEMO=false.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make aegis importable
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def load_findings_into_services(services, json_files: list[Path]) -> int:
    """Load findings from output.json files into the AegisServices in-memory store."""
    from aegis.models.finding import Finding, Citation, HumanSignoff, FindingType, VerificationPath
    from aegis.models.enums import AuthorityTier
    from aegis.graph.service import make_finding_id

    loaded = 0
    for json_path in json_files:
        if not json_path.exists():
            print(f"  SKIP {json_path} (not found)")
            continue

        data = json.loads(json_path.read_text(encoding="utf-8"))
        indicators = data.get("indicators", {})

        for indicator_id, ind_data in indicators.items():
            for f in ind_data.get("findings", []):
                cit = f.get("citation", {})
                citation = Citation(
                    document_title=cit.get("document_title", ""),
                    source_url=cit.get("source_url", ""),
                    retrieval_timestamp=cit.get("retrieval_timestamp", ""),
                    document_sha256=cit.get("document_sha256", "0" * 64),
                    article=cit.get("article"),
                    section=str(cit.get("section", "") or ""),
                    paragraph=str(cit.get("paragraph", "") or ""),
                    char_offset_start=cit.get("char_offset_start", 0),
                    char_offset_end=cit.get("char_offset_end", 0),
                    authority_tier=AuthorityTier(cit.get("authority_tier", 1)),
                )

                signoff_data = f.get("human_signoff")
                signoff = None
                # When loading for audit review, strip auto-signoff so findings
                # appear as PENDING in the UI (reviewer must approve/reject).
                if signoff_data and signoff_data.get("reviewer_id") != "demo-only-synthetic-reviewer":
                    signoff = HumanSignoff(
                        reviewer_id=signoff_data.get("reviewer_id", ""),
                        decision=signoff_data.get("decision", "APPROVE"),
                        timestamp=signoff_data.get("timestamp", ""),
                    )

                vp_data = f.get("verification_path", {})
                verification_path = VerificationPath(
                    llm_found=vp_data.get("llm_found", True),
                    keyword_baseline_found=vp_data.get("keyword_baseline_found", True),
                    paths_agree=vp_data.get("paths_agree", True),
                )

                finding = Finding(
                    jurisdiction=f.get("jurisdiction", ""),
                    indicator=f.get("indicator", indicator_id),
                    finding=FindingType(f.get("finding", "POSITIVE")),
                    confidence=f.get("confidence", 0.0),
                    citation=citation,
                    verbatim_text=f.get("verbatim_text", ""),
                    verbatim_text_translation=f.get("verbatim_text_translation"),
                    language=f.get("language", "en"),
                    reasoning=f.get("reasoning", ""),
                    cross_references=f.get("cross_references", []),
                    temporal_status=f.get("temporal_status"),
                    amendment_note=f.get("amendment_note"),
                    discovery_tags=f.get("discovery_tags", []),
                    discovery_tag=f.get("discovery_tag", "NEW"),
                    coverage=f.get("coverage"),
                    verification_path=verification_path,
                    human_signoff=signoff,
                )

                fid = make_finding_id(finding)
                services._findings[fid] = finding
                loaded += 1

        print(f"  Loaded {json_path.name}: {len(indicators)} indicator(s)")

    return loaded


def main():
    parser = argparse.ArgumentParser(description="Start AEGIS API with pre-loaded findings")
    parser.add_argument("--load", nargs="*", default=[], help="output.json file(s) to load")
    parser.add_argument("--load-dir", default=None, help="Directory containing country subdirs with output.json")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    # Collect JSON files to load
    json_files: list[Path] = []
    if args.load:
        json_files.extend(Path(f) for f in args.load)
    if args.load_dir:
        load_dir = Path(args.load_dir)
        for sub in sorted(load_dir.iterdir()):
            candidate = sub / "output.json" if sub.is_dir() else sub
            if candidate.exists() and candidate.suffix == ".json":
                json_files.append(candidate)

    # Auto-discover if nothing specified
    if not json_files:
        for pattern in ["output_*/output.json", "submission_output/*/output.json", "demo/output.json"]:
            json_files.extend(sorted(Path(".").glob(pattern)))

    # Create the app with pre-loaded findings
    from aegis.api.app import create_app
    from aegis.api.services import AegisServices

    services = AegisServices()

    if json_files:
        print(f"\nLoading findings from {len(json_files)} file(s)...")
        count = load_findings_into_services(services, json_files)
        print(f"Total: {count} finding(s) loaded into API\n")
    else:
        print("\nNo output.json files found. API will start empty.")
        print("Run: python run.py --country MY --pillar 6,7 --demo-auto-signoff --out-dir output_my")
        print("Then restart this server.\n")

    app = create_app(services=services)

    # Print loaded finding IDs for reference
    if services._findings:
        print("Available finding IDs:")
        for fid in list(services._findings.keys())[:10]:
            f = services._findings[fid]
            print(f"  {fid[:12]}... → {f.jurisdiction} {f.indicator} ({f.discovery_tag})")
        if len(services._findings) > 10:
            print(f"  ... and {len(services._findings) - 10} more")
        print()

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
