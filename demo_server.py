#!/usr/bin/env python3
"""RDTII-AEGIS — live demo backend for the Audit UI.

This is a *demo convenience* launcher (not part of the graded reviewer flow,
which is ``run.py``). It boots the real FastAPI backend with findings already
loaded so the React Audit UI has something to review on stage:

1. compiles the Pillar 6 & 7 indicators,
2. ingests the local "Sample Kit" through the SAME offline pipeline ``run.py``
   uses (pypdf text + deterministic keyword/deontic stub classifier — no Ollama,
   Neo4j, Qdrant or Playwright),
3. runs the analysis for a jurisdiction so verified findings populate the API's
   in-memory store,
4. serves the bearer-protected REST API on http://localhost:8000 with a fixed
   demo token, and
5. prints the finding IDs you can paste into the Audit UI's "Finding ID" box.

Usage (PowerShell)::

    python demo_server.py                 # Malaysia, pillars 6 & 7
    python demo_server.py --country SG
    python demo_server.py --country MY --port 8000

Then, in a second terminal::

    cd frontend
    npm install        # first time only
    npm run dev        # opens http://localhost:3000

The Vite dev server proxies ``/api`` to this backend, and the UI is pre-wired
with the same demo token (frontend/.env.development), so it "just works".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

# Make the in-tree aegis package importable, and import run.py's proven helpers
# so the demo uses exactly the same ingestion + classification as the CLI.
REPO_ROOT = Path(__file__).resolve().parent
_SRC = REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEMO_TOKEN = "demo-token"  # matches frontend/.env.development


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="demo_server.py",
        description="Launch the RDTII-AEGIS API with demo findings for the Audit UI.",
    )
    parser.add_argument("--country", default="MY", help="Country code/name (default: MY).")
    parser.add_argument(
        "--pillar", action="append", default=None,
        help="Pillar(s) to load (default: 6 and 7). Repeatable/comma-listable.",
    )
    parser.add_argument("--sample-dir", default="Sample Kit", help="Sample legislation dir.")
    parser.add_argument("--port", type=int, default=8000, help="API port (default: 8000).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed.")
    args = parser.parse_args(argv)

    # --- pin the demo bearer token before settings are read/cached ---------- #
    import os

    os.environ["AEGIS_API_BEARER_TOKEN"] = DEMO_TOKEN

    import run  # the CLI module (adds src to path on import); reuse its helpers
    import uvicorn

    from aegis.api import AegisServices, create_app
    from aegis.config import AegisSettings
    from aegis.orchestration import default_extractor

    country_code, country_name = run.resolve_country(args.country)
    pillars = run.resolve_pillars(args.pillar or ["6", "7"])

    log = run.RunLogger(REPO_ROOT / "logs", f"demo-{country_code}")
    log.log(f"DEMO server bootstrapping for {country_name} ({country_code}), pillars={pillars}")

    compiled = run.load_compiled_indicators(pillars, log)

    sample_dir = (REPO_ROOT / args.sample_dir).resolve()
    documents, extraction_cache = run.build_sample_corpus(
        sample_dir,
        jurisdiction=country_name,
        max_pages=run._DEFAULT_MAX_PAGES,
        log=log,
        split_volumes=True,
    )

    from aegis.agents.negative_evidence import CrawlStats

    stats = CrawlStats(docs_scanned=len(documents), portals_crawled=1)

    def discover(jurisdiction: str, indicator_ids: list[str]):
        return SimpleNamespace(documents=documents, stats=stats, failures=[])

    def extractor(doc):
        cached = extraction_cache.get(doc.document_id)
        return cached if cached is not None else default_extractor(doc)

    classifier = run.DeterministicStubClassifier()

    settings = AegisSettings(_env_file=None, api_bearer_token=DEMO_TOKEN)
    services = AegisServices(
        indicators=compiled,
        discover=discover,
        classifier=classifier,
        extractor=extractor,
    )

    # Run the analysis so the API's finding store is populated for the UI.
    record = services.start_analysis(
        jurisdiction=country_name,
        indicators=[ci.indicator_id for ci in compiled],
        seed=args.seed,
    )
    findings = services.list_findings(jurisdiction=country_name)

    log.log(f"analysis status={record.status}, findings={len(findings)}")
    log.close()

    # --- print the finding IDs to paste into the Audit UI ------------------- #
    print("\n" + "=" * 70)
    print(f"  RDTII-AEGIS demo backend ready — {country_name} ({country_code})")
    print("=" * 70)
    print(f"  API:        http://localhost:{args.port}")
    print(f"  Auth token: {DEMO_TOKEN}  (already wired into the UI)")
    print(f"  Findings loaded: {len(findings)}")
    if findings:
        print("\n  Paste one of these Finding IDs into the Audit UI:")
        for env in findings:
            f = env.finding
            print(f"    - {env.finding_id}")
            print(f"        {f.jurisdiction} · {f.indicator} · conf={f.confidence}")
    else:
        print("\n  (No findings were produced for this country from the sample kit.)")
    print("\n  Next: in a second terminal ->  cd frontend ; npm run dev")
    print("  Then open http://localhost:3000 and paste a Finding ID above.")
    print("=" * 70 + "\n")

    app = create_app(services=services, settings=settings)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
