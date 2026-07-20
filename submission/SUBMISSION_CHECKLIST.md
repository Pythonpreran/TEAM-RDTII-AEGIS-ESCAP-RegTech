# Round 1 Submission Checklist — Corrective hardening

## Prototype
- [x] Round-1 economies are Singapore, Australia, Malaysia.
- [x] Authoritative indicator set is Pillar 6: P6-I1–P6-I4 and Pillar 7: P7-I1–P7-I5.
- [x] Deterministic classifier is the lightweight default; Ollama is optional.
- [x] Surya is preferred OCR; EasyOCR is the fallback; neither is loaded by default.
- [x] Country-safe ingestion rejects conflicting or unresolved source jurisdiction.
- [x] Live portal failures are logged; unavailable network discovery produces no invented evidence.

## Structured output
- [x] CSV remains exactly 13 columns; Coverage remains JSON-only.
- [x] `Last Amended` contains only sourced amendment metadata, never `IN_FORCE`.
- [x] Unresolved law references/metadata remain blank rather than guessed.
- [x] NEW/KNOWN matching is jurisdiction + law + provision scope + indicator safe.
- [x] Unsafe Singapore/Australia artifacts derived from Malaysia PDPA are removed.
- [ ] Regenerate Singapore/Australia only after country-matched official source documents are available and legally reviewed.
- [ ] Have a human reviewer approve each candidate through the Audit UI/API.
- [ ] Validate each final CSV against `OUTPUT_TEMPLATE_31MAY.xlsx` immediately before upload.

## Human review obligations
- [ ] Review every exported row against the official Round-1 master database and source law.
- [ ] Confirm the indicator-specific legal semantics, especially negative indicators P7-I1/P7-I2, localization, conditional transfers, minimum retention, DPIA/DPO, and government access/interception.
- [ ] Confirm official source URL, law number/reference, amendment year, provision locator, and verbatim text.
- [ ] Do not submit artifacts carrying `demo-only-synthetic-reviewer`.
- [ ] Do not claim a guaranteed score, guaranteed win, or zero hallucination.

## Video/deck
- [ ] Present unrelated scanned procurement documents only as OCR/extraction resilience demos, never as Pillar 6/7 findings.
- [ ] Prefer a country-matched privacy/cybersecurity scan if one is available locally.
- [ ] State clearly that deterministic rules are the safe default and Ollama is optional.
- [ ] Show the real reviewer signoff control before a row is exported.

## Final validation
- [ ] `python -m pytest -q`
- [ ] `ruff check .`
- [ ] `cd frontend && npm test` (if frontend changed)
- [ ] Confirm no Ollama/dev server/background process remains running.
- [ ] Clean-clone install and reviewer command test.
