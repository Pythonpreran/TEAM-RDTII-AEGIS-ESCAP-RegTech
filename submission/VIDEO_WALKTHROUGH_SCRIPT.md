# Screen-recording walkthrough — safe script (≤10 minutes)

## 0:00–1:00 — Scope
“This is RDTII-AEGIS, an auditable evidence-mapping prototype for Round-1 Singapore, Australia and Malaysia. Pillar 6 contains P6-I1–P6-I4; Pillar 7 contains P7-I1–P7-I5. The deterministic rules engine is the safe default; local Ollama reasoning is optional.”

Do not promise a score, win, or zero hallucination. Say that layered safeguards reduce unsupported output and that legal review remains mandatory.

## 1:00–3:00 — Country-safe ingestion
Run a Malaysia analysis against the mixed sample directory. Show the log rejecting Singapore/Australia sources and accepting only the jurisdiction-matched Malaysia source. Explain that unknown or conflicting jurisdiction is skipped, never relabelled.

```powershell
python run.py --country MY --pillar 6,7 --sample-dir "Sample Kit" --ocr off --out-dir video_out
```

Show that default CSV/JSON have no rows because verified candidates still require real human signoff.

## 3:00–5:00 — OCR resilience (not legal evidence)
If using `India-Public_Procurement_order_2017.pdf`, label it explicitly as an **OCR/extraction-only demonstration**. It is unrelated procurement material and must not be presented as a relevant Pillar 6/7 finding. Prefer a country-matched privacy/cybersecurity scan if one is locally available.

Surya is the preferred optional engine; EasyOCR is the fallback. Avoid model downloads during the recording by warming only when already installed.

## 5:00–7:00 — Indicator-specific safeguards
Show regression examples:
- generic “unless” does not prove a conditional cross-border transfer regime;
- generic “retention” does not prove a minimum retention period;
- ordinary disclosure does not prove government access/interception;
- P7-I1/P7-I2 require corpus-level absence analysis, not a positive clause keyword.

## 7:00–8:30 — Audit UI and signoff
Open the Audit UI, compare source and evidence, then show a real reviewer action and signoff. Explain that production/submission export is blocked without recorded human approval. If `--demo-auto-signoff` is mentioned, state that it is synthetic demo-only mode and its artifacts must not be submitted.

## 8:30–9:30 — Output integrity
Show the 13-column CSV header and explain that Coverage is JSON-only. Point out official source URLs, blank unresolved metadata, and that `Last Amended` never contains a status such as `IN_FORCE`.

## 9:30–10:00 — Close
“AEGIS automates discovery, extraction, candidate mapping and audit preparation. Final legal interpretation and row-by-row approval remain human responsibilities.”
