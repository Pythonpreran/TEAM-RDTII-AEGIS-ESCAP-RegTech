# RDTII-AEGIS — Technical Pitch Deck (content)

> Fill this content into `Pitch Deck_REGTECH_rev1.pptx` (12 slides). Each section
> below maps 1:1 to a template slide. Judges include non-technical reviewers, so
> the lead line of each slide is plain-language; technical depth follows.

---

## Slide 1 — Project Title & Team

**RDTII-AEGIS**
*Autonomous Evidence-Graph Intelligence System for Digital-Trade Regulation*

UN Global Hackathon on AI for Digital Trade Regulatory Analysis — Round 1
Pillars 6 (Cross-border Data Policies) & 7 (Domestic Data Protection & Privacy)
Economies: Singapore · Australia · Malaysia

Team members:
- [Technical Lead] — AI architecture, OCR, extraction & mapping pipeline
- [Substantive Lead] — Legal/policy analysis, RDTII mapping, output QA

---

## Slide 2 — Executive Summary

RDTII-AEGIS is an **open-source, self-hosted AI system** that automates both
hackathon tasks end-to-end:

- **Task 1 (Discovery):** crawls official government legal portals and retrieves
  the relevant legislation — including scanned/image PDFs.
- **Task 2 (Mapping):** extracts each provision, maps it to the exact RDTII
  indicator, and records a **verbatim citation** with an article-level reference
  and a NEW/KNOWN discovery tag.

**Why it fits Pillars 6 & 7:** the indicator set is data-driven (YAML), so the
Pillar 6 (P6-I1…I4) and Pillar 7 (P7-I1…I5) definitions from the official RDTII
2.1 Round-1 database are loaded exactly, with no code changes.

**Core tech:** Surya/EasyOCR (GPU) · BGE-M3 semantic retrieval · Qwen/Llama via
Ollama (open-weight, swappable) · a 5-layer anti-hallucination framework ·
Neo4j evidence graph · React human-in-the-loop audit UI.

**Differentiator:** every output row is auditable — an exact verbatim snippet a
legal expert can verify against the source in seconds, and nothing exports
without human sign-off.

---

## Slide 3 — Problem Statement

Digital-trade regulations are **hard to find, interpret, compare, and verify**:

- **Scattered & non-standard sources** — every economy publishes law on a
  different portal, many with anti-bot barriers, JavaScript rendering, or no
  single repository.
- **Unstructured formats** — scanned/image PDFs, inconsistent layouts, multi-law
  consolidated volumes, and non-English text.
- **Interpretation is subtle** — a sectoral rule is not a horizontal framework;
  an advisory "should" is not a binding "shall"; an amendment may exist only as a
  scan while the consolidated act is stale.
- **AI tools hallucinate** — they invent citations, mismap provisions, or pull
  outdated law, which is unacceptable for a policy index.

Manual coding is accurate but slow and unscalable across 11+ economies and 12
pillars. Naive automation is fast but untrustworthy. The gap is a system that is
**both automated and verifiable**.

---

## Slide 4 — Objective of the Project

Build an engine that a reviewer can hand a **country + pillar** and get back a
**structured, fully-cited, audit-ready** set of RDTII findings — with no manual
steps. Specifically:

1. **Automated evidence discovery** across official portals (Task 1).
2. **Legal-text extraction** from HTML, native PDF, and scanned/image PDF (OCR).
3. **Regulatory mapping** of each provision to the correct RDTII 6.x / 7.x
   indicator.
4. **Citation verification** — exact article/section + verbatim snippet, with
   NEW vs KNOWN discovery tagging.
5. **Zero-hallucination guarantee** via layered verification + human sign-off.
6. **Reproducibility & portability** — deterministic runs; runs on a reviewer's
   machine with an open-weight fallback.

---

## Slide 5 — System Architecture / Overview

```
 Country + Pillar
       │
       ▼
┌──────────────────────────── TASK 1 — Discovery ────────────────────────────┐
│  Portal Registry (SG/AU/MY) → resilient crawler (JS render, per-portal      │
│  failure logging) → SHA-256 dedup + full provenance → authority-tier class. │
└─────────────────────────────────────────────────────────────────────────────┘
       │  stored, provenance-bound documents
       ▼
┌──────────────────────────── Extraction Engine ─────────────────────────────┐
│  format detection → HTML | native-PDF (Docling) | scanned-PDF (Surya/EasyOCR│
│  + LLM legal-vocab correction) → single canonical buffer w/ exact offsets   │
└─────────────────────────────────────────────────────────────────────────────┘
       │  clauses (page-tagged, offset-faithful)
       ▼
┌──────────────────────────── TASK 2 — Mapping ──────────────────────────────┐
│  Pass-1 BGE-M3 semantic retrieval → Pass-2 Qwen chain-of-thought classify   │
│  → Citation Engine (verbatim slice, never LLM-regenerated)                  │
└─────────────────────────────────────────────────────────────────────────────┘
       │  candidate findings
       ▼
┌────────────── 5-Layer Anti-Hallucination Framework ────────────────────────┐
│  L1 context isolation · L2 verbatim locking · L3 dual-path (LLM vs keyword) │
│  · L4 authority gate · L5 confidence bands → human sign-off gates export    │
└─────────────────────────────────────────────────────────────────────────────┘
       │
       ▼
  Evidence Graph (Neo4j)  →  Audit UI (React)  →  Export (CSV/JSON, 13 cols)
```

Supporting agents: Cross-Reference (inter-law citations), Temporal (versions,
amendments, supersession), Negative-Evidence (proves *absence* with an audit
trail), Active-Learning (reviewer corrections become few-shot examples).

---

## Slide 6 — Technology Solution / Innovative Features

**Tech stack (all open-source / open-weight):**
- **OCR:** Surya (primary, high accuracy, GPU) + EasyOCR (fast fallback, GPU→CPU)
- **Embedding / retrieval:** BGE-M3 multilingual (Qdrant vector store)
- **Reasoning / mapping:** Qwen 2.5 / Llama 3.1 8B via **Ollama** — swappable by a
  single config value (`AEGIS_REASONER_MODEL`), no code change
- **Extraction:** Docling (native PDF), custom HTML legal-structure parser
- **Graph / store:** Neo4j (evidence graph), PostgreSQL (checkpoints/corrections)
- **Orchestration:** LangGraph stateful pipeline with deterministic replay
- **UI:** React 18 + TypeScript human-in-the-loop audit interface

**Innovative features:**
1. **5-layer anti-hallucination framework** — verbatim snippets are *sliced from
   the source buffer*, never generated by the LLM.
2. **Dual-path verification** — an independent keyword/deontic baseline runs
   alongside the LLM; disagreements are flagged for human review.
3. **NEW vs KNOWN discovery tagging** against the RDTII 2.1 database — the brief's
   single biggest accuracy differentiator.
4. **Engine-swappable by config** (OCR + LLM) — no vendor lock-in.

**Licensing:** Apache 2.0 (code) — all model weights open-weight.

---

## Slide 7 — Backend Logic (1 of 2)

**Discovery → Extraction → Retrieval**
- **Discovery:** the Portal Registry maps each economy to its official portal
  (e.g. `sso.agc.gov.sg`, `legislation.gov.au`, `lom.agc.gov.my`). The crawler
  renders JS, selects candidates by keyword + BGE-M3 semantic match, records
  per-portal failures and continues, and SHA-256-dedups every document with full
  provenance stored transactionally.
- **Extraction:** format is detected per document (HTML / native PDF /
  scanned PDF). Scanned/image PDFs are OCR'd (Surya, GPU) and cleaned by a
  legal-vocabulary LLM correction pass. All formats reduce to **one canonical
  normalized buffer with exact character offsets**, so a citation always points
  at real source bytes.
- **Chunking / retrieval:** legal-hierarchy-aware clauses (Act › Part › Section ›
  Subsection › Clause). **Hybrid** search: Pass-1 BGE-M3 dense semantic retrieval
  (top-k per indicator) then Pass-2 LLM evaluation — combining recall (semantic)
  with precision (LLM reasoning).

## Slide 7 — Backend Logic (2 of 2)

**Mapping → Citation guarantee**
- **Mapping:** each retrieved clause is evaluated by the Qwen chain-of-thought
  classifier against the indicator's compiled prompt (definition + few-shot
  examples), returning strict JSON: finding, confidence, ≥20-word verbatim quote,
  matched indicator, one-sentence reasoning. Ambiguous / advisory-vs-binding edge
  cases are resolved by the deontic dual-path check and flagged when the two
  paths disagree.
- **Citation = source 100%:** the verbatim snippet is an **exact slice** of the
  canonical buffer between recorded offsets — the LLM never rewrites it
  (Layer 2 verbatim locking rejects any drift > 5% Levenshtein). Tier-3 sources
  can never be authoritative (Layer 4); confidence < 0.6 is rejected (Layer 5);
  and **no finding exports without recorded human sign-off**.

**Example input → output:**
- *Input clause:* "An organisation shall not transfer any personal data to a
  country outside Singapore except in accordance with prescribed requirements…"
- *Output row:* Economy=Singapore · Indicator=P6-I1 · Article/Section=s.26(1) ·
  Discovery Tag=NEW · Verbatim Snippet="An organisation shall not transfer…" ·
  Source URL=sso.agc.gov.sg/Act/PDPA2012 · Confidence=0.93

---

## Slide 8 — Evaluation Metrics / Performance

- **Framework alignment:** provisions mapped to the correct RDTII indicator,
  validated against the ESCAP published profiles (agreement / disagreement tally,
  each disagreement attributed to the indicator + differing finding).
- **Citation fidelity:** verbatim snippet matches source (Levenshtein < 5%);
  exact article/section + page-level location ref.
- **Discovery of NEW evidence:** NEW vs KNOWN tag against the RDTII 2.1 database —
  the accuracy differentiator (worth 20 of 40 substantive points).
- **OCR quality:** character-error-rate proxy (raw vs legal-vocab-corrected),
  target < 5%.
- **Technical resilience:** end-to-end with no manual steps; live-portal crawl;
  scanned-PDF OCR; deterministic reproducible runs (fixed seed → identical
  output, verified byte-for-byte).
- **Correctness guarantees:** 43 formal properties encoded as property-based
  tests (Hypothesis, 100+ cases each); **717 automated tests passing.**

---

## Slide 9 — Demo / Preview

Live demo flow (also the screen-recording script):
1. `python run.py --country India --pillar 6,7 --sample-dir "Sample Kit" --ocr on
   --ocr-engine surya` → engine OCRs a **scanned** statute on the GPU and emits a
   structured, cited row (the deliverable-#4 requirement).
2. Open `output.csv` → point at Indicator ID, Article/Section, Discovery Tag,
   verbatim snippet, source URL.
3. Open the **Audit UI** → indicator vs source side-by-side, verbatim highlight,
   review actions, mandatory sign-off.
4. Show reproducibility: same seed → identical output.

---

## Slide 10 — Innovation & Competitive Advantage

- **Verifiability over black-box:** every row is auditable; verbatim snippets are
  sliced, not generated. Most tools output conclusions — we output evidence.
- **Zero-hallucination by construction:** 5 independent gates + dual-path +
  human sign-off, not a single LLM prompt.
- **Handles the hard cases:** scanned PDFs (OCR), multi-law volumes (splitting),
  non-English text, sectoral-vs-horizontal and advisory-vs-binding distinctions.
- **NEW-evidence discovery** against the RDTII database — the scoring
  differentiator many teams miss.
- **No vendor lock-in:** open-weight, self-hosted; OCR and LLM swap by config.
- **Runs anywhere:** GPU-accelerated on a dev box, CPU fallback on a reviewer's
  laptop — the same command.

---

## Slide 11 — Scalability & Future Development

- **More economies/languages:** the Portal Registry and indicator YAMLs are
  data-driven; adding an economy = add a portal entry; the OCR/embedding stack is
  already multilingual (final-round: zh, id, ru, mn, lo, tet).
- **More pillars/frameworks:** the Indicator Engine is framework-agnostic — any
  YAML-defined framework compiles with no code change.
- **Real-time monitoring:** the discovery + dedup + temporal agents already
  support re-crawl and supersession, enabling change-tracking dashboards.
- **Value to stakeholders:** ESCAP gets faster, auditable index updates;
  governments/businesses get transparent compliance evidence; researchers get a
  reproducible evidence graph.
- **Expected outcomes:** faster coding cycles, lower compliance-research burden,
  higher trust through full traceability.

---

## Slide 12 — References

- ESCAP Regional Digital Trade Integration Index (RDTII) 2.1 — Guide &
  Round-1 database.
- Surya OCR (datalab-to/surya) — Apache 2.0.
- EasyOCR (JaidedAI) — Apache 2.0.
- BGE-M3 multilingual embeddings (BAAI).
- Qwen 2.5 / Llama 3.1 (open-weight LLMs) via Ollama.
- Docling (document extraction), LangGraph (orchestration), Neo4j, Qdrant,
  PostgreSQL/pgvector.
- Hypothesis (property-based testing), FastAPI, React, fast-check.
- Project source: [repo URL] — Apache 2.0.
