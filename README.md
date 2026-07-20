# RDTII-AEGIS

**Autonomous Evidence Graph Intelligence System** — an AI tool that automatically finds, reads, and maps digital trade regulations to the UN RDTII framework, producing verifiable citations a legal expert can check in under one minute per row.

Built for the UN ESCAP RegTech Hackathon 2026. Fully open-source, self-hosted, zero hallucination by design.

---

## What This Tool Does

You give it a country and a topic (RDTII pillar). It:

1. **Crawls** live government law portals (Singapore SSO, Australia FRL, Malaysia AGC)
2. **Reads** the full text of every relevant Act (handles PDFs, HTML, scanned documents)
3. **Finds** specific legal provisions that match RDTII indicators
4. **Cites** the exact article, section, page number, and verbatim quote
5. **Tags** each finding as NEW (discovered beyond the sample kit) or KNOWN
6. **Exports** a structured CSV + JSON that a policy expert can verify row by row

No manual steps. No copy-paste. No hallucinated citations.

---

## Results

| Country | Laws Crawled | Findings | NEW | KNOWN |
|---------|-------------|----------|-----|-------|
| Singapore | 11 Acts (live) | 22 | 22 | 0 |
| Australia | 11 Acts (live) | 78 | 78 | 0 |
| Malaysia | 3 Acts (live) | 21 | 17 | 4 |
| **Total** | **25 laws** | **121** | **117** | **4** |

---

## Quick Start (For Reviewers)

### Step 1: Install

```bash
git clone <repo>
cd repo
pip install -r requirements.txt
```

Requires **Python 3.11+**. No Docker, no GPU, no external services needed.

### Step 2: Run

```bash
python run.py --country MY --pillar 6,7 --demo-auto-signoff --out-dir output
```

This single command will:
- Download Malaysia's data protection laws from live government portals
- Analyze 900+ legal clauses against 10 RDTII indicators (Pillar 6 + 7)
- Export findings to `output/output.csv` and `output/output.json`
- Complete in approximately **15-20 seconds**

### Step 3: Review the Output

Open `output/output.csv` in Excel. Each row contains:

| Column | What it shows |
|--------|--------------|
| Economy | Country analyzed |
| Law Name | Full official name of the law |
| Indicator ID | RDTII code (e.g. P6-I1) |
| Article / Section | Exact section of the law |
| Discovery Tag | NEW = found by our tool beyond the sample kit |
| Verbatim Snippet | Exact quoted text from the law (never paraphrased) |
| Mapping Rationale | Why this provision maps to this indicator |
| Source URL | Direct link to verify the quote |
| Confidence | How certain the system is (0.00–1.00) |

### Step 4: Audit UI (Optional — Human Review Interface)

To visually review and approve/reject findings:

```bash
# Terminal 1 — start the API server:
python serve_audit.py --load output/output.json

# Terminal 2 — start the web interface:
cd frontend && npm install && npm run dev
```

Then open **http://localhost:3000** in your browser. You will see:
- A dashboard showing all findings with their status
- Click any finding to see the full verbatim text and source evidence
- Click **Approve** or **Reject** to record your decision
- Click **Sign off** to mark a finding as verified (required before export)

---

## Command Reference

### The Main Command

```bash
python run.py --country <COUNTRY> --pillar <PILLARS> [options]
```

| Option | What it does | Example |
|--------|-------------|---------|
| `--country` | Which country to analyze (required) | `MY`, `SG`, `AU`, `Malaysia` |
| `--pillar` | Which RDTII pillars to check (required) | `6,7` or `1,2,3,4,5,6,7,8,9,10,11,12` |
| `--out-dir` | Where to save results | `--out-dir output` |
| `--demo-auto-signoff` | Auto-approve findings for CSV export (demo mode) | Include for quick testing |
| `--classifier` | How to classify provisions (see below) | `stub`, `llm`, or `auto` |
| `--ocr` | Handle scanned/image PDFs | `on`, `off`, or `auto` |
| `--sample-dir` | Use local PDFs instead of live crawling | `--sample-dir "Sample Kit"` |

### Classification Modes

| Mode | Speed | Quality | Requirements |
|------|-------|---------|-------------|
| `stub` (default) | 15 seconds | Good — keyword matching with legal signal detection | Nothing extra |
| `llm` | 14 minutes | Excellent — AI reads and reasons about each provision | Ollama + models installed |
| `auto` | Depends | Uses LLM if available, otherwise falls back to stub | Optional |

### Countries Supported

Round 1 (mandatory): **Singapore (SG)**, **Australia (AU)**, **Malaysia (MY)**

Final round (architecture ready): Thailand, China, India, Indonesia, Russia, Lao PDR, Mongolia, Timor-Leste — country codes, OCR language support, and multilingual translation scaffolding in place. Portal crawling URLs to be configured upon advancement.

### Pillars Supported

All 12 RDTII 2.1 pillars are defined (44 indicators total). The mandatory pillars for Round 1 are:
- **Pillar 6** — Cross-Border Data Flows (P6-I1 to P6-I5)
- **Pillar 7** — Domestic Data Protection (P7-I1 to P7-I5)

---

## How It Works (Architecture)

```
┌──────────────────────────────────────────────────────────────┐
│                         RDTII-AEGIS                            │
├──────────────────────────────────────────────────────────────┤
│                                                                │
│  1. DISCOVERY — Crawl live government law portals              │
│     └── Playwright (handles JavaScript-rendered sites)         │
│                                                                │
│  2. EXTRACTION — Read PDFs and HTML into structured clauses    │
│     └── pypdf (native PDF) + Surya/EasyOCR (scanned PDF)      │
│                                                                │
│  3. CLASSIFICATION — Match clauses to RDTII indicators         │
│     └── Keyword baseline (fast) OR LLM reasoning (precise)    │
│                                                                │
│  4. ANTI-HALLUCINATION — 5-layer verification framework        │
│     └── Verbatim locking, dual-path check, authority gate      │
│                                                                │
│  5. EXPORT — CSV + JSON with exact citations                   │
│     └── Matches ESCAP OUTPUT_TEMPLATE exactly                  │
│                                                                │
│  6. AUDIT UI — Human-in-the-loop review interface              │
│     └── Approve/Reject/Flag each finding before final export   │
│                                                                │
└──────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

- **No hallucination by design**: Every quote in the output is an exact slice of the source document text, verified by Levenshtein similarity. The system never paraphrases.
- **Modular and swappable**: Change the LLM model by setting an environment variable — no code changes needed.
- **Framework-agnostic**: Add new RDTII pillars or entirely new frameworks by writing a YAML file. Zero code changes.
- **Graceful degradation**: If the internet is down, the tool still works on local PDFs. If Ollama isn't running, it uses the keyword classifier. Nothing crashes.

---

## LLM Setup (Optional — For Higher Quality)

The tool works without any LLM. But for the best quality reasoning:

```bash
# Install Ollama (https://ollama.com)
# Then pull the required models:
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull bge-m3

# Now run with LLM mode:
python run.py --country MY --pillar 6,7 --classifier llm --demo-auto-signoff --out-dir output_llm
```

The LLM produces findings with real legal reasoning like:
> "The passage explicitly states a ban on transferring personal data outside Malaysia without specific permission from the Minister. This aligns with the definition of a ban and local processing requirement."

vs the stub classifier which says:
> "Matched 2 indicator terms (shall not transfer, transfer any personal data) with binding signal shall not."

Both are correct — the LLM just explains *why* in plain English.

---

## OCR for Scanned PDFs

Some legal documents are scanned images with no readable text. The tool handles these:

```bash
# Install OCR dependencies:
pip install easyocr pymupdf

# Run with OCR enabled:
python run.py --country MY --pillar 6,7 --ocr on --demo-auto-signoff --out-dir output_ocr
```

Supports Surya (highest accuracy) and EasyOCR (faster). Automatically detects which pages are scanned and only OCRs those.

---

## Anti-Hallucination Framework

Every finding passes through 5 verification layers before it appears in the output:

| Layer | What it checks | What happens if it fails |
|-------|---------------|------------------------|
| 1. Context Isolation | LLM only sees the clause text, nothing else | Prevents context leakage |
| 2. Verbatim Locking | Quote must match source document within 10% edit distance | Finding rejected |
| 3. Dual-Path Verification | LLM result cross-checked against keyword baseline | Flagged for human review |
| 4. Authority Gate | Source must be a primary statute (not a blog or news article) | Finding rejected |
| 5. Confidence Threshold | Model certainty must be ≥ 0.6 | Finding rejected |

After all 5 layers, the finding still requires **human sign-off** in the Audit UI before it can be exported. This is the mandatory gate — nothing leaves the system without a human saying "yes, this is correct."

---

## CSV Output Format

The 13 columns match the official `OUTPUT_TEMPLATE_31MAY.xlsx` exactly:

```
Economy, Law Name, Law Number / Ref, Last Amended, Indicator ID,
Article / Section, Discovery Tag, Location Reference, Verbatim Snippet,
Mapping Rationale, Source URL, Confidence, Notes
```

---

## Pre-Generated Outputs

The `submission_output/` folder contains pre-generated findings for all 3 mandatory economies:

```
submission_output/
  Singapore/        — 3 findings (P6-I1, P6-I4, P7-I4) from PDPA 2012
  Australia/        — 6 findings (P6-I1, P7-I4, P7-I5) from Privacy Act + SOCI Act
  Malaysia/         — 5 findings (P6-I1, P6-I4, P7-I5) from PDPA + CMA
  Malaysia_LLM/     — 4 findings with AI-generated legal reasoning
  Singapore_all/    — 22 findings across all 12 pillars
  Australia_all/    — 78 findings across all 12 pillars
  Malaysia_all/     — 21 findings across all 12 pillars
  Malaysia_LLM_all/ — 8 findings (LLM mode, all pillars)
```

---

## Docker Deployment (Full Stack)

For the complete system with all services:

```bash
cp .env.example .env
docker compose up
```

This starts: the API server, React Audit UI, Ollama (LLM), Neo4j (evidence graph), Qdrant (vector search), and PostgreSQL (audit trail). One command, everything runs.

---

## Testing

```bash
python -m pytest          # 730+ backend tests
ruff check .              # Code linting
cd frontend && npm test   # 31 frontend tests
```

---

## Open-Source Models Used

| Model | Role | License |
|-------|------|---------|
| Llama 3.1 8B | Classification | Meta License |
| Qwen 2.5 7B | Chain-of-thought reasoning | Apache 2.0 |
| BGE-M3 | Multilingual embeddings | MIT |
| Surya | OCR for scanned PDFs | GPL-3.0 |

No proprietary API is ever contacted. All inference runs locally via Ollama.

---

## License

Released under the [Apache License 2.0](LICENSE).
