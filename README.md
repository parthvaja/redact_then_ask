# Redact, Then Ask

**A privacy-first pipeline for chatting with sensitive documents.**
DATA 622 (Natural Language Processing) · UMBC · Fall 2026

People want to ask an LLM questions about contracts, patient notes and resumes, but those documents are full of names, ID numbers and contact details. Redact, Then Ask finds that personal information, replaces it with consistent placeholders, and only then lets you chat with the document, using a model that runs entirely on your own machine. We also measure what that privacy costs: how much answer quality you lose as redaction gets more aggressive.

```
Before:  John Smith (MRN 448812) was admitted on 03/14/2026. Mr. Smith reported chest pain.
After:   [PERSON_1] (MRN [MRN_1]) was admitted on [DATE_1]. [PERSON_1] reported chest pain.
Ask:     "When was the patient admitted, and what did they report?"
Answer:  "[PERSON_1] was admitted on [DATE_1] and reported chest pain."
```

## How it works

```
 PDF / DOCX / TXT
        │
   1. Ingest ─────────── clean text + character offsets
        │
   2. Language ID ────── lingua (offline)
        │
   3. Classify ───────── resume · contract · medical · email · court case
        │                         │ selects rule pack
   4. Detect PII ─┬─ regex + validators (SSN, card via Luhn, phone, email, IP, IDs)
                  └─ transformer NER (names, orgs, locations, addresses)
        │
   5. Resolve ────────── merge overlapping spans, settle conflicts
        │
   6. Redact ─────────── consistent pseudonyms across mentions
        │
   7. Evaluate ───────── P / R / F1 per PII type vs. gold, vs. Presidio
        │
   8. Chat (RAG) ─────── retrieval over the REDACTED text, local LLM via Ollama
```

Full design: [`docs/PROJECT_DOC.md`](docs/PROJECT_DOC.md). Build status: [`docs/PROGRESS.md`](docs/PROGRESS.md).

---

## Setup (Windows / PowerShell)

**Requirements:** Python 3.11+, pip, ~6 GB disk. A GPU is optional (only for NER fine-tuning).

### Step 1 — Install the project

```powershell
# Clone the repo
git clone <repo-url> redact-then-ask
cd redact-then-ask

# Install the package with all extras (app, dev tools, baseline)
pip install -e ".[app,dev,baseline]"

# Download the spaCy NER model (~500 MB, one time)
python -m spacy download en_core_web_lg
```

### Step 2 — Generate gold data and verify

```powershell
# Generate 30 gold documents and 300 QA pairs
python scripts/create_gold_data.py

# Run all tests
python -m pytest tests/ -q

# Lint check
python -m ruff check src/ experiments/ app/
```

### Step 3 — Launch the demo

```powershell
streamlit run app/Home.py
```

Opens at `http://localhost:8501` with four pages:

| Page | What it does |
|---|---|
| **Redact** | Upload a PDF/DOCX/TXT or pick a sample, see PII detection + side-by-side redaction, switch modes (mask/placeholder/fake), download redacted text |
| **Ask** | Chat with the redacted document via a local LLM (requires Ollama — see below) |
| **Results** | View experiment tables and figures from `reports/` |
| **About** | Project overview, pipeline diagram, research questions, privacy note |

---

## Setup (macOS / Linux)

```bash
git clone <repo-url> redact-then-ask && cd redact-then-ask
make setup          # creates venv, installs deps, downloads spaCy model
python scripts/create_gold_data.py  # generate 30 gold documents
make test           # run all tests
make demo           # opens Streamlit at localhost:8501
```

---

## Adding Ollama (optional — for RAG chat)

The **Ask** page lets you chat with the redacted document. It needs a local LLM running via [Ollama](https://ollama.com). Without Ollama, everything else works — Redact, Results, and About pages are fully functional.

### Install Ollama

1. Download from [https://ollama.com](https://ollama.com) (Windows, macOS, or Linux)
2. Run the installer
3. Open a **new** terminal and verify: `ollama --version`

### Pull the model

```powershell
ollama pull qwen2.5:7b-instruct
```

This downloads ~4.5 GB (one time). Alternative lighter model: `ollama pull llama3.2:3b-instruct` (then update `configs/default.yaml` → `rag.llm.model`).

### Run it

Ollama runs as a background service automatically after install. If it isn't running:

```powershell
ollama serve
```

Then launch the app (`streamlit run app/Home.py`) and go to the **Ask** page.

### Troubleshooting

| Problem | Fix |
|---|---|
| `ollama` not recognized | Restart your terminal after installing, or add Ollama to your PATH |
| "Could not reach local LLM" in the app | Run `ollama serve` in a separate terminal |
| Out of memory | Use a smaller model: `ollama pull llama3.2:3b-instruct` and update `configs/default.yaml` |
| Slow responses | Expected on CPU-only machines. GPU with 8+ GB VRAM recommended for 7B models |

---

## Command-line interface

```powershell
# Detect PII spans in a document
python -m rta detect data/samples/medical_01.txt --format table

# Redact and save
python -m rta redact data/samples/medical_01.txt --mode placeholder --out redacted.txt

# Interactive chat (needs Ollama)
python -m rta chat data/samples/medical_01.txt

# Run evaluation against gold annotations
python -m rta eval --dataset handlabel --split test --compare presidio

# Train / evaluate the document classifier
python -m rta classify train
python -m rta classify eval

# Download and convert public datasets
python -m rta data fetch
python -m rta data convert
```

---

## Running experiments

```powershell
# First: generate gold data (if not done yet)
python scripts/create_gold_data.py

# Run detection evaluation (fills the comparison table)
python scripts/run_detection_eval.py

# Run all four experiments
python experiments/e1_privacy_utility.py       # E1: privacy vs. utility tradeoff
python experiments/e2_leak.py                  # E2: PII leak test
python experiments/e3_error_propagation.py     # E3: oracle ablation (error propagation)
python experiments/e4_consistency.py           # E4: pseudonym consistency
```

Or on macOS/Linux: `make experiments`

**Output** goes to:
- `reports/tables/` — CSV and Markdown tables
- `reports/figures/` — PNG (200 dpi) and SVG plots
- `reports/RESULTS.md` — summary with all numbers and key findings

**LLM evaluation** (E1, E2): When Ollama is running, experiments will also run LLM-graded QA evaluation and live adversarial prompt testing. Without Ollama, they fall back to token-level metrics.

---

## Results summary

Run all experiments to populate the full results:

```powershell
python scripts/create_gold_data.py          # Generate 30 gold documents
python scripts/run_detection_eval.py        # Detection comparison table
python experiments/e1_privacy_utility.py    # Privacy vs. utility
python experiments/e2_leak.py               # Leak test
python experiments/e3_error_propagation.py  # Error propagation
python experiments/e4_consistency.py        # Pseudonym consistency
```

| Experiment | What it measures |
|---|---|
| **Detection eval** | Per-label P/R/F1 for regex-only, NER-only, full pipeline, and Presidio baseline |
| **E1: Privacy vs. utility** | QA accuracy at 5 redaction levels (token F1 + LLM-as-judge when Ollama available) |
| **E2: Leak test** | PII leak detection + adversarial prompt resistance (live LLM test when Ollama available) |
| **E3: Error propagation** | Oracle ablation showing which stage contributes most to recall |
| **E4: Consistency** | Cluster purity and placeholder purity with/without fuzzy matching |

Full tables: [`reports/RESULTS.md`](reports/RESULTS.md)

---

## Repository layout

| Path | Contents |
|---|---|
| `src/rta/` | The Python package — one subpackage per pipeline stage |
| `configs/` | `default.yaml` + per-document-type rule packs in `configs/rules/` |
| `app/` | Streamlit demo (4 pages) |
| `experiments/` | One script per experiment (E1–E4); outputs go to `reports/` |
| `data/samples/` | 10 synthetic sample documents (2 per type, committed) |
| `data/gold/` | Gold annotations (`handlabel.jsonl`) and QA pairs (`qa_template.jsonl`) |
| `tests/` | 294 unit and integration tests |
| `docs/` | Technical spec (`PROJECT_DOC.md`) and progress log (`PROGRESS.md`) |
| `reports/` | Generated figures, tables, and `RESULTS.md` |

## Datasets

[ai4privacy/pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k) · [Text Anonymization Benchmark (TAB)](https://github.com/NorskRegnesentral/text-anonymization-benchmark) · CoNLL-2003 · plus 10 synthetic documents with gold annotations hand-labeled by the team. Licenses and download steps are in `data/SOURCES.md`.

## Privacy note

No document text is sent to any external service. The language model runs locally through Ollama. The PII-to-placeholder mapping stays in process memory and is never placed in any LLM prompt. Sample documents in this repo are synthetic; all names, numbers and records are fictional.

## Team

<!-- TODO: Replace placeholder names with actual team member names -->

| Name | Focus |
|---|---|
| _Member 1_ | Ingestion, language ID, classification |
| _Member 2_ | Rule-based detectors and validators |
| _Member 3_ | NER, span resolution, redaction |
| _Member 4_ | Evaluation, RAG chat, experiments |

Course: DATA 622 (Natural Language Processing), Dr. Tony Diana, UMBC, Fall 2026.
