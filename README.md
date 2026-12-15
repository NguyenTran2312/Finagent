# Finagent — Agentic RAG for Vietnamese Financial Question Answering

Finagent is a personal AI engineering and research project that answers Vietnamese financial questions using the annual financial statements of listed companies. It combines hybrid retrieval, structured query planning, financial metric extraction, deterministic numerical reasoning and evidence-backed answers.

**Research question:** Can an LLM choose when to acquire additional evidence or revise a failed reasoning plan more effectively than fixed RAG and fixed adaptive RAG pipelines?

**Current status (15 December 2026):** The retrieval foundation is available on `main`. The latest research implementation, including the reasoning agent, semantic layer, three experimental RAG arms and evaluation framework, is on [`feat/dynamic-agentic-rag`](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag). Formal comparative evaluation is in progress; no held-out performance results are reported yet.

## Problem

Financial questions rarely reduce to retrieving one text passage. Reports contain OCR errors, dense tables, different units, annual periods and consolidated versus separate statements. Answering a comparison or financial ratio may require extracting several operands across reports and applying an exact formula. A fluent answer alone cannot establish numerical correctness.

Finagent separates **evidence retrieval**, **financial reasoning** and **verification**, allowing the system to refuse questions when required facts or validated calculations are unavailable.

### Example question

> So sánh doanh thu của VJC năm 2022 và 2023.  
> Compare Vietjet's revenue in 2022 and 2023.

The system should identify the ticker, metric and two years; retrieve the corresponding annual-report evidence; extract the required values; and return a verified comparison with source references. This is an illustrative workflow, not a recorded benchmark result.

## Dataset

The project uses [ViFinQA](https://huggingface.co/datasets/AIGuruTinix/ViFinQA), a Vietnamese financial QA corpus built from OCR-extracted annual financial reports.

| Property | Dataset coverage |
| --- | ---: |
| Vietnamese questions | 1,012 |
| Financial reports | 1,973 |
| Listed companies / tickers | 100 |
| Reporting years | 2015–2025 |
| Table chunks in the documented experimental index | 146,246 |

The first four figures describe the public dataset, not evaluated or successfully answered questions. The last describes the experiment artifact documented on the research branch. Sources contain page boundaries and embedded table markup; metadata includes ticker, year and report scope. See the [dataset card](data/README.md).

## Architecture

The following diagram describes the implementation on the research branch.

```mermaid
flowchart TD
    A["Vietnamese question + optional history"] --> B["Structured query planner and validator"]
    S["YAML semantic layer and metric tree"] --> B
    B --> C["Metric mapping and evidence requirements"]
    S --> C
    D["ViFinQA OCR reports"] --> E["Page and table preprocessing"]
    E --> F["Corpus and metadata"]
    F --> G["BM25 + BGE-M3 / Chroma"]
    C --> H["Metadata-filtered hybrid retrieval"]
    G --> H
    H --> I["RRF and BGE cross-encoder reranking"]
    I --> J["Financial fact extraction / bounded cell locator"]
    J --> K["LLM solution program"]
    K --> L["Deterministic sandbox and verification gates"]
    L --> M["Answer with citations or explicit refusal"]
    O["Adaptive policy: fixed or dynamic"] -.-> B
    O -.-> J
    O -.-> K
    L -. "Failure state" .-> O
```

- **Corpus and retrieval:** parse OCR pages and tables, preserve document/page provenance, filter by ticker/year/scope, combine lexical and dense rankings using reciprocal rank fusion (RRF), then rerank candidates with a cross-encoder.
- **Semantic layer:** define financial metrics, aliases, report scopes, fiscal year-ends and corporate/bank templates in YAML rather than duplicating definitions in prompts.
- **Extraction and calculation:** resolve statement line items using deterministic extraction and a capped LLM cell locator. Compute derived metrics using an AST-whitelisted sandbox, unit-aware quantities and verification gates.
- **Bounded adaptation:** Python controls legal actions, evidence authorization, quotas, termination and refusal. The dynamic orchestrator receives structured state and chooses legal stage-level actions; it does not invent financial values or redefine formulas.

## Experimental design

All three arms use the same underlying financial QA components, dataset, retrieval configuration and verification rules.

| System | Policy | Purpose |
| --- | --- | --- |
| Advanced RAG | Single-pass, non-adaptive pipeline | Primary baseline |
| Fixed Adaptive RAG | Deterministic recovery policy with bounded actions | Control for adaptive opportunities |
| Dynamic Agentic RAG | LLM selects legal actions from structured intermediate state | Proposed method |

Fixed Adaptive and Dynamic Agentic share action quotas and legality constraints. They are **opportunity-matched, not compute-matched**: the dynamic arm additionally spends orchestrator calls. The comparison records those costs rather than treating equal quotas as equal computation.

See the [dynamic architecture and experimental protocol](https://github.com/NguyenTran2312/Finagent/blob/feat/dynamic-agentic-rag/docs/superpowers/specs/2026-11-29-dynamic-agentic-rag-design.md) for the action contracts, authorization rules and research limitations.

## Evaluation and current progress

| Component | Status |
| --- | --- |
| OCR preprocessing, PostgreSQL corpus ingestion, index builders and hybrid retrieval | Implemented on `main` |
| Structured Vietnamese query paraphrasing and grouped evidence retrieval | Implemented on `main` |
| Financial metric tree, extraction, calculation and reasoning-agent demo | Implemented on research branch |
| Semantic layer and bounded adaptive orchestration | Implemented on research branch |
| Experiment runner, strict manifests/resume, per-call usage logging and gold-v2 scorer | Implemented on research branch |
| Held-out benchmark | Annotation prepared separately; official experiment execution and results pending |

The evaluation framework measures answer accuracy and wrong-answer rate, retrieval precision/recall, evidence and citation quality, LLM calls, token usage and latency. It includes paired comparisons and confidence intervals, with answerability/evaluability handled separately under gold schema v2. Gold answers are not provided to the system during inference.

The original development-exposed Gold100 is not an independent held-out benchmark. A separate 100-question gold set has been prepared outside the repository for the formal evaluation. No numerical accuracy, latency improvement or statistical significance is claimed before the corresponding runs and scoring are completed.

The [test suite](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag/tests) covers query contracts, metadata filtering, index compatibility, extraction, calculations, agent policies, provenance and scorer semantics. Development tests and diagnostic runs are not substitutes for a held-out evaluation.

## Run locally

The default branch supplies the retrieval foundation. Use the research branch for the reasoning agent, demo and experiment CLI.

```bash
git clone -b feat/dynamic-agentic-rag https://github.com/NguyenTran2312/Finagent.git
cd Finagent
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -X utf8 -m unittest discover -s tests
python -X utf8 -m src.semantic.check
```

Use a Python environment compatible with the pinned dependencies; the experiment Dockerfile pins Python 3.14.10. The repository includes a hash-locked environment for controlled experiments.

### Corpus and index prerequisites

```bash
python download_data.py
```

This downloads the OCR source dataset. For experiments and the demo, a separate compatible SQLite corpus, BM25 index and (for hybrid retrieval) Chroma snapshot are required. These large artifacts are **not included in the public repository**. The original SQLite source-to-corpus exporter is not available; downloading the raw OCR files or running the PostgreSQL ingestion job does not recreate the exact experimental SQLite snapshot.

For authorized artifact access, see [Docker reproducibility](https://github.com/NguyenTran2312/Finagent/blob/feat/dynamic-agentic-rag/docs/reproducibility.md): checksummed corpus and Chroma artifacts, pinned model revisions, BM25 rebuild and equivalence checks, GPU requirements and experiment initialization.

### Interactive demo

With the compatible artifacts available, set the following environment variables to their local paths and configure an OpenAI API key securely:

- `FINAGENT_DB` — SQLite corpus
- `FINAGENT_BM25_DIR` — BM25 index directory
- `FINAGENT_CHROMA_DIR` — Chroma fingerprint directory (required for hybrid modes)
- `OPENAI_API_KEY` — provider credential; never commit it

```bash
streamlit run app/demo.py
```

The demo exposes reasoning stages and source references. For controlled comparisons, use the experiment runner rather than the interactive UI.

### Experiments

With the same environment and prepared artifacts:

```bash
# Exploratory one-question run; real LLM calls may incur charges.
python -X utf8 scripts/run_experiment.py \
  --system advanced_rag \
  --questions data/questions/questions.jsonl \
  --out outputs/advanced_smoke.jsonl --limit 1
```

The other experiment presets are `fixed_adaptive_rag` and `dynamic_agentic_rag`. Run each in a separate process using the same artifact bundle and model settings. Official runs require clean-tree provenance and the frozen evaluation protocol; see the reproducibility guide before executing them.

## Repository guide

| Module | Responsibility |
| --- | --- |
| [`src/preprocess/`](src/preprocess/) | OCR cleanup, document metadata, page and table chunking |
| [`src/indexing/`](src/indexing/), [`src/retrieval/`](src/retrieval/) | Index persistence, hybrid search and reranking |
| [`src/query_paraphrase/`](src/query_paraphrase/) | Structured query plan and deterministic validation |
| [`src/calculation/`](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag/src/calculation) | Metric tree, sandbox, units and verification gates |
| [`src/extraction/`](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag/src/extraction) | Financial line-item extraction and cell localization |
| [`src/semantic/`](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag/src/semantic) | Shared business definitions and semantic fingerprint |
| [`src/agent/`](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag/src/agent) | Reasoning, adaptation, evidence controls and answer generation |
| [`scripts/`](https://github.com/NguyenTran2312/Finagent/tree/feat/dynamic-agentic-rag/scripts) | Experiment execution, scoring and diagnostics |

**Technology:** Python, PyTorch, Hugging Face, LangChain, Pydantic, BM25, BGE-M3, BGE reranker, ChromaDB, PostgreSQL, SQLite, Streamlit and Docker.

## Limitations and next steps

- OCR errors and incorrect cell selection remain possible; verification gates cannot guarantee the interpretation of every financial question.
- Annual consolidated/separate reports are the intended scope. Quarterly or half-year reports and unsupported answer types are outside the current evaluation scope.
- Relative-period expansion (S5) remains deferred in the published research code.
- Complete the frozen held-out experiments, report uncertainty and accuracy/cost trade-offs, and publish reproducible aggregate results.
- Resolve corpus reconstruction and artifact distribution constraints before claiming public end-to-end reproducibility.

## Data attribution and responsible use

ViFinQA: [dataset](https://huggingface.co/datasets/AIGuruTinix/ViFinQA) and [companion repository](https://github.com/DSKT-NOWJ/ViFinQA). Source OCR corpus: [TiniX Vietnam Annual Financial Statements](https://huggingface.co/datasets/tinixai/ocr_annual_financials). Review their respective licences and permissions before redistributing data or derived indexes. Finagent is a research prototype, not a source of investment advice.

**Author:** [Trần Khôi Nguyên](https://github.com/NguyenTran2312) · Data Science, HCMUS
