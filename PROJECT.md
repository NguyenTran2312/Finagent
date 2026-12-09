# Finagent — Project Context

This file states what Finagent is for and where each kind of decision is recorded. It does not
restate specs or plans: when a detail is in a linked document, that document is authoritative.
Rules for AI coding agents are in `AGENTS.md`.

## Research objective

Measure whether agentic adaptation improves question answering over Vietnamese annual financial
reports. Agentic RAG is compared with a non-agentic Advanced RAG baseline on ViFinQA
(`data/README.md`: 1,012 Vietnamese questions, 1,973 OCR-extracted reports, 100 listed companies,
2015–2025). Both systems run one `ReasoningAgent` pipeline and differ only in the experimental
variable defined in `docs/advanced-rag.md` ("The experimental variable").

## Scope

- Annual reports, consolidated or separate scope, for the tickers in the corpus.
- Lookup and calculated answers built from statement line items and the metric tree
  (`config/metrics/*.yaml`).
- Evaluation against an external gold set, which stays outside the repository.

## Non-goals

Each non-goal is owned by the document cited. Do not implement any of these without a new approved
spec.

- Quarterly or half-year data, and industries or sectors (semantic-layer spec §2).
- A public API, query language, dashboard or admin UI (semantic-layer spec §2).
- Ownership ratios in subsidiaries (multi-hop question frame spec, D3).
- The other non-goals and anti-goals in the semantic-layer spec §2. They include: no second metric
  engine, no change to an existing financial formula, no guessed data, and no fallback to a broader
  metric or scope.

## Architecture

The pipeline stages and their components are tabled in `docs/advanced-rag.md` ("Pipeline").
Package map:

| Path | Responsibility |
|---|---|
| `src/preprocess/` | OCR text cleaning, document metadata, pages, tables, chunking |
| `src/main/build_corpus.py`, `build_indexes.py` | corpus ingestion; BM25 and Chroma index builds |
| `src/indexing/` | embedding, Chroma, BM25 store, SQL and metadata schemas |
| `src/retrieval/` | BM25, dense, hybrid RRF, cross-encoder rerank, table retriever, filters |
| `src/query_paraphrase/` | planner (`QueryParaphraser`), plan schema, deterministic validator |
| `src/calculation/` | metric tree, expressions, units, sandbox, verification gates |
| `src/extraction/` | leaf extraction, retrieval-guided extraction, LLM cell locator |
| `src/agent/` | `ReasoningAgent`, metric mapping, solver, answers, experiment configs |
| `scripts/` | experiment runner, scorer, diagnostics |
| `app/demo.py` | Streamlit demo |

## Capability status (branch `feat/advanced-rag`, 2026-11-27)

| Status | Capability | Record |
|---|---|---|
| Implemented | Preprocessing, corpus, BM25 and Chroma indexes, hybrid and rerank retrieval | code; `src/*/` |
| Implemented | Query paraphrasing and validation | spec and plan 2026-11-09; `docs/query-paraphrasing.md` |
| Implemented | Calculation core | spec and plan 2026-11-10 |
| Implemented | Leaf extraction; retrieval-guided extraction | specs and plans 2026-11-11, 2026-11-12 |
| Implemented | Reasoning agent and demo | spec and plan 2026-11-13 (reasoning-agent-demo) |
| Implemented | Advanced RAG baseline, experiment runner, manifest and resume | `docs/advanced-rag.md` |
| Uncommitted | Scorer `scripts/score_experiment.py`; edits to `src/agent/experiment.py` | working tree |
| Approved, not implemented | Semantic layer | spec 2026-11-27 (R3 and P7, approved by the user); plan 2026-11-27 (R4, awaiting re-review) |
| Approved, not implemented | Multi-hop question frame | spec 2026-11-13; no plan yet |

Spec and plan files are under `docs/superpowers/specs/` and `docs/superpowers/plans/`.

Metric mapping today (`src/agent/metrics.py`): catalog, then alias, then one LLM call. The LLM
either picks an existing tree node, or proposes a derived metric that `validate_proposal` checks
and registers at runtime. Otherwise the result is `metric_unmapped`. The semantic-layer plan
removes the proposal path (spec §5.6). Until that lands, the proposal path is current behaviour.

Known discrepancies between file headers and the actual state. They are recorded here, not
resolved:
- The specs 2026-11-10, 2026-11-12 and 2026-11-13 (reasoning-agent-demo) say "draft for review",
  but their code exists.
- The semantic-layer spec says "draft for approval", but the user approved it in conversation.

## Approved technical decisions

Only decisions that are recorded in code or in an approved document are listed. Each has one owner:

| Decision | Owner |
|---|---|
| Corpus source is the local SQLite corpus (`--db .../corpus.sqlite3`) | `docs/advanced-rag.md`, commit 6cd4e61 |
| Embedding `BAAI/bge-m3`; reranker `BAAI/bge-reranker-base` | `config/config.yml`, `config/settings.py` |
| Default LLM `gpt-6-luna`; client `max_retries=1` | `src/agent/llm.py`; `docs/advanced-rag.md` |
| Shared agent settings: `retriever_mode="hybrid_rerank"`, locator on with a cap of 6, default scope consolidated | `src/agent/experiment.py`; `docs/advanced-rag.md` |
| Runtime metrics policy (approved, not implemented): the LLM can neither redefine nor register a metric at runtime; the solver keeps ad hoc arithmetic in its sandboxed `solution()` program, checked by the sandbox and gates. Supersedes multi-hop spec D4 | semantic-layer spec §5.6 |
| `MetricTree` and its YAML stay the only metric engine and metric source | semantic-layer spec §2 |
| Semantic layer approach A: a thin `src/semantic/` facade over `MetricTree` | semantic-layer spec §4–5 |
| Multi-hop approach A: an optional `frame` on `QueryPlan`, expanded by the validator | multi-hop spec D2 |

## Shared components

The list of what both systems share by construction is owned by `docs/advanced-rag.md`
("Fairness assessment and known differences"). A change to any shared component changes both
systems. Such a change must keep them identical, and it is reported as a change to the experiment.

## Experimental fairness requirements

Implemented and enforced by tests (owner: `docs/advanced-rag.md`):
- Every `AgentConfig` field is identical across the two systems, except the three
  experimental-variable fields.
- One shared retriever instance. Both systems send byte-identical prompts until the first
  intermediate result that Agentic RAG adapts to.
- Runs record a manifest. Resume is strict.

Operating requirements (owner: `docs/advanced-rag.md`):
- Run each system in its own process, in the same order, for comparable timings.
- Record temperature and seed. `null` means the provider default.

Planned, not yet in force (owner: semantic-layer spec §5.8–5.9):
- The semantic fingerprint.
- Clean-tree official runs.
- Token use per stage.
- Never mixing fingerprints in a resume or a paired comparison.
