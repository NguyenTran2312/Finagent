# Advanced RAG baseline

Advanced RAG is the non-agentic baseline for the Agentic RAG experiment on ViFinQA. Both systems run
the same `ReasoningAgent` pipeline (`src/agent/agent.py`) with the same models, indexes, prompts,
retrieval parameters, extraction, calculation sandbox, verification gates and answer formatting.
They differ only in three configuration fields that turn adaptation to intermediate results on or off.

## Pipeline (shared)

| Stage | Component |
|---|---|
| Query reformulation and decomposition | `QueryParaphraser` (`src/query_paraphrase/`) — one LLM call, deterministic validation |
| Financial metric mapping | `map_metrics` (`src/agent/metrics.py`) — catalog, alias, then at most one LLM call |
| Metadata filtering | `HybridTableRetriever` candidates filtered by ticker, scope, report year |
| Hybrid retrieval, RRF, cross-encoder rerank | `retriever_mode="hybrid_rerank"` (`src/retrieval/table_retriever.py`) |
| Financial data extraction | `Gatherer` → `LeafExtractor` (retrieved tables first, full report on miss) |
| LLM cell localization | `LlmCellLocator` (one call per leaf, verified, capped at 6 per question) |
| Numerical reasoning | solver LLM writes a `solution()` program (`src/agent/solver.py`) |
| Deterministic calculation | AST-whitelisted sandbox (`src/calculation/sandbox.py`), exact units |
| Verification gates | `run_gates` (`src/calculation/gates.py`) |
| Answer and citations | `answer_text` (`src/agent/answer.py`), code-built Vietnamese text |

## The experimental variable

`src/agent/experiment.py` defines both configurations. Every `AgentConfig` field except these three
is identical (a test enforces it):

| Field | Advanced RAG | Agentic RAG | Mechanism |
|---|---|---|---|
| `max_plan_repairs` | 0 | 1 | re-plan with the validator's problems as feedback |
| `max_gather_rounds` | 0 | 2 | gather the data a solution draft declares |
| `max_repairs` | 0 | 3 | regenerate the solution with sandbox/gate problems as feedback |

Shared: `retriever_mode="hybrid_rerank"`, `locator_enabled=True`, `max_locator_calls=6`,
`default_scope="consolidated"`.

With all three at 0, Advanced RAG:

1. plans once; an invalid plan is refused (`plan_invalid`), a plan needing clarification returns
   `clarify`;
2. gathers data once, from the plan: for each subquery, every leaf of every formula alternative of
   its mapped metric, including prior-year balances (`owners_equity[t-1]` in ROE, ROA, asset
   turnover, inventory days) via `MetricTree.required_leaves`;
3. asks for one solution program and runs it once in the sandbox and through the gates. A failure
   is final: `gates_failed` (sandbox or gate problems kept in the refusal), `facts_missing` (a
   declared leaf was not found), or `data_not_gathered` (the program needs data outside the
   initial collection, such as a year or metric not in the plan).

Infrastructure retries stay the same for both systems: the OpenAI client is built with
`max_retries=1`, and the cell locator, mapping and paraphrase steps make no semantic retries.

## Running

The script needs `OPENAI_API_KEY`. Real LLM calls cost money.

```powershell
python -X utf8 scripts/run_experiment.py --system advanced_rag --questions data/questions/questions.jsonl --out outputs/advanced_rag.jsonl --db D:/finance_project/data/databases/corpus.sqlite3 --bm25-dir D:/finance_project/data/indexes/bm25 --chroma-dir D:/finance_project/data/chroma/<index-sha>
```

Use `--system agentic_rag` for the comparison run. Useful options:

- `--ids 1,2,3` runs only those questions; `--limit N` runs at most N.
- `--resume` continues an interrupted run (see below).
- `--model NAME` sets the model (default `gpt-6-luna`).
- `--temperature T` and `--seed N` are sent to the provider only when given. Use the same values
  for both systems.
- `--input-price-per-mtok USD --output-price-per-mtok USD` adds a cost estimate.

`--db`, `--bm25-dir` and `--chroma-dir` default to `FINAGENT_DB`, `FINAGENT_BM25_DIR` and
`FINAGENT_CHROMA_DIR`.

The script reads only `id`, `question` and optional `qa_history` from each input line. Other
fields, gold answers included, never reach the system.

### Manifest and resume

Each run writes `OUT.manifest.json` next to the output file. It records:

- the manifest version (`manifest_version`, currently 3);
- the system and its full config;
- the LLM provider, model, timeout, retries, temperature and seed, plus any prices;
- the planner settings (`paraphrase`): the effective `ParaphraseSettings`, i.e. the
  `FINAGENT_PARAPHRASE_*` values resolved once at start;
- the git commit and whether tracked files were modified;
- the SHA-256 of the question file;
- the corpus database's path, size and mtime;
- the SHA-256 of the BM25 index's JSON manifest, plus the BM25 pickle's size and mtime;
- the Chroma index directory;
- the retrieval parameters (`k`, `depth`, fp16, RRF constant);
- the embedding and reranker model ids.

The corpus and the BM25 pickle are identified by size and mtime rather than hashed, because
they are several GB. Every record carries `manifest_id`, the SHA-256 of that manifest.

A non-empty output file is refused unless `--resume` is given. `--resume` continues only when the
current manifest equals the saved one, so another system, model, sampling setting, planner setting,
commit or question file is refused. Every record must also carry the same `manifest_id`, and ids
must not repeat. A final line left incomplete by an interruption is removed and reported on stderr;
any other malformed line is an error. Records are flushed and fsynced one at a time.

### Planner provenance (manifest version 3)

- **What is recorded.** `run_experiment.py` resolves the planner settings once, before anything is
  written, records them as `paraphrase` in the manifest, and gives that same configuration to the
  agent's paraphraser. A later change of `FINAGENT_PARAPHRASE_*` cannot reach a running experiment,
  and a changed setting gives another `manifest_id`. An invalid value stops the run before any
  output is written.
- **Planner contract.** Recorded planner settings are read by one function,
  `config.settings.recorded_paraphrase_settings`, at both boundaries that read them: runtime binding
  and scoring. The `paraphrase` entry must be a mapping with exactly the `ParaphraseSettings` fields
  (none missing, none unknown), each of its exact type (`true` is not an integer, `8.0` is not 8,
  `1` is not `true`) and within its bounds. Nothing is filled from defaults or coerced.
- **Python API.** A runner is provenance-bound when it is opened with its manifest:
  `open_runner(system, ..., manifest=manifest)`. The paraphraser then gets the manifest's planner
  settings, and every record carries the manifest's id. Before the LLM client or the agent is
  built, `open_runner` refuses (ValueError):
  - a manifest that is not version 3, or whose `paraphrase` settings break the planner contract;
  - a manifest that does not describe this runner: its `system`, its `config` (the runner's
    `experiment_config(system)`), its `llm.model` and its `semantic.fingerprint` must equal the
    runner's, compared as canonical JSON (so `false` is not `0`, and a missing or extra config field
    differs). An Advanced RAG manifest cannot bind an Agentic RAG runner, or the reverse;
  - a manifest without `llm.temperature` or `llm.seed` (null is a recorded value), or an explicit
    `temperature` or `seed` argument, `None` included, that differs from it (canonical JSON, so `0`
    is not `0.0`). An omitted argument takes the manifest's value, so the LLM client always samples
    as the manifest records;
  - `paraphrase_settings` that are not `ParaphraseSettings` of canonical types, or that differ from
    the manifest's;
  - a `manifest_id` that is not the manifest's id;
  - a `manifest_id` without its `manifest`.

  Without `manifest` and `manifest_id`, the runner is standalone and exploratory: it uses the given
  `paraphrase_settings` or resolves them from the environment at that moment. `ExperimentRunner`
  constructed directly is not checked.
- **Legacy resume.** `--resume` refuses an output whose manifest has another version (for example a
  version-2 manifest, which has no planner settings) before comparing manifests. Continue such a run's
  questions in a new `--out`.
- **Scoring.** `score_experiment.py` accepts manifest versions 1–3 and refuses any other version, or
  a version-3 manifest whose planner settings break the planner contract. A version-3 manifest must
  record the run's `system`, `llm.model` and `config`; every record's `system`, `model` and `config`
  must equal them (canonical JSON). Version 1–2 manifests are checked the same way for the fields
  they record. A single historical run (version 1 or 2, or no manifest) is otherwise scored as
  before. The scorer imports `config.settings` for the planner contract. Two or more runs, a paired comparison or repeated runs, are a
  controlled comparison:
  - they must have one manifest version (a version-3 run is not compared with a version-2 run, or
    with a run without a manifest);
  - version-3 runs must have identical planner settings;
  - runs without planner provenance compare only as exploratory runs; official ones are refused,
    so they never form an official controlled comparison.

  The report and `summary.json` show each run's `manifest_version`; `summary.json` also shows its
  planner settings. Advanced RAG and Agentic RAG manifests still differ only in `system` and
  `config`.

### Semantic fingerprint, official runs and per-stage tokens

- **Fingerprint.** The manifest has `semantic: {fingerprint, version, vocabulary_chars}`, computed
  from the effective semantic definitions (metrics, scopes, fiscal year-ends, entities, templates;
  see `docs/semantic-layer.md`). Every record carries `semantic_fingerprint`. Because `manifest_id`
  hashes the manifest, `--resume` refuses a changed fingerprint. The scorer refuses to combine files
  with different fingerprints (no override); records that predate the field are scored only when
  none of the files used together has it, and the report then says "semantic identity not recorded".
- **`--official`.** `run_experiment.py --official` refuses to start unless git is available, `HEAD`
  resolves and `git status --porcelain --untracked-files=all` is empty. The manifest's `code` entry is
  `{commit, dirty, untracked, official}`. Runs without the flag are exploratory. The scorer labels a
  consistency or paired result "official" only when every run used is official, at one commit, with
  one fingerprint.
- **Per-stage tokens.** Each record's telemetry has `tokens_by_stage`: for each reply schema,
  `{calls, input_tokens, output_tokens, complete}`, summed over the question's calls. Missing usage
  stays missing. The scorer reports planner (`QueryPlan`) input tokens per question and per-schema
  aggregates. Prompt size is measured, not optimized.
- **Comparability.** The planner now sees the full metric vocabulary and the validator recognizes many
  more terms, so pilot results from before the semantic layer are not comparable with later results
  (spec section 9). Re-run the baseline for both systems; the first official run is the per-stage
  token baseline.

From Python:

```python
from src.agent.experiment import open_runner
runner = open_runner("advanced_rag", db=..., bm25_dir=..., chroma_dir=...)
record = runner.run(question_id=1, question="...")
```

## Evaluation against the gold set

The gold set (`official_gold.jsonl`: 100 questions, 57 single-document and 43 multi-document) is
not in the repository; pass its local path. The questions and ids match `questions.jsonl`.

1. Run both systems on the gold questions. `run_experiment.py` keeps only `id` and `question`
   from each gold line, so no gold field reaches either system.

   ```powershell
   python -X utf8 scripts/run_experiment.py --system advanced_rag --questions <gold.jsonl> --out outputs/advanced_rag.jsonl --temperature 0 --seed 1
   ```
   ```powershell
   python -X utf8 scripts/run_experiment.py --system agentic_rag --questions <gold.jsonl> --out outputs/agentic_rag.jsonl --temperature 0 --seed 1
   ```

   Both commands also need `--db`, `--bm25-dir` and `--chroma-dir`, or the matching environment
   variables. Give both systems the same sampling flags.

2. Score them. This reads files only: no model, index or network. `--db` opens the corpus
   read-only and enables the source and retrieval metrics.

   ```powershell
   python -X utf8 scripts/score_experiment.py --gold <gold.jsonl> --run outputs/advanced_rag.jsonl --run outputs/agentic_rag.jsonl --db D:/finance_project/data/databases/corpus.sqlite3 --out-dir outputs
   ```

   Pass several runs of the same system (`--run run1.jsonl --run run2.jsonl`) for the consistency
   metrics; they are labelled `advanced_rag`, `advanced_rag#2`, … At most two systems are accepted.
   A run that misses gold ids is refused unless `--allow-partial` is given (e.g. a pilot subset).

### Answer verdicts

The system's exact answer is converted to the gold `answer_unit` and compared with
`gold_answer_numeric` by that question's own `comparison` rule (`math_isclose`,
`absolute_tolerance` or `exact_decimal`), in exact decimal arithmetic. Each gold item's
`program_output` passes its own rule, which checks the comparison code. A semantically right
answer with a wrong number is wrong.

| Verdict | Meaning |
|---|---|
| `correct` | the number matches under the gold rule |
| `wrong_value` | the number does not match |
| `unit_mismatch` | the answer cannot be expressed in the gold unit, e.g. money against a gold % |
| `not_answered` | refused, clarify or error on an answerable question |
| `abstained` | not answered on an unanswerable question (`"answerable": false`): correct |
| `answered_unanswerable` | a number given for an unanswerable question |

### Quality metrics

| Metric | Definition |
|---|---|
| Answer accuracy | `correct` / answerable questions (strict gold rule) |
| Numerical accuracy | answerable questions whose answer is within 1% (and 0.1%) relative error; a relaxed view, not a substitute for accuracy. Median relative error over answered questions |
| Faithfulness | answered questions where every cited fact's `raw_text` occurs in the text of the chunk it cites (`--db`) |
| Citation accuracy | answered questions that are faithful and cite only gold documents (`--db`); also citation page precision (cited chunks on a gold evidence page), gold-document hit and recall |
| Recall@K (1, 3, 5, 10) | share of the gold `required_evidence_groups` with a page in the top K of some retrieval call of the question; 0 when no retrieval call was made (`--db`) |
| Precision@K | relevant chunks / all top-K chunks over the question's retrieval calls (`--db`) |
| Answer relevance | proxy: answered questions whose answer has the dimension of the gold unit |
| Hallucination rate | answered questions that are not faithful, or answer an unanswerable question / answered (`--db`) |
| Abstention accuracy | `abstained` / unanswerable questions; also the false-abstention rate on answerable ones |
| Selective accuracy, wrong-answer rate | `correct` / answered answerable; wrong or unit-mismatched / answerable |

Retrieval is scored at page level. Gold page ids `<doc>:extracted:<printed page>:<page index>`
map to corpus pages `<doc>:page:<page index>` (checked: the printed label equals `page_number`
for all 1158 gold pages). A retrieved chunk is relevant when its page is a gold evidence page.

### Engineering metrics

Latency P50/P95; tokens per query (mean, P50, P95, only from records with complete usage); cost
per query and total cost (only when prices were given to the runner); LLM calls and retrieval
calls (mean, P95); task completion rate (answered / all); refusal rate; execution failure rate
(status `error`); consistency across repeated runs of one system (same verdict and value, and
same correctness).

### Question types

Multi-label, derived from gold fields only:

| Type | Rule |
|---|---|
| `single_hop` | reasoning type is only `direct_extraction`, at most one evidence group |
| `multi_hop` | several evidence groups, or `multi_hop_conditional` |
| `numerical_reasoning` | `simple_calculation` or `aggregation` |
| `table_reasoning` | several operands or evidence groups, all table evidence, one document |
| `cross_document` | several gold documents or `retrieval_scope = multi_document` |
| `unanswerable` | `"answerable": false` |

Questions matching none of these are counted as `other`. On `official_gold.jsonl` (100):
single_hop 56, multi_hop 43, numerical_reasoning 43, cross_document 43, table_reasoning 1,
unanswerable 0. In this gold set multi_hop and cross_document are the same 43 questions, and the
table_reasoning and unanswerable rows are too small (or empty) to support conclusions.

### Outputs

The report (Markdown on stdout) has the quality and engineering tables per run, accuracy per
question type, and, with two systems, a paired 2×2 comparison with an exact McNemar p-value,
overall and per question type. `--out-dir` also writes `scores.jsonl` (one row per question and
run) and `summary.json` (all aggregates, including accuracy by gold review status).

Limits:

- Faithfulness checks that the cited value is in the cited chunk, not that the right row and
  column were read; the answer verdict covers that.
- Recall/Precision@K describe the per-leaf retrieval calls, not the full-report fallback of the
  extractor, so an answer can be correct with low Recall@K.
- 40 gold items are still marked as pending human review; read the review-status breakdown.
- With 100 questions, small accuracy differences will not be statistically significant.

## Output record (one JSON line per question)

| Field | Content |
|---|---|
| `status`, `reason` | `answered` / `refused` / `clarify` / `error`; reason code (`plan_invalid`, `metric_unmapped`, `facts_missing`, `gates_failed`, `data_not_gathered`, `clarify`, `llm_unavailable`, `exception:<Class>`) |
| `text` | final Vietnamese answer or refusal, with `Nguồn:` citations |
| `answer` | kind, exact value (string), unit, display string |
| `sources` | facts used by the accepted program: chunk id, doc id, page, row label, raw cell text, unit text |
| `retrieval` | each retriever `rank` call: ticker, scope, report year, leaf id, ranked chunk ids (or the error class) |
| `evidence` | every leaf outcome gathered (Found/NotFound/...), with value, chunk, page, tool |
| `calculation` | last solution program and the number of attempts |
| `verification` | `passed` and per-attempt outcome and problems |
| `telemetry` | `seconds`, `llm_calls`, `llm_calls_by_stage` (QueryPlan, MetricChoices, PointerAnswer, SolutionDraft), `retrieval_calls` (retriever `rank` calls), `solver_gather_rounds`, `tokens` |
| `manifest_id` | the run manifest this record belongs to |

When an exception escapes the agent, the record has status `error` and reason
`exception:<Class>`; the exception message is never stored. Its telemetry still keeps the LLM
calls by stage, the retrieval calls and the tokens spent before the failure. The traceback goes
to stderr.

`tokens` holds provider-reported usage, collected by a LangChain callback. It is `null` when no
response reported usage. `complete: false` means some responses lacked usage or a call raised;
the totals are then a lower bound and no cost is estimated. There is no built-in price list: a
cost appears only when you pass prices.

## Fairness assessment and known differences

Shared by both systems (by construction): the LLM client and model, embedding model, reranker,
corpus and indexes (one shared retriever instance), the retrieval parameters per call (`k`,
`depth`), metric tree, extraction, locator and its cap, sandbox, gates, prompts, answer templates
and refusal policy. Until the first intermediate result that Agentic RAG adapts to (an invalid
plan, a draft with new needs, a failed draft), both systems send byte-identical prompts. A test
checks this for a lookup question.

Known differences and limitations:

- The solver prompt says "Data not listed in needs is not fetched". In Advanced RAG, needs beyond
  the initial collection are never fetched. The prompt was left identical on purpose, so that
  first drafts are comparable. A draft that relies on fetching is refused as `data_not_gathered`.
- Questions whose operands the plan does not name are refused by Advanced RAG. An example is an
  average balance over a leaf metric through `avg_balance()` that no metric formula derives. This
  is the expected effect of removing dynamic gathering.
- The shared `gates_failed` refusal text no longer mentions several attempts ("Không tạo được
  phép tính vượt qua kiểm tra."), so it is accurate for both systems. The attempt count is in
  `verification.attempts`.
- `data_not_gathered` is a new reason code. It also applies to Agentic RAG when its gather rounds
  are exhausted, a case that was previously reported as `gates_failed`. The repair feedback the
  LLM sees is unchanged.
- By default no temperature or seed is sent, so the provider default applies (recorded as
  `null` in the manifest) and repeated runs may differ. Setting `--temperature 0 --seed N` reduces
  variation, but does not guarantee identical outputs: some models reject or ignore these
  parameters. This has not been checked against the live provider.
- Latency includes warm caches: the retriever's per-report candidate cache and the Chroma snapshot
  are shared within a process. Run each system in its own process, in the same order, for
  comparable timings.
- Branch base: `feat/reasoning-agent` does not contain commit `0463a84` from
  `feat/retrieval-extraction`, which always reads statement tables of the leaf's kind in step R.
  Both systems share this extraction behaviour, so the comparison is unaffected. Absolute scores
  may differ from a build that includes it.
