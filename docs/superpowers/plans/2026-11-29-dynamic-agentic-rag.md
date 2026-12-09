# Dynamic Agentic RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** DRAFT, 2026-11-29. Not approved. Only the human owner marks it approved
(`AGENTS.md` §5–§6). Implementation starts only after that approval and the Task 0 gate.

**Revision 2 (same day).** Addresses the independent plan review (F1–F5). The reviewed revision 1
has SHA-256 `0598554185964173b19f6655b0aad648a94402e7584c4718805ebeb4b68199d0`. Each finding was
checked against d735b2c and the frozen spec before it was applied.

| Finding | Verified against | Change | Tasks |
|---|---|---|---|
| F1 | revision 1 bound runners to the preset (`orchestrator_record(system)`), so a recorded `max_replans` other than 1 could never bind; the planner pattern resolves once and propagates (`run_experiment.py:205-212, 248-251`; `experiment.py:263-269, 342, 532-537`) | one resolved `OrchestratorConfig` flows `load_orchestrator_config` → `run_manifest` → `open_runner` / `_bind_to_manifest` → `build_agent` and `ExperimentRunner`; tests for `max_replans` 0 and 2 and for real mismatches | 9, 13, 14 |
| F2 | `run_record` counts `solver_gather_rounds = len(gather events) − 1` and `calculation.attempts = len(solve events)` (`experiment.py:223-224, 248-252`); adaptive runs emit a gather event per accepted plan and a solve event per same-draft re-run (P8) | adaptive records count gather rounds from the `gather` action counter and attempts from distinct SolutionDraft numbers; Advanced and legacy serialization unchanged | 11, 13 |
| F3 | `openai_llm` parses through LangChain function calling into the pydantic schema (`llm.py:64-75`); in lax mode `list[int]` accepted `[True]`, `[1.0]` and `["1"]` as `[1]` through `PydanticToolsParser` (checked locally, no network) | `OrchestratorDecision` uses `StrictStr` and `list[StrictInt]`; tests go through the real parser | 12 |
| F4 | `FakeRunner` (`tests/test_agent_experiment.py:1032-1048`) has no `last_calls` | its extension is allowlisted; production keeps `last_calls` required | 13 |
| F5 | revision 1 checked goldens with `git diff 13c5ffd`, a commit that has no goldens | integrity check G against the Task 1 recording commit, or a hash list taken right after recording | Global Constraints, 1, 16 |

**Revision 3 (same day).** Addresses the second independent plan review (MINOR M1, M2 only). The
reviewed revision 2 has SHA-256 `14b996aada71f28c1c12263da4a9958170798ffc00e51c0ce5308ef76289dee5`.

| Finding | Verified against | Change | Tasks |
|---|---|---|---|
| M1 | revision 2 Task 1 Step 5 ran check G before the Step 6 commit existed when commits were authorized | the hash list is captured in both paths and verifies Task 1 (G-hash); the T1 commit becomes the G-commit baseline only after Step 7 re-verifies the committed goldens | Global Constraints, 0, 1, 16, A3 |
| M2 | Task 13 adds the `orchestrator` block to adaptive records, but `tests/golden_harness.py`, which builds the adaptive `ExperimentRunner`, was not in its allowlist | Task 11 defines `FIXTURE_ORCHESTRATOR`; Task 13 allowlists the harness and passes the same object to `AdaptiveAgent` and `ExperimentRunner`; historical runner construction, stored goldens and assertions unchanged | 11, 13 |

**Revision 4 (2026-12-02, Task 13 amendment).** The human owner authorized this narrow amendment in
chat on 2026-12-02, together with spec amendment R8-A1. Revision 3 (commit `aebb1f7`, SHA-256
`ed1fc0845e1da1b1ba3837666d03a107ce21954b9c63542677a92790aaa005ad`) stays the historical baseline.
Only P7, P14, the Task 13 Interfaces and the Task 13 test list change. The same authorization
extends the Task 13 allowlist to `tests/test_agent_isolation.py`, only so that its `Kept` wrapper
delegates `locator_calls` to the wrapped agent. The extension is recorded in the progress ledger.

| Item | Verified against | Change | Tasks |
|---|---|---|---|
| A1 | no approved channel recorded `CappedLocator.calls`: `PointerAnswer` stage counts and P14 rows count provider calls, and an invocation can make none (`llm_fallback.py:196-197`) or raise after being counted (`gather.py:36-37`); `LeafLog.tool` is not a count | adaptive records carry `telemetry.locator_calls` from `AdaptiveAgent.locator_calls` (Task 11), on the run and the error path; the sidecar stays one row per LLM call | 13 |

**Revision 5 (2026-12-03, Task 13 re-review amendment).** The human owner authorized this narrow
amendment in chat on 2026-12-03 and approved `orchestration: null` on an adaptive error record whose
run failed before the controller initialized its question-scoped orchestration state. Revision 4
(the reviewed Task 13 candidate, SHA-256
`7281e20a55a5e335ba70a95906d78d3461b2ce95e5a3d6245fe8702d7426586c`) and Revisions 1–3 stay
historical baselines. Only P7, the Task 15 Interfaces and the Task 15 test list change. The spec
(R8, R8-A1) is unchanged: it defines no record schema, leaves the initial-gather boundary field to
the builder (§10.5 A5) and makes a missing annotation leave only its own metrics unavailable
(§10.5), which a null `orchestration` satisfies.

| Item | Verified against | Change | Tasks |
|---|---|---|---|
| A2 | `AdaptiveAgent.orchestration` is reset to null at `run` start (`adaptive.py:182`) and set to the question record, in `_answer`'s `finally`, only once the controller created its state (`adaptive.py:190-192, 200-206`); on a propagated exception the runner writes that snapshot, or null when none exists (`experiment.py:544-550, 567-569`). P7 named only the mapping, and Task 15 did not separate a null `orchestration` from an absent one | P7: the mapping whenever the question state was initialized (normal return or propagated exception), null only before; never null for lost, invalid or discarded state, nothing substituted. Task 15: a null `orchestration` is unavailable (initial metrics `None`, never the whole log), never zero decisions, re-asks or budget use | 13, 15 |

**Revision 6 (2026-12-07, Task 17, scorer semantics 2).** The human owner authorized
this amendment in chat on 2026-12-07, together with spec amendment R8-A2. Revision 5 (SHA-256
`e27d643ff03d8191702aca5aade1e02effb9eb23d2a3a35a5033418dc8949fc0`) stays the historical
baseline. Only this block, Task 17, and one row each in the intentional-changes table, the
approval checklist, the dependency notes and the coverage map are added. Tasks 0–16 are unchanged
and closed.

| Item | Verified against | Change | Tasks |
|---|---|---|---|
| A3 | `GOLD_UNITS` has no year, VND per share or days (`score_experiment.py:83-93`). `answer_in_gold_unit` refuses other kinds (`:179-193`). `load_gold` checks only presence, unit and pages, and unanswerable rows skip the unit check (`:383-400`). A comparison mode is checked only when a matching answer reaches `matches` (`:163-176`, `:322-330`). `paired` counts abstention as correct over all common ids (`:773-783`, `:346`), while `answer_accuracy` and `paired_bootstrap` use answerable rows (`:649`, `:797-825`). `load_run` keeps the gold ids present (`:533`). `--allow-partial` scores the rest (`:1002-1004`). `run_label` reads run provenance only (`:598-604`). `golden_harness.scorer_case` compares parsed JSON and discards Markdown (`tests/golden_harness.py:423-439`) | scoring semantics 2, selected by gold schema v2; semantics 1 byte-identical | 17 |

**Goal:** Add two opportunity-matched adaptive arms, Fixed Adaptive RAG (Python default policy) and
Dynamic Agentic RAG E2 (LLM orchestrator over the O1 observation), on top of the unchanged Advanced
RAG and legacy `agentic_rag`, together with the manifest v4 provenance and the backward-compatible
scorer extensions.

**Architecture:** A bounded state machine in Python (`src/agent/orchestrator.py`,
`src/agent/adaptive.py`) drives the shared planner, mapper, Gatherer and solver through
behaviour-preserving step functions (S1–S4, S6). Python computes the authorized set `A`, need
classification, legality, budgets, G1 and refusal codes. A policy object, Fixed or LLM, chooses only
among the legal actions at a fork. Advanced and legacy keep their code path, and golden records
recorded at d735b2c prove they did not change.

**Tech Stack:** Python 3.14, `unittest`, pydantic v2 (already a dependency), standard library only
for the bootstrap (`random`). No new dependency.

**Spec:** `docs/superpowers/specs/2026-11-29-dynamic-agentic-rag-design.md`, frozen at commit
`13c5ffd917ef34b0e399194177efac1f59a57c6f` (file SHA-256
`43fc4c5391aa227d27342be03d6ab3d1d78c4aedcba28ccfb9b3f09787401174`; approved R8 text
`92fb46eb8c4c0ab769cc8b9ff261dd608371d90ce53b7362b9e9189d018ba1f6`). Every `file:line` in this plan
points to d735b2c, which equals the source tree at 13c5ffd. Section numbers (§) are the spec's.

## Global Constraints

- **Baseline.** Source baseline d735b2c. The unit suite at d735b2c under environment E:
  `Ran 1102 tests`, `OK (skipped=3)` (measured 2026-11-29 in the frozen worktree
  `D:/finance_project/.worktrees/semantic-layer`, clean).
- **Environment E** (`AGENTS.md` §3): run from the feature worktree root; interpreter
  `D:/finance_project/.venv/Scripts/python`; `PYTHONPATH="src;."`; git on `PATH`; `TMP`/`TEMP`
  outside every work tree (`git -C "$TMP" rev-parse --show-toplevel` must fail with "not a git
  repository"). Focused tests first (`-m unittest tests.test_<name>`), then the full suite,
  `-m compileall -q src config`, `git diff --check`.
- **Regime R0.** S5 is deferred (§3.1, §13). No semantic YAML, fingerprint or
  `SEMANTIC_FINGERPRINT_VERSION` change. The ±1 branch of pass 2 is not implemented (§6.2).
- **Closed allowlists** (`AGENTS.md` §2). A task modifies only the files in its **Files** block.
  Needing another file is a stop condition.
- **Commits.** A commit step runs only if the human has authorized commits for this plan (asked
  once at Task 0, `AGENTS.md` §4). Without it, the task ends with the reviewed diff. No push, merge,
  rebase or pull request.
- **Goldens.** Recorded once, in Task 1, from the untouched d735b2c code. Re-recording or editing a
  golden file later is a stop condition (§11.1: "Any other difference fails the test").
- **Golden integrity check G.** The baseline is the Task 1 recording, never 13c5ffd (it has no
  goldens). Check G never names a commit that does not exist yet.
  - **Hash list, always.** Right after recording, in both the commit and the no-commit path,
    Task 1 writes `SHA256SUMS` (paths relative to `tests/fixtures/goldens`) to
    `D:/finagent-research-archive/2026-11-29-dynamic-agentic-rag/goldens/SHA256SUMS`, outside
    every work tree, and records the list's own SHA-256 and the file count.
  - **G-hash:** `sha256sum -c --strict SHA256SUMS` from `tests/fixtures/goldens`, plus a file-count
    comparison so that an added golden also fails. It is the check of Task 1 itself, and the
    permanent check when commits are not authorized.
  - **G-commit:** `git diff --exit-code <T1 commit> -- tests/fixtures/goldens` and an empty
    `git status --porcelain -- tests/fixtures/goldens`. It becomes the permanent check only after
    Task 1 Step 7 shows that the committed goldens pass G-hash.
  - Every run step below that names "goldens" runs `tests.test_regression_goldens` **and** check G
    (G-commit when established, else G-hash).
- **Shared semantics frozen.** No change to gates, sandbox, helpers, `Quantity`, metric tree,
  formulas, retrieval, the Gatherer cache key `(leaf, ticker, year, scope)`, shared-stage prompts,
  `Attempt`/`SolveResult` computation, or any refusal text of an existing code.
- **Quotas** (§8.1). Advanced: `Q_p` 0, `Q_s` 1, `Q_g` 0. Fixed and Dynamic: `Q_p` 1
  (`max_plan_repairs`), `Q_s` 4 (`1 + max_repairs`, `max_repairs` 3), `Q_g` 2
  (`max_gather_rounds`), `Q_r` 1 (`max_replans`, configurable), re-ask 1 (`max_reasks`), locator
  cap 6 (`max_locator_calls`) for every arm.
- **Tests** (`AGENTS.md` §3). `unittest`, deterministic, scripted LLMs, in-memory stores. No model
  loading, GPU, PostgreSQL, network or paid call. A mocked test is not evidence of live behaviour.
- **Data.** Never read gold answers. Scorer tests use synthetic gold rows only. Never commit
  `outputs/`, databases, indexes, caches or the gold file.
- **Files.** LF line endings. No edit to `PROJECT.md`, `AGENTS.md`, `CLAUDE.md`, `.claude/` or the
  spec.

## Review Focus

The five inputs most likely to bite a user that the spec implies but no spec test row names. Each
has its test in the owning task.

1. **Near-miss orchestrator replies.** An action in another case or with spaces (`" Gather"`), a
   target index out of range, a repeated index, or `targets` given for a non-`locate` action. Each
   is an invalid output: re-asked once, never coerced, then `orchestrator_invalid` (Task 12,
   `test_near_miss_replies_are_invalid_not_coerced`).
2. **Replan candidates that are valid but unusable.** A candidate that validates but has an
   unmapped or inapplicable metric, fails `_missing_fields`, or comes back `needs_clarification`.
   It is rejected, the old plan stays active, `Q_r` is consumed, `Q_s` is not, and the triggering
   fork re-opens with recomputed legality (Task 11, `test_unusable_replan_candidates_are_rejected`).
3. **Deferred location after the extraction session closed.** `locate_deferred` runs after
   `extract` has left its `with self._store.session()` block (`extractor.py:198-200`). It must open
   no session and call no retriever (Task 5,
   `test_deferred_location_opens_no_session_and_no_retrieval`).
4. **Resume after an interrupted write with the per-call usage sidecar.** Rows of a question whose
   record line never completed must be dropped at resume, so sidecar totals still equal record
   totals (Task 13, `test_resume_drops_usage_rows_of_unfinished_questions`).
5. **A corrupt initial-gather boundary.** A version-4 adaptive record whose
   `orchestration.initial_retrieval_calls` is negative, a boolean, a float, or larger than its
   retrieval log. The scorer refuses the run naming the record id; it never slices silently
   (Task 15, `test_bad_initial_boundary_is_refused`).

## Plan calls

The spec leaves these to the builder (§14) or does not decide them. Each is a proposal for the
reviewer.

| # | Decision | Where it binds |
|---|---|---|
| P1 | Module layout: `src/agent/evidence.py` (§4.2), `src/agent/authorization.py` (§6), `src/agent/guard.py` (§7), `src/agent/orchestrator.py` (state, legality, budgets, progress keys, decision log), `src/agent/policy.py` (O1 observation, Fixed and LLM policies, decision schema), `src/agent/adaptive.py` (`AdaptiveAgent`) | Tasks 6–12 |
| P2 | `OrchestratorConfig`, its loader and its strict reader `recorded_orchestrator_config` live in `config/settings.py`, next to `load_paraphrase_settings` and `recorded_paraphrase_settings`, so the scorer imports the reader without the agent package. Fields: `policy` (`"python_default"` or `"llm"`), `max_replans` (`Q_r`, `StrictInt` ≥ 0), `max_reasks` (`StrictInt`, 0 ≤ value ≤ 1, §5.5). The model has no defaults; the loader supplies them | Task 9 |
| P2a | **Propagation (F1)**, the planner pattern. `load_orchestrator_config(system, **overrides)` resolves once: defaults (`max_replans` 1, `max_reasks` 1, the system's policy) < `FINAGENT_ORCHESTRATOR_MAX_REPLANS` < overrides. `run_experiment.py` calls it once next to `load_paraphrase_settings()` and passes the same object to `run_manifest(orchestrator=…)` and `open_runner(orchestrator=…)`. A bound `open_runner` takes the manifest's validated block; a given config must equal it. The bound config reaches `build_agent` and `ExperimentRunner`. Unorchestrated systems resolve to `None`; the variable is not read for them | Tasks 9, 14 |
| P3 | **Recommended for approval.** `SYSTEMS` stays `("advanced_rag", "agentic_rag")`: `tests/test_agent_experiment.py:138` pins it and is not a listed migration exception. New `ADAPTIVE_SYSTEMS = ("fixed_adaptive_rag", "dynamic_agentic_rag")` and `ALL_SYSTEMS = SYSTEMS + ADAPTIVE_SYSTEMS` | Tasks 9, 14 |
| P4 | S1 step shapes: `draft_solution`, `declared_needs`, `precheck`, `execute`, `data_failure_fields` (Task 4). `solve()` composes them | Task 4 |
| P5 | S6 returns `AcceptedContext(facts, inherited)`. `inherited` is the validator's own `inherited` map; `facts` is the validator's own `_facts(question)`, so the effective context uses the validator's recognition and adds no rule (§6.1) | Tasks 3, 7 |
| P6 | Decision-log entry: `fork`, `legal`, `action`, `targets` (full keys or null), `decider` (`python_default`, `llm`), `valid` (first reply valid; always true for Python), `call` (Dynamic's decision-call index, else null), `digest` (SHA-256 of the canonical observation). A single-action fork is logged with decider `python_default` in both arms | Tasks 10–12 |
| P7 | Adaptive records add two keys: `orchestrator` (the config block) and `orchestration` = `{"decisions": [...], "plans": [{"version", "status", "reason", "fingerprint", "execution_equivalent"}], "used": {"plan_repairs", "replans", "solves", "gathers"}, "reasks": int, "initial_retrieval_calls": int or null}`. `used` is the `Budget` spend counter. Advanced and legacy records get neither key. Revision 4 (A1): adaptive records also carry `telemetry.locator_calls` (strict int ≥ 0, `AdaptiveAgent.locator_calls`), on the run and the error path; Advanced and legacy records do not. Revision 5 (A2): `orchestration` is that mapping whenever the controller initialized its question-scoped state, on a normal return and, as the agent's question snapshot, on an error record after a propagated exception; it is `null` only on an adaptive error record whose run failed before that initialization. Null never stands for lost, invalid or discarded initialized state, and no decisions, plans or `used` values are substituted for it | Tasks 11, 13 |
| P8 | A re-run of the same draft (after activation or `gather`) is emitted as a `solve` event whose `Attempt` keeps the draft's number. Attempt numbers count SolutionDraft calls across the run (G1, §7.2) | Task 11 |
| P8a | **Adaptive telemetry (F2).** When `run.orchestration` is not `None`: `telemetry.solver_gather_rounds = orchestration["used"]["gathers"]`; `calculation.attempts` = the number of distinct attempt numbers among solve events; `verification.attempts` has one entry per distinct number, carrying the outcome and problems of that draft's last execution, in number order. Re-run history stays in `orchestration.decisions`. When it is `None` (Advanced, legacy), `run_record` is unchanged (`experiment.py:224-252`) | Task 13 |
| P9 | A replan candidate with status `needs_clarification` is **rejected** (reason `clarify`), not terminal: the original plan already resolved the question. `unavailable` ends the run as `error` (§5.1) | Task 11 |
| P10 | Replan feedback (§5.3): Python builds English lines from the O1 observation only (unmet needs as `node ticker year scope: outcome reason`, gate codes, G1 dropped elements). No values, labels or code. Passed as `feedback=` to `QueryParaphraser.paraphrase`, the parameter plan repair already uses | Task 11 |
| P11 | F2 `refuse` reason: `facts_missing`. After `locate`, F2 is re-evaluated (`locate` is no longer legal for that version). F2 opens again only if its condition still holds | Tasks 10, 11 |
| P12 | Observation (O1) is a JSON-able dict rendered as canonical JSON (`sort_keys`, `ensure_ascii=False`, compact separators) between the lines `<observation>` and `</observation>` in the decision prompt. Locator targets carry an `index`; `locate` chooses indices, never keys | Tasks 10, 12 |
| P13 | Initial-gather boundary: `AdaptiveAgent` takes an optional `retrieval_calls: Callable[[], int]`. `open_runner` passes `lambda: retrieval.calls` for adaptive systems. The record field is the number of retrieval calls the first accepted plan's initial gather made, counted from the start of the run | Tasks 11, 14 |
| P14 | Per-call usage sidecar: `<out>.calls.jsonl`, one row per LLM call of every arm: `{"id", "index", "schema", "input_tokens", "output_tokens", "complete"}`. `complete` follows `_tokens_by_stage` (`experiment.py:496-507`): usage reported and no error. Token fields are null when the runner has no `TokenUsage`. `ExperimentRunner.last_calls` is a required attribute that `run_experiment.py` reads directly; no `getattr` fallback (F4). Revision 4 (A1): locator invocations are not LLM calls and never enter the sidecar; sidecar-to-record reconciliation covers the LLM fields only | Task 13 |
| P15 | Scorer outputs added by this plan (initial-retrieval split, available-row counts, bootstrap) are emitted for version-4 runs only. Version 1–3 and unmanifested outputs stay byte-identical (§10.5 "Historical reports are reproduced exactly"); a Task 1 golden pins this | Task 15 |
| P16 | Bootstrap output key `paired_bootstrap`: `{"metric": "answer_accuracy", "difference", "low", "high", "questions", "resamples", "seed", "level": 0.95}`. Percentile rule: sort the resampled differences `d`; `low = d[floor(0.025·R)]`, `high = d[ceil(0.975·R) − 1]`. CLI `--bootstrap-seed` (default 0) and `--bootstrap-resamples` (default 10000). Official values are fixed at the protocol freeze (§10.2) | Task 15 |
| P17 | **Recommended for approval.** Golden path normalization, restricted to environment-dependent paths. Fixture inputs (question file, corpus stub, BM25 manifest and pickle stubs, Chroma dir) are written under one temp root with fixed bytes and `os.utime(path, ns=(1_700_000_000_000_000_000,) * 2)`. Normalization replaces the temp-root prefix by `<inputs>` **only** in these values: manifest `dataset.path`, `corpus.path`, `bm25.pickle.path`, `chroma.path`; scorer `summary.json` `gold.path`, `runs.*`, `db`. A value outside that list, or one in it that does not start with the temp root, is compared raw. Sizes, `mtime_ns`, SHA-256 values, names, the semantic block, planner settings, config, model, sampling and every record field are compared unchanged; nothing is dropped. Records and `scores.jsonl` carry no input path and are not normalized | Task 1 |
| P18 | The observed-access metric (§10.4) gets no implementation task: its definition is frozen with the analysis plan (§10.2, §13). Records already keep `calculation.code` and `evidence`, which it needs | — |

## Gaps that need a human decision

| # | Gap | Evidence | Blocks | Recommendation |
|---|---|---|---|---|
| D1 | §6.1 pass 2 needs each stated year **interval**. `refine_question` computes ranges (`refine_questions.py:31-49`) but returns only the union `years`; the validator's `_facts` keeps only that union (`validator.py:220`). No existing interface exposes the intervals | spec §6.1; code above | Task 7, pass 2 only | **Recommended for approval.** A behaviour-preserving extraction in `src/main/refine_questions.py`: a public `year_intervals(question) -> tuple[tuple[int, int], ...]` returning the `(start, end)` pairs the two existing range patterns match, in match order, from the same sources (`fold_text(question)` and `question.casefold()`). `refine_question` builds its years from it with the existing `range(start, end + 1)` (inclusive endpoints; a reversed pair adds no year). Explicit-year matching, the patterns and the return dict of `refine_question` are unchanged. Pass 2 treats `(start, end)` as containing `y` when `start ≤ y ≤ end`. It is a shared-code change outside S1–S6 (§3.1), so it needs approval. Without approval, Task 7 stops at pass 2; it does not approximate intervals |

No other contradiction was found between the spec and d735b2c. Line drift of a few lines (for
example `solve()` starts at `solver.py:145`, the spec cites `:150-202`) changes nothing.

## Intentional behaviour changes

Every other change to an existing test assertion is a regression (`AGENTS.md` §2).

| Test or pin | Change | Spec | Task |
|---|---|---|---|
| `tests/test_agent_experiment.py:741` `manifest["manifest_version"] == 3` | → 4 | §11.1 current-version exception | 14 |
| `tests/test_score_experiment.py:608` `MANIFEST_VERSION == 3` | → 4; `:607` unchanged | §11.1 | 14 |
| `bound()` / `BOUND` (`tests/test_agent_experiment.py:377-388`) | gains `"orchestrator"`: `None` for unorchestrated systems, else `load_orchestrator_config(system).model_dump()`; an optional `orchestrator=` argument for the F1 mismatch tests | §11.1 | 14 |
| `FakeRunner` (`tests/test_agent_experiment.py:1032-1048`) | gains `last_calls = []` (class attribute); every existing assertion of the script tests unchanged | P14, F4 | 13 |
| Other current-version manifest builders found by the Task 14 audit | the same `orchestrator` addition and version, ids recomputed | §11.1 | 14 |
| `tests/test_regression_goldens.py` manifest comparison (written in Task 1) | expects `manifest_version` 4 and `orchestrator: null`; goldens unchanged | §11.1 R0 | 14 |
| `check_comparability` (`score_experiment.py:480`) `versions.pop() == 3` | `version is not None and version >= PLANNER_MANIFEST_VERSION` | §10.5 | 14 |
| `run_experiment.py --system` choices | `ALL_SYSTEMS` | §9.1 | 14 |
| `ExtractionResult`, `LeafLog`, `AgentRun` | one defaulted field each (`deferred=()`, `warnings=()`, `orchestration=None`); records unchanged | S2, S3, §9.1 | 2, 5, 11 |
| none | Task 17 changes no existing assertion, golden or output of semantics 1 | R8-A2 | 17 |

## Dependencies and rollback boundaries

```
T0 ─ T1 ─┬─ T2 ─┐
         ├─ T3 ─┼─ T7 (D1) ─┐
         ├─ T4 ─┤           │
         └─ T5 ─┴─ T6 ──────┼─ T10 ─ T11 ─ T12 ─ T13 ─ T14 ─ T15 ─ T16
              T8 ───────────┤
              T9 ───────────┘
```

- **T1–T5** change shared code without changing behaviour. Each is one revertible commit; the
  goldens and the existing suite guard each.
- **T6–T12** add adaptive-only modules. Reverting them removes the arms and leaves Advanced and
  legacy untouched.
- **T14 is atomic.** The manifest writer, orchestrator propagation (P2a), runner binding, the
  `--system` choices, scorer acceptance and the version pins move to v4 together. Splitting it
  leaves the suite red, or lets an adaptive run write a manifest without its orchestrator block.
- **T15** extends the scorer for v4 only. Reverting it keeps v4 accepted and scored as before.
- No task changes persisted data, schemas, indexes or the corpus.
- **T17** follows the governance commit B that applies R8-A2 and this Revision 6, and adds scoring
  semantics 2 for gold schema v2 only. Reverting it restores semantics 1 only. A v2 gold file with
  a year or unsupported row is then refused by the old `load_gold` (no `gold_answer_numeric`). A v2
  file of numeric rows only would be scored by semantics 1 without notice, so an official result
  requires `scoring_semantics: 2` in its output and the scorer's SHA-256 in its provenance
  (R8-A2).

---

### Task 0: Gate and workspace

**Files:** none modified.

- [ ] **Step 1: Ask for the approvals this plan needs.** In chat: (a) approval of this plan;
  (b) creating branch `feat/dynamic-agentic-rag` from `13c5ffd` in worktree
  `D:/finance_project/.worktrees/dynamic-agentic-rag`; (c) whether per-task commits on that
  branch are authorized (the hash list is captured either way; a commit can become the G-commit
  baseline only after Task 1 Step 7); (d) decisions D1, P3 and P17
  (see "Approval checklist"). Stop until (a), (b), P3 and P17 are given; D1 is needed before
  Task 7.
- [ ] **Step 2: Create the worktree** (after approval):
  `git worktree add -b feat/dynamic-agentic-rag D:/finance_project/.worktrees/dynamic-agentic-rag 13c5ffd`.
- [ ] **Step 3: Verify the baseline** in the new worktree under environment E. Expected:
  `git rev-parse HEAD` = `13c5ffd…`; `git diff d735b2c --stat -- src config scripts tests` empty;
  the suite prints `Ran 1102 tests` and `OK (skipped=3)`. Any other result is a stop condition.

**Completion:** worktree exists, baseline matches, approvals recorded in chat.

---

### Task 1: Golden regression harness at d735b2c

**Objective.** Record Advanced and legacy behaviour before any source change (§11.1, §11.2), and the
historical scorer outputs (§10.5).

**Files:**
- Create: `tests/golden_harness.py`
- Create: `tests/test_regression_goldens.py`
- Create: `tests/fixtures/goldens/advanced_rag/<scenario>.json`, `tests/fixtures/goldens/agentic_rag/<scenario>.json`
- Create: `tests/fixtures/goldens/<system>/manifest.json` for both systems
- Create: `tests/fixtures/goldens/scorer/<case>.json`

**Interfaces:**
- Produces:
  - `SCENARIOS: dict[str, Callable[[], Scenario]]`, keys exactly: `lookup`, `change`, `roe`,
    `plan_invalid`, `data_not_gathered`, `gates_failed`, `retriever_found`,
    `retriever_table_error`, `retriever_unknown_chunk`, `locator_found`, `locator_rejected`,
    `locator_fallback_error`, `locator_skipped`, `next_year_fallback`, `usage_reported`,
    `usage_missing`, `exception`, `facts_missing`, `metric_unmapped`, `clarify`, `llm_unavailable`.
  - `@dataclass(frozen=True) class Scenario: question: str; qa_history: tuple; replies: tuple; store: InMemoryReportStore; retriever: object | None; usage: bool`.
  - `class RecordingLlm` wraps the scripted LLM and keeps `calls: list[tuple[str, str]]`, each
    `(schema.__name__, prompt)`.
  - `run_scenario(system: str, name: str, *, build: Callable | None = None) -> dict` returning
    `{"record": dict, "calls": [[schema, prompt], ...], "retrieval": [...]}`. The record comes from
    an `ExperimentRunner` with `manifest_id=None`; `telemetry.seconds` is removed. `build(system,
    llm, store, retriever)` defaults to a `ReasoningAgent` with `experiment_config(system)`; Task 11
    passes a builder for the adaptive systems.
  - `golden_manifest(system: str) -> dict`: `run_manifest` over fixture inputs, without the
    `code` block, with only the P17 path values normalized.
  - `normalize_paths(document: dict, root: Path, fields: tuple[tuple[str, ...], ...]) -> dict`:
    replaces the `root` prefix in exactly the listed field paths (P17) and returns a copy.

    A test pins it: `test_normalization_touches_only_listed_path_fields` changes `corpus.size`,
    `corpus.mtime_ns` and `bm25.manifest_sha256` in a copy of the golden manifest and expects the
    comparison to fail for each.
  - `load_golden(system: str, name: str) -> dict`; recording when `FINAGENT_RECORD_GOLDENS=1`.
- Reuse: `ScriptedLlm` (`tests/agent_fixtures.py:61`), `InMemoryReportStore`
  (`tests/extraction_fixtures.py:56`), plans and stores of `tests/test_agent_experiment.py:66-118`,
  `_UsageStub` (`tests/test_agent_experiment.py:606`).

- [ ] **Step 1: Write the comparison test.**

```python
class AdvancedGoldenTest(unittest.TestCase):
    def test_records_prompts_and_retrieval_match_d735b2c(self):
        for system in ("advanced_rag", "agentic_rag"):
            for name in SCENARIOS:
                with self.subTest(system=system, scenario=name):
                    self.assertEqual(run_scenario(system, name), load_golden(system, name))

    def test_manifest_matches_d735b2c_except_code(self):
        for system in ("advanced_rag", "agentic_rag"):
            with self.subTest(system):
                self.assertEqual(golden_manifest(system), load_golden(system, "manifest"))

    def test_locator_skipped_scenario_reaches_the_cap(self):
        golden = load_golden("advanced_rag", "locator_skipped")
        self.assertEqual(sum(s == "PointerAnswer" for s, _ in golden["calls"]), 6)
        self.assertIn("locator_skipped", {e["tool"] for e in golden["record"]["evidence"]})

    def test_records_carry_no_manifest_id(self):
        for system in ("advanced_rag", "agentic_rag"):
            self.assertIsNone(load_golden(system, "lookup")["record"]["manifest_id"])
```

  A `HistoricalScorerGoldenTest` scores three synthetic fixture runs (a version-3 manifest run, a
  version-2 run, a run without a manifest; synthetic gold rows with and without `gold_documents`,
  evidence groups and pages) through `score_experiment.main([...])` into a temp `--out-dir`, with
  and without `--db` (a temp SQLite corpus built the way `tests/test_score_experiment.py` builds
  its corpus fixture), and asserts `summary.json` and `scores.jsonl` equal the stored
  goldens after path canonicalization.

- [ ] **Step 2: Run it.** `-m unittest tests.test_regression_goldens`. Expected: FAIL, golden
  files missing.
- [ ] **Step 3: Record** with `FINAGENT_RECORD_GOLDENS=1`. `git diff d735b2c -- src config scripts`
  must be empty at this moment.
- [ ] **Step 4: Capture the hash list** immediately, before anything else runs, in both paths:
  `cd tests/fixtures/goldens && find . -type f -name '*.json' | sort | xargs sha256sum` to the
  archive path of check G. Record the list's SHA-256 and the file count in the task report.
- [ ] **Step 5: Run twice** without the variable, with `PYTHONHASHSEED=1` and `PYTHONHASHSEED=987`.
  Expected: PASS both; G-hash passes. Then the full suite: `Ran 1102+N tests`, `OK (skipped=3)`.
- [ ] **Step 6: Commit** (if authorized): `test(regression): record Advanced and legacy goldens at d735b2c`.
- [ ] **Step 7: Establish the permanent baseline.** With a Step 6 commit: run G-hash again on the
  committed tree, and check that `git ls-files tests/fixtures/goldens` lists exactly the hashed
  files; only then the commit id becomes the G-commit baseline, recorded in the task report.
  If G-hash fails here, it is a stop condition and no baseline is established. Without a commit,
  G-hash stays the permanent check.

**Completion:** every scenario of §11.1 recorded for both systems; manifest and historical scorer
goldens recorded; passes under two hash seeds; hash list captured (checksum and file count) and
verified; G-commit baseline recorded only if Step 7 passed.

---

### Task 2: S2, `LeafLog.warnings`

**Files:**
- Modify: `src/agent/types.py:22-34` (`LeafLog`)
- Modify: `src/agent/gather.py:154-170` (`_leaf_log`)
- Test: `tests/test_agent_gather.py`

**Interfaces:**
- Produces: `LeafLog.warnings: tuple[str, ...] = ()`, the last field. Found: `outcome.extracted.warnings`;
  NotFound: `outcome.warnings`; any other outcome: `()`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_leaf_log_carries_outcome_warnings(self):
    # a NotFound whose locator call raised: warnings include "llm_fallback_error:TimeoutError"
    self.assertIn("llm_fallback_error:TimeoutError", log.warnings)

def test_found_from_next_year_report_keeps_its_warning(self):
    self.assertIn("from_next_year_report", found_log.warnings)

def test_record_evidence_fields_are_unchanged(self):
    self.assertEqual(set(record["evidence"][0]), {"leaf_id", "ticker", "year", "scope", "outcome",
        "reason", "value", "chunk_id", "doc_id", "page", "row_label", "tool"})
```

- [ ] **Step 2: Run** `-m unittest tests.test_agent_gather`. Expected: FAIL (`LeafLog` has no
  `warnings`).
- [ ] **Step 3: Implement** the field and its population in `_leaf_log`.
- [ ] **Step 4: Run** `tests.test_agent_gather`, `tests.test_regression_goldens`, then the full
  suite. Expected: PASS; goldens unchanged.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): expose leaf outcome warnings on LeafLog (S2)`.

---

### Task 3: S6, accepted conversational context

**Files:**
- Modify: `src/query_paraphrase/validator.py:360-469` (`_subquery_issues`), `:631-663` (`validate_plan`)
- Modify: `src/query_paraphrase/paraphraser.py:47-112` (one method)
- Test: `tests/test_query_validation.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class AcceptedContext: facts: Mapping[str, frozenset]; inherited: Mapping[tuple[str, int], frozenset[str]]`.
    `facts` has exactly the keys of `_facts` (`validator.py:215-225`): `ticker`, `ticker_support`,
    `year`, `metric`, `scope`, `period`, `unit`. `inherited` keys are `(fact, turn)` as
    `_subquery_issues` builds them (`validator.py:418-420`).
  - `accepted_context(raw, question, qa_history=None, *, registry, settings, semantic=None) -> AcceptedContext | None`:
    `None` unless the plan's validation result is `valid`.
  - `QueryParaphraser.accepted_context(question: str, qa_history, plan: QueryPlan) -> AcceptedContext | None`,
    delegating with the paraphraser's own registry, settings and layer.
- Internals: `_subquery_issues` returns `(issues, inherited)`; a private `_validated(...)` returns
  `(ParaphraseResult, facts, inherited)`; `validate_plan` returns its first element. No rule is added.

- [ ] **Step 1: Write the failing tests.**

```python
def test_explicit_context_ref_ticker_is_accepted(self):
    ctx = accepted_context(follow_up_plan, "Còn công ty đó năm 2022 thì sao?", history, **KW)
    self.assertEqual(ctx.inherited[("ticker", 0)], frozenset({"VJC"}))

def test_bare_follow_up_inherits_the_metric(self):
    ctx = accepted_context(bare_plan, "Còn HVN thì sao?", history, **KW)
    self.assertEqual(ctx.inherited[("metric", 0)], frozenset({"interest_expense"}))

def test_unsupported_context_returns_none(self):  # no follow-up form → unsupported_context
    self.assertIsNone(accepted_context(plan_with_ref, "Doanh thu VJC 2023?", history, **KW))

def test_ambiguous_context_returns_none(self): ...

def test_unreferenced_history_contributes_nothing(self):
    self.assertEqual(dict(ctx.inherited), {})

def test_validate_plan_is_the_first_element_of_validated(self):
    for raw, question, history in EXISTING_PLAN_CASES:  # the plans this module already tests
        self.assertEqual(validate_plan(raw, question, history, **KW),
                         _validated(raw, question, history, **KW)[0])
```

  The existing `test_query_*` suites run unmodified; they are the behavioural proof.

- [ ] **Step 2: Run** `-m unittest tests.test_query_validation`. Expected: FAIL (no
  `accepted_context`).
- [ ] **Step 3: Implement** the refactor and the two functions.
- [ ] **Step 4: Run** `tests.test_query_validation`, `tests.test_query_paraphrasing`,
  `tests.test_query_period_context`, `tests.test_query_contracts`, goldens, full suite. Expected:
  PASS, no existing assertion changed.
- [ ] **Step 5: Commit** (if authorized): `feat(query): export the context the validator accepted (S6)`.

---

### Task 4: S1, solver step functions

**Files:**
- Modify: `src/agent/solver.py:145-202` (`solve`) and its internals
- Test: `tests/test_agent_solver.py`

**Interfaces:**
- Produces (all in `src/agent/solver.py`):
  - `draft_solution(question, plan, mappings, tree, facts: FactSet, context, llm, last_attempt: Attempt | None) -> SolutionDraft | None`:
    one SolutionDraft call; `None` on `LlmMalformedOutput`.
  - `declared_needs(draft: SolutionDraft) -> tuple[DataNeed, ...]`.
  - `precheck(draft, tree) -> tuple[Answer | None, tuple[str, ...], tuple[str, ...]]`: `(claimed,
    claim_problems, blocking)`; `blocking` holds the unknown-node problems followed by the claim
    problems, empty when every node is known (`solver.py:170-174`).
  - `@dataclass(frozen=True) class Execution: kind: Literal["data_failure", "failure", "no_claim", "gates_failed", "passed"]; problems: tuple[str, ...]; result: ExecutionResult | None; gate_codes: tuple[str, ...]; metrics_used: tuple[str, ...]`.
    `problems` is empty for `data_failure`; `gate_codes` are the codes of error-severity gate
    issues; `metrics_used` is `trace.metrics_used()` whenever the sandbox returned a result.
  - `execute(draft, claimed, claim_problems, tree, facts: FactSet, context) -> Execution`: sandbox,
    then gates (`solver.py:178-194`), over exactly `facts`.
  - `data_failure_fields(needs, gatherer, claim_problems) -> tuple[tuple[LeafLog, ...], tuple[str, ...], tuple[DataNeed, ...]]`:
    `(failed, problems, ungathered)`, the shared computation of `solver.py:181-185`.
- `solve()` keeps its signature and composes these steps in the same order: precheck → (gather new
  needs while rounds remain) → execute → data-failure fields.

- [ ] **Step 1: Write the failing tests.**

```python
def test_execute_reads_only_the_given_facts(self):
    run = execute(draft, claimed, (), tree, FactSet(()), context)
    self.assertEqual((run.kind, run.problems), ("data_failure", ()))

def test_draft_solution_returns_none_on_malformed_output(self):
    self.assertIsNone(draft_solution(Q, plan, maps, tree, facts, ctx, ScriptedLlm(LlmMalformedOutput("x")), None))

def test_precheck_blocks_unknown_nodes_before_any_gather(self):
    self.assertEqual(precheck(draft_with("nope"), tree)[2][0], "unknown node id: nope")

def test_gate_failure_keeps_codes_and_metrics_used(self):
    self.assertEqual(run.gate_codes, ("formula",)); self.assertIn("roe", run.metrics_used)
```

- [ ] **Step 2: Run** `-m unittest tests.test_agent_solver`. Expected: FAIL (names undefined).
- [ ] **Step 3: Implement** by moving the existing lines into the step functions; no logic change.
- [ ] **Step 4: Run** `tests.test_agent_solver`, `tests.test_agent_agent`, goldens, full suite.
  Expected: PASS; goldens byte-equal.
- [ ] **Step 5: Commit** (if authorized): `refactor(agent): split solve into step functions (S1)`.

---

### Task 5: S3, deferred locator

**Files:**
- Modify: `src/extraction/extractor.py:68-75` (`ExtractionResult`), `:196-201` (`extract`), `:232-249` (`_outcome`); add `locate_deferred`
- Modify: `src/agent/gather.py:39-151` (`Gatherer`)
- Test: `tests/test_extraction_extractor.py`, `tests/test_agent_gather.py`

**Interfaces:**
- Produces (extractor):
  - `@dataclass(frozen=True) class DeferredLocate: ticker: str; scope: Scope; request: LeafRequest; role: SourceRole; docs: tuple[_Doc, ...]; deterministic: NotFound; job: _Job`,
    property `documents -> int` (`len(docs)`). It holds the §5.1 snapshot: the full key and
    request, the template and leaf (through `job`), role and source year, the loaded documents in
    order, the source's cached ranking (`job.call`), and the deterministic NotFound.
  - `ExtractionResult.deferred: tuple[DeferredLocate, ...] = ()`.
  - `LeafExtractor.extract(ticker, scope, requests, *, defer_locator: bool = False)`. With `True`,
    the NotFound branch at `extractor.py:245-248` returns the deterministic NotFound and appends a
    snapshot instead of calling `_locate`.
  - `LeafExtractor.locate_deferred(snapshot: DeferredLocate) -> Outcome`: runs
    `self._locate(snapshot.job, snapshot.docs, snapshot.role, snapshot.deterministic)` unchanged.
- Produces (Gatherer), `Key = tuple[str, str, int, str]`:
  - `Gatherer(..., defer_locator: bool = False)`; `gather` keeps its signature.
  - `deferred_keys() -> tuple[Key, ...]`: unlocated snapshots in canonical order (creation order).
  - `demand(keys: Iterable[Key]) -> int`: sum of `documents`.
  - `locator_remaining() -> int`: `max_locator_calls − calls`; 0 without a locator.
  - `locate(keys: Iterable[Key]) -> tuple[LeafLog, ...]`: in canonical order, one key at a time;
    clears `CappedLocator.skipped` before each key and attributes `locator_skipped` to that full key;
    replaces the key's log in place (same index in `log`) and its cache entry; consumes the snapshot.
  - `discard_deferred() -> None`.
  - `need_keys(need) -> list[Key]` (public `_need_keys`), `cached(key) -> LeafLog | None`,
    `facts_for(keys: Iterable[Key]) -> FactSet` (Found facts of those keys only).

- [ ] **Step 1: Write the failing tests.**

```python
def test_deferred_location_opens_no_session_and_no_retrieval(self):  # Review Focus 3
    result = extractor.extract("VJC", "consolidated", [req], defer_locator=True)
    sessions, ranks = store.sessions_opened, retriever.calls
    extractor.locate_deferred(result.deferred[0])
    self.assertEqual((store.sessions_opened, retriever.calls), (sessions, ranks))

def test_deferred_snapshot_matches_the_deterministic_search(self):  # §11.8
    self.assertEqual([d.doc.doc_id for d in snap.docs], inline_doc_ids)

def test_deferred_locate_equals_inline_outcome_and_invocations(self):  # §11.8
    self.assertEqual(deferred_outcomes, inline_outcomes)
    self.assertEqual(deferred_locator.calls, inline_locator.calls)  # [(leaf_id, doc_id), ...]
    self.assertEqual(deferred_retriever.calls, inline_retriever.calls)

def test_cap_truncates_two_targets_of_three_documents(self):  # cap 4, §11.8
    gatherer.locate(gatherer.deferred_keys())
    self.assertEqual(locator.calls, [(t1, d1), (t1, d2), (t1, d3), (t2, d1)])
    self.assertEqual(gatherer.cached(key2).tool, "locator_skipped")

def test_skip_is_attributed_to_the_full_key_across_tickers(self):  # same leaf and year, VJC and HVN
    self.assertEqual((gatherer.cached(vjc).tool, gatherer.cached(hvn).tool), ("locator", "locator_skipped"))

def test_group_order_is_a_stable_concatenation_not_a_sort(self):  # §11.8
    self.assertEqual(gatherer.deferred_keys(), expected_concatenation)

def test_discard_deferred_leaves_no_snapshot(self):
    gatherer.discard_deferred(); self.assertEqual(gatherer.deferred_keys(), ())

def test_inline_mode_is_the_default_and_unchanged(self): ...
```

- [ ] **Step 2: Run** `tests.test_extraction_extractor`, `tests.test_agent_gather`. Expected: FAIL.
- [ ] **Step 3: Implement.** Verify that `_found`, `_ranked_views`, `_restated`, `_role_warnings`
  and `_combine_variants` read only `job` and in-memory documents; the Review Focus 3 test pins it.
- [ ] **Step 4: Run** both suites, goldens, full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(extraction): deferred locator snapshots for adaptive arms (S3)`.

---

### Task 6: Active membership and need classification (§4.2, S4)

**Files:**
- Create: `src/agent/evidence.py`
- Test: `tests/test_agent_evidence.py`

**Interfaces:**
- Consumes: Task 5 `Gatherer.need_keys`, `cached`, `facts_for`; `build_helpers`
  (`helpers.py:169`); `MissingFact`, `MetricUnavailable`.
- Produces:
  - `InvalidCheck = Literal["applicability", "helper_node"]`.
  - `need_validity(need: DataNeed, tree, templates) -> InvalidCheck | None` (§4.2 "Need validity").
  - `satisfiable(need, facts: FactSet, tree, templates, context: ExecutionContext) -> bool`: the
    shared helper per covered year with a discarded `Trace`; `fact` uses the leaf's `period_kind`;
    `MissingFact` and `MetricUnavailable` → `False`; any other exception → `True` (calculation
    failure, handled as F4).
  - `inside(need, gatherer, authorized: frozenset[Key]) -> bool`: every key of `need_keys(need)` in
    `authorized`.
  - `@dataclass(frozen=True) class Classification: fork: Literal["F3", "F4", "F5"] | None; rerun: bool; activate: frozenset[Key]; invalid: tuple[tuple[DataNeed, InvalidCheck], ...]; unmet: tuple[DataNeed, ...]; unmet_logs: tuple[LeafLog, ...]; ungathered: tuple[DataNeed, ...]; unauthorized: tuple[DataNeed, ...]`.
  - `classify(needs, gatherer, active: frozenset[Key], authorized: frozenset[Key], tree, templates, context) -> Classification`:
    steps 0–5 in order. Step 0 returns `fork="F4"` with `invalid` and nothing activated. Step 1
    sets `activate` (cached, non-active keys of authorized unsatisfiable needs) and `rerun` (at
    least one becomes satisfiable over `active ∪ activate`; then `fork` is `None`). Otherwise
    steps 2–5 are evaluated over `active ∪ activate`. `ungathered` is always the list of valid,
    authorized, unsatisfiable needs with a key absent from the cache, so F5 can offer `gather`.
    `unmet_logs` are `Gatherer.failures` of the unmet needs, restricted to active keys.

- [ ] **Step 1: Write the failing tests**, one per §11.8 classification row, each asserting `fork`
  (and lists where the row says so):

```python
def test_first_alternative_missing_second_complete_is_satisfiable(self):   # not F5
def test_unmet_wins_over_ungathered(self):                                  # F5
def test_cached_non_found_plus_absent_key_is_ungathered(self):              # F3, differs from Gatherer.unmet
def test_nested_alternative_complete_is_satisfiable(self):                  # Gatherer.unmet reports unmet
def test_missing_unused_operand_top_and_nested_levels(self):                # satisfiable
def test_genuinely_unsatisfied_formula_all_cached(self):                    # F5
def test_calculation_failure_is_not_missing_evidence(self):                 # F4
def test_inapplicable_need_is_invalid(self):                                # F4, "applicability"
def test_fact_on_derived_metric_is_invalid_whatever_the_evidence(self):     # F4, "helper_node", nothing activated
def test_avg_balance_on_flow_leaf_or_derived_node_is_invalid(self):         # F4
def test_valid_fact_and_avg_balance_needs_are_satisfiable(self):
def test_avg_balance_prior_year_absent_is_ungathered(self):                 # F3
def test_valid_fact_cached_not_found_is_unmet(self):                        # F5
def test_invalid_need_wins_over_missing_evidence(self):                     # F4; unmet still listed
def test_wrong_period_fact_with_everything_satisfiable(self):               # F4 (UNDECLARED_DATA)
def test_wrong_period_fact_with_another_need_unmet(self):                   # F5
def test_wrong_period_fact_with_another_need_ungathered(self):              # F3
def test_unauthorized_only_failure_goes_to_f4(self):                        # nothing activated
def test_unauthorized_plus_authorized_unmet_is_f5(self):
def test_unauthorized_plus_authorized_ungathered_is_f3(self):               # ungathered excludes it
def test_unauthorized_key_cached_by_superseded_plan_is_not_activated(self): # F4
def test_invalid_need_outside_a_is_f4_at_step_0(self):
def test_activation_makes_a_need_satisfiable_and_requests_a_rerun(self):    # rerun True, fork None
def test_flat_single_plan_agrees_with_gatherer_unmet(self):                 # same unmet needs
```

- [ ] **Step 2: Run** `-m unittest tests.test_agent_evidence`. Expected: FAIL.
- [ ] **Step 3: Implement.** No change to `gather.py` or `helpers.py`.
- [ ] **Step 4: Run** it and the full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): active evidence membership and need classification`.

---

### Task 7: Authorization `A`, effective context and obligations (§6)

**Files:**
- Create: `src/agent/authorization.py`
- Test: `tests/test_agent_authorization.py`
- Modify, only if D1 is approved: `src/main/refine_questions.py:25-52` (extract `year_intervals`
  as D1 specifies), test `tests/test_refine_questions.py` (new tests only)

**Interfaces:**
- Consumes: Task 3 `AcceptedContext`; `tree.required_leaves` (`metric_tree.py:406-430`),
  `tree.applies`, `templates.get`; D1's `year_intervals`.
- Produces:
  - `@dataclass(frozen=True) class EffectiveContext: tickers: frozenset[str]; years: frozenset[int]; intervals: tuple[tuple[int, int], ...]; metrics: frozenset[str]; scopes: frozenset[str]; periods: frozenset[str]`.
  - `effective_context(question: str, accepted: AcceptedContext, default_scope: Scope) -> EffectiveContext`:
    tickers = `facts["ticker_support"]` ∪ inherited tickers; years = `facts["year"]` ∪ inherited
    years; intervals = `year_intervals(question)` (D1); metrics = `facts["metric"]` ∪ inherited metrics; scopes = stated ∪ inherited, else
    `{default_scope}`; periods likewise. Free-text `metric_text` authorizes nothing.
  - `authorized_keys(plan, mappings, context: EffectiveContext, tree, templates, default_scope) -> frozenset[Key]`:
    pass 1 (subqueries as `(node, ticker, year, scope)`), pass 2 (every year of each
    `context.intervals` pair with `start ≤ b.year ≤ end`, no ±1), pass 3 (every leaf of every alternative at its offset year; for each closing leaf reached
    at offset 0, the year−1 key). Each pass runs once over the previous pass's output. Tickers must
    be in `context.tickers`, scopes in `context.scopes`, nodes applicable to the ticker's template.
  - `@dataclass(frozen=True) class Obligations: tickers: frozenset[str]; years: frozenset[int]; metrics: frozenset[str]; scopes: frozenset[str]; periods: frozenset[str]; inherited: Mapping[str, frozenset]`
    (`inherited` is `C_q⁰` by field).
  - `obligations(question_context: EffectiveContext, first: AcceptedContext) -> Obligations`: `T_q`
    = `facts["ticker"]` ∪ `C_q⁰` tickers; `Y_q`, `M_q`, scope and period as §6.3.
  - `dropped_inherited(obligations, plan, accepted: AcceptedContext) -> tuple[str, ...]`: each value
    of `C_q⁰` that the new plan neither states nor inherits through an accepted `context_ref`, or
    that no subquery carries in that field, as `"field:value"`, sorted.

- [ ] **Step 1: Write the failing tests.**

```python
def test_base_year_is_authorized(self):
def test_stated_range_years_are_authorized(self):                      # needs D1
def test_plus_or_minus_one_is_not_authorized_under_r0(self):           # flow leaf at y−1 outside A
def test_nested_offset_roe_prior_equity_is_authorized(self):           # owners_equity y−1
def test_avg_balance_prior_closing_key_is_authorized(self):
def test_year_minus_two_is_not_authorized(self):
def test_ticker_outside_context_is_excluded(self):
def test_scope_is_never_widened(self):
def test_inherited_ticker_is_in_a_and_in_t_q(self):
def test_bare_follow_up_metric_is_in_a_and_in_m_q(self):
def test_unreferenced_history_contributes_nothing(self):
def test_replan_dropping_an_inherited_ticker_or_metric_is_reported(self):
def test_every_initial_request_key_of_a_valid_plan_is_in_a(self):     # over the golden plans
```

  With D1 approved, `tests/test_refine_questions.py` gains (existing assertions unchanged):

```python
def test_year_intervals_returns_matched_pairs_in_order(self):
    self.assertEqual(year_intervals("Doanh thu VJC từ năm 2020 đến năm 2022 và 2023-2024"),
                     ((2020, 2022), (2023, 2024)))
def test_refine_question_years_unchanged_for_ranges_and_endpoints(self):
    for q in ("giai đoạn 2020 đến 2023", "2021-2023", "năm 2019 – năm 2020", "2023-2021", "2022"):
        self.assertEqual(refine_question(q, KNOWN)["years"], BASELINE_YEARS[q])   # d735b2c values
def test_reversed_range_adds_no_year_beyond_its_endpoints(self):              # "2023-2021"
```

  `BASELINE_YEARS` is computed at d735b2c and written into the test as literals before the
  extraction.

  The spec row "± 1 with an approved S5 phrase" (§11.8) belongs to R1 and is not written under R0.

- [ ] **Step 2: Run** `-m unittest tests.test_agent_authorization`. Expected: FAIL.
- [ ] **Step 3: Implement.** If D1 is not approved, stop before pass 2 and report.
- [ ] **Step 4: Run** it, `tests.test_refine_questions` (if touched), full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): authorized evidence set and obligations`.

---

### Task 8: Guard G1 (§7)

**Files:**
- Create: `src/agent/guard.py`
- Test: `tests/test_agent_guard.py`

**Interfaces:**
- Consumes: Task 7 `Obligations`; `Trace`, `TraceStep(helper, args, result, fact_keys, detail)`
  (`helpers.py:169-173`); `FactKey`.
- Produces:
  - `Element = tuple[str, str, int, str]` (node, ticker, year, scope).
  - `baseline(needs: Iterable[DataNeed], obligations: Obligations, default_scope: Scope) -> frozenset[Element]`:
    declared needs restricted to `M_q × T_q × Y_q × scope`; for `avg_balance` both years.
  - `g1_applies(attempt_number: int, after_replan: bool) -> bool`: `attempt_number >= 2 or after_replan`.
  - `g1_dropped(baseline: frozenset[Element], trace: Trace, tree, templates, obligations) -> tuple[Element, ...]`:
    sorted elements not satisfied (§7.2 pass condition) and not excused by a selection exception
    (conditions 1–4, axis rule). `cross_check` steps never satisfy. Condition 2 compares a mapping
    value with an evaluation's `result` through the trace renderer, so value and dimension both
    count.

- [ ] **Step 1: Write the failing tests**, one per §11.6 row:

```python
def test_candidate_omitted_during_repair_is_dropped(self):
def test_unneeded_evidence_excluded_through_argmax_passes(self):
def test_exclusion_with_if_is_blocked_known_false_refusal(self):
def test_wrong_direction_argmin_passes_recorded_as_l2(self):
def test_wrong_key_value_on_excluded_key_is_blocked(self):
def test_wrong_key_value_on_kept_key_is_blocked(self):
def test_equal_value_collision_passes_recorded_as_l3(self):
def test_mislabel_in_step_supporting_no_exception_passes_l3(self):
def test_context_mismatch_other_year_or_scope_is_blocked(self):
def test_entity_axis_selection_passes(self):
def test_temporal_axis_selection_passes(self):
def test_year_keyed_values_from_other_ticker_or_scope_blocked(self):
def test_mixed_or_string_year_keys_have_no_axis(self):
def test_baseline_uses_declared_needs_only_without_traces(self):
def test_alternative_formula_path_through_metric_passes(self):
def test_leaf_read_inside_parent_metric_passes(self):
def test_leaf_read_for_other_year_or_only_cross_check_blocked(self):
def test_leaf_read_through_avg_balance_passes_both_years(self):
```

  The row "replan dropping a stated ticker → validator rejects" is tested in Task 11.

- [ ] **Step 2: Run** `-m unittest tests.test_agent_guard`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** it and the full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): anti-regression evidence guard G1`.

---

### Task 9: `OrchestratorConfig`, systems, presets and refusal texts

**Files:**
- Modify: `config/settings.py` (after `recorded_paraphrase_settings`, `:88-106`)
- Modify: `src/agent/experiment.py:37-60` (systems and presets)
- Modify: `src/agent/answer.py:25-33` (`_REFUSALS`)
- Test: `tests/test_orchestrator_config.py` (create), `tests/test_agent_experiment.py` (new tests only)

**Interfaces:**
- Produces (`config/settings.py`):
  - `class OrchestratorConfig(BaseModel)`, `ConfigDict(extra="forbid", frozen=True)`:
    `policy: Literal["python_default", "llm"]`, `max_replans: StrictInt = Field(ge=0)`,
    `max_reasks: StrictInt = Field(ge=0, le=1)`; no defaults.
  - `ORCHESTRATOR_POLICIES = {"fixed_adaptive_rag": "python_default", "dynamic_agentic_rag": "llm"}`,
    `UNORCHESTRATED_SYSTEMS = ("advanced_rag", "agentic_rag")`.
  - `load_orchestrator_config(system: str, **overrides) -> OrchestratorConfig | None` (P2a), on the
    pattern of `load_paraphrase_settings` (`config/settings.py:65-85`): defaults
    `{"policy": ORCHESTRATOR_POLICIES[system], "max_replans": 1, "max_reasks": 1}` <
    `FINAGENT_ORCHESTRATOR_MAX_REPLANS` (an integer after `strip()`, else `ValueError` naming the
    variable) < `overrides`, then `OrchestratorConfig(**values)`. For an unorchestrated system it
    returns `None` without reading the variable, and any override is a `ValueError`. An unknown
    system is a `ValueError`. An override of `policy` that is not the system's own is a
    `ValueError`.
  - `recorded_orchestrator_config(manifest: Mapping) -> OrchestratorConfig | None`, in the style of
    `recorded_paraphrase_settings`: `system` must be one of the four, else `ValueError`; the
    `orchestrator` key must be present; for an unorchestrated system its value must be exactly
    `None`; for an adaptive one a mapping with exactly the three fields,
    `model_validate(dict(value), strict=True)`, and `policy` equal to `ORCHESTRATOR_POLICIES[system]`.
    Every failure is a `ValueError` naming the problem.
- Produces (`src/agent/experiment.py`):
  - `ADAPTIVE_SYSTEMS`, `ALL_SYSTEMS` (P3); `_ADAPTIVE` gains both adaptive systems with
    `{"max_plan_repairs": 1, "max_repairs": 3, "max_gather_rounds": 2}`; `experiment_config`
    accepts `ALL_SYSTEMS`.
  - No preset function for the orchestrator: the one resolved config comes from
    `load_orchestrator_config` and is propagated (P2a, Task 14).
- Produces (`src/agent/answer.py`): `"evidence_omitted": "Phép tính sửa lại đã bỏ sót số liệu mà lần tính trước cần."`,
  `"orchestrator_invalid": "Bộ điều phối trả về lựa chọn không hợp lệ."`.

- [ ] **Step 1: Write the failing tests** (`tests/test_orchestrator_config.py`):

```python
def test_unorchestrated_systems_require_explicit_null(self):
    for bad in (MISSING, {}, False, {"policy": "llm", "max_replans": 1, "max_reasks": 1}):
        with self.assertRaises(ValueError): recorded_orchestrator_config(manifest("advanced_rag", bad))
    self.assertIsNone(recorded_orchestrator_config(manifest("agentic_rag", None)))

def test_adaptive_block_is_strict(self):
    for bad in (drop("max_reasks"), extra(x=1), dict(GOOD, max_replans=True),
                dict(GOOD, max_replans=1.0), dict(GOOD, max_replans=-1), dict(GOOD, max_reasks=2)):
        with self.assertRaises(ValueError): recorded_orchestrator_config(manifest("fixed_adaptive_rag", bad))

def test_policy_must_be_the_systems_own(self):  # swapped or unknown
def test_missing_or_unknown_system_is_refused(self):
def test_reader_accepts_non_default_max_replans(self):            # F1
    for value in (0, 2):
        self.assertEqual(recorded_orchestrator_config(manifest("fixed_adaptive_rag",
                         dict(GOOD, max_replans=value))).max_replans, value)

def test_loader_defaults_environment_and_overrides(self):         # F1, planner-loader pattern
    self.assertEqual(load_orchestrator_config("dynamic_agentic_rag"),
                     OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1))
    for text, value in (("0", 0), (" 2 ", 2)):
        with mock.patch.dict(os.environ, {"FINAGENT_ORCHESTRATOR_MAX_REPLANS": text}):
            self.assertEqual(load_orchestrator_config("fixed_adaptive_rag").max_replans, value)
    for text in ("1.5", "true", "-1", ""):
        with mock.patch.dict(os.environ, {"FINAGENT_ORCHESTRATOR_MAX_REPLANS": text}), \
                self.assertRaises(ValueError):
            load_orchestrator_config("fixed_adaptive_rag")
    self.assertEqual(load_orchestrator_config("fixed_adaptive_rag", max_replans=2).max_replans, 2)

def test_unorchestrated_systems_resolve_to_none_and_refuse_overrides(self):
    with mock.patch.dict(os.environ, {"FINAGENT_ORCHESTRATOR_MAX_REPLANS": "2"}):
        self.assertIsNone(load_orchestrator_config("advanced_rag"))
    with self.assertRaises(ValueError):
        load_orchestrator_config("agentic_rag", max_replans=2)
def test_fixed_and_dynamic_configs_differ_only_in_policy(self):          # §11.7, loader defaults
def test_adaptive_agent_configs_equal_agentic_rag_and_differ_from_advanced_in_adaptive_fields(self):
def test_new_refusal_codes_have_texts(self):
```

- [ ] **Step 2: Run** `tests.test_orchestrator_config`, `tests.test_agent_experiment`. Expected:
  FAIL on the new tests; existing tests pass, `SYSTEMS` pin at `:138` untouched.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** both, goldens, full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(config): orchestrator config, adaptive presets and refusal codes`.

---

### Task 10: Orchestrator core: legality, budgets, progress, decision log, Fixed policy, O1

**Files:**
- Create: `src/agent/orchestrator.py`
- Create: `src/agent/policy.py`
- Test: `tests/test_agent_orchestrator.py`

**Interfaces:**
- Consumes: Task 9 `OrchestratorConfig`; `AgentConfig`; Task 5 `Key`.
- Produces (`orchestrator.py`):
  - `FORKS = ("F0", "F1", "F2", "F3", "F4", "F5", "F6")`;
    `ACTIONS = ("repair_plan", "replan", "gather", "locate", "solve", "repair", "refuse")`.
  - `REFUSALS = {"F0": "plan_invalid", "F1": "metric_unmapped", "F2": "facts_missing", "F3": "data_not_gathered", "F4": "gates_failed", "F5": "facts_missing", "F6": "evidence_omitted"}`.
  - `@dataclass class Budget: plan_repairs: int; replans: int; solves: int; gathers: int`,
    `Budget.initial(config: AgentConfig, orchestrator: OrchestratorConfig) -> Budget`
    (`max_plan_repairs`, `max_replans`, `1 + max_repairs`, `max_gather_rounds`),
    `spend(action: str) -> None` (`repair_plan` −1 plan_repairs; `replan` −1 replans; `solve` and
    `repair` and every automatic first attempt −1 solves; `gather` −1 gathers; raises if negative),
    `used() -> dict[str, int]` (`plan_repairs`, `replans`, `solves`, `gathers` spent so far; P7).
  - `legal_actions(fork, budget, *, gather_needs: bool, locate_open: bool, failure_observed: bool) -> tuple[str, ...]`:
    the §5.2 table in `ACTIONS` order, `refuse` last; `replan` needs `replans ≥ 1`, `solves ≥ 1`
    and `failure_observed`; `repair` and `solve` need `solves ≥ 1`; `gather` needs `gathers ≥ 1`
    and `gather_needs`; `locate` only at F2 with `locate_open` (demand > remaining cap ≥ 1 and no
    `locate` yet for this version).
  - `plan_fingerprint(plan: QueryPlan) -> str`: SHA-256 of canonical JSON of
    `plan.model_dump(mode="json")` after renaming subquery ids by position to `s0, s1, …`,
    `relationships[*].subquery_ids` included.
  - `code_key(fingerprint, active: frozenset[Key], draft: SolutionDraft) -> tuple`:
    `(fingerprint, tuple(sorted(active)), ast.dump(ast.parse(code)) or the raw code when it does not parse, (claimed_value, claimed_unit), tuple(needs))`.
  - `@dataclass(frozen=True) class Decision` with the P6 fields and `to_record() -> dict`.
  - `fork_bound(config, orchestrator) -> int`: `Q_p + 2·Q_r + Q_s + Q_g + 2` (11 for the loader
    defaults; 9 with `max_replans` 0; 13 with 2).
- Produces (`policy.py`):
  - `@dataclass(frozen=True) class Choice: action: str; targets: tuple[Key, ...] | None = None`.
  - `class Policy(Protocol): decider: str; def choose(self, fork: str, legal: tuple[str, ...], observation: dict, eligible: tuple[Key, ...]) -> Choice: ...`.
  - `PREFERENCE = {"F0": ("repair_plan", "refuse"), "F1": ("refuse",), "F2": ("locate", "solve", "refuse"), "F3": ("gather", "repair", "refuse"), "F4": ("repair", "refuse"), "F5": ("refuse",), "F6": ("repair", "refuse")}`.
  - `default_choice(fork, legal, eligible) -> Choice`: first legal action of `PREFERENCE[fork]`;
    `locate` targets all `eligible`.
  - `class FixedPolicy`: `decider = "python_default"`, `choose` = `default_choice`.
  - `observation(...) -> dict` with exactly the §4.3 fields: `question`, `plans`, `subqueries`,
    `unmet`, `locator` (`targets` with `index`, key fields and `invocations`; `demand`;
    `remaining`), `attempts` (`number`, `outcome`, `gate_codes`, `named_metrics`, `metrics_used`,
    `invalid`, `ungathered`, `unauthorized`, `repeated`), `g1_dropped`, `fork`, `legal`,
    `budgets` (`used` and `left` per quota). Never values, row labels, candidates, raw text, gate
    messages, code or claims.
  - `render(observation: dict) -> str` (canonical JSON) and `digest(observation) -> str` (SHA-256).

- [ ] **Step 1: Write the failing tests.**

```python
def test_refuse_is_always_legal_and_last(self):
def test_replan_illegal_when_no_solver_quota_left(self):            # §11.7
def test_max_replans_zero_and_two_set_the_replan_budget(self):      # F1: 0 → never legal; 2 → legal twice
def test_fork_bound_follows_max_replans(self):                      # 0 → 9, 2 → 13
def test_locate_legal_only_once_per_version_and_with_cap(self):
def test_fixed_policy_follows_the_preference_table(self):           # §9.2, every fork
def test_fixed_policy_never_replans(self):
def test_fingerprint_ignores_subquery_ids_but_keeps_order_and_relationships(self):
def test_code_key_changes_with_new_active_keys(self):               # same code, new evidence is progress
def test_fork_bound_for_presets_is_eleven(self):
def test_observation_never_contains_values_labels_code_or_messages(self):
    text = render(obs)
    for secret in ("1.950.254", "Chi phí lãi vay", "def solution", "agreement:", "-1950.25"):
        self.assertNotIn(secret, text)
def test_digest_is_stable_across_hash_seeds(self):
```

- [ ] **Step 2: Run** `-m unittest tests.test_agent_orchestrator`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** it and the full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): orchestrator legality, budgets, progress and Fixed policy`.

---

### Task 11: `AdaptiveAgent` with the Fixed policy

**Objective.** Drive the shared stages through forks F0–F6 (§5) with the Fixed policy, keeping
Advanced byte-identical up to the end of attempt 1 except for locator deferral (§5.2, §9.4).

**Files:**
- Create: `src/agent/adaptive.py`
- Modify: `src/agent/types.py` (`AgentRun`: `orchestration: Mapping[str, object] | None = None`, last field)
- Modify: `src/agent/agent.py:103-119` (extract the unmapped-detail lines into a module function
  `_unmapped_lines(plan, mappings, templates) -> list[str]`; no behaviour change)
- Modify: `tests/golden_harness.py` (an adaptive `build` for `run_scenario`, using
  `FIXTURE_ORCHESTRATOR`)
- Test: `tests/test_agent_adaptive.py`

**Interfaces:**
- Consumes: Tasks 3–10.
- Produces:
  - `class AdaptiveAgent(ReasoningAgent)`:
    `__init__(paraphraser, tree, templates, extractor_factory, llm, config, orchestrator: OrchestratorConfig, *, semantic, policy: Policy, retrieval_calls: Callable[[], int] | None = None)`;
    `ValueError` if `policy.decider` does not match `orchestrator.policy`.
    `run(question, qa_history=(), on_event=None) -> AgentRun` = `super().run(...)` with
    `orchestration` set (P7). It overrides `_answer` only.
  - In `tests/golden_harness.py`: `FIXTURE_ORCHESTRATOR: dict[str, OrchestratorConfig]`, literal
    objects `{"fixed_adaptive_rag": OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1), "dynamic_agentic_rag": OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1)}`
    (no environment read). The adaptive `build` passes `FIXTURE_ORCHESTRATOR[system]` to
    `AdaptiveAgent`. The `advanced_rag` and `agentic_rag` paths of `run_scenario` are unchanged.
- Algorithm (the part signatures do not determine):

```text
plan ← paraphrase; F0 while invalid (repair_plan spends Q_p; refuse → plan_invalid)
unavailable → error llm_unavailable; needs_clarification → clarify; _missing_fields → plan_invalid
first ← accepted_context(plan); C_q⁰, Obligations from first
activate(plan):                        # version v
    map; unmapped → F1 (Fixed: refuse metric_unmapped with _unmapped_lines)
    A ← authorized_keys; active ← ∅; gatherer.gather(subquery needs)   # deferred locator
    activate initial need keys that lie in A; record initial boundary if first accepted plan
    if demand(eligible) ≤ locator_remaining: locate(eligible)          # no fork
    F2 if demand > remaining or an initial need is unsatisfiable; else first attempt
attempt (spends Q_s): draft_solution over facts_for(active) → precheck → execute
    malformed / blocking / failure / no_claim / gates_failed → F4
    data_failure → classify; rerun → activate, execute the same draft again (no Q_s), classify again
    passed → G1 if it applies; dropped → F6; else finalize
gather: gatherer.gather(classification.ungathered); locate new eligible targets under the cap;
    activate every key of those needs; execute the same draft again (no Q_s)
replan (spends Q_r): paraphrase(feedback=P10) → reject if not valid (P9), missing fields,
    dropped_inherited, duplicate fingerprint (no_progress) or unmapped; else supersede and activate
terminal (finalize, refuse, clarify, unavailable, error): gatherer.discard_deferred() in finally
```

  Raw `Attempt` fields use `data_failure_fields` (shared computation). Refusal details reuse the
  legacy helpers: `leaf_detail` for F5, `need_detail` for F3, attempt problems for F4.

- [ ] **Step 1: Write the failing tests** (scripted, in-memory store):

```python
def test_advanced_prefix_identical_until_attempt_one(self):         # goldens without NotFound+docs
    self.assertEqual(fixed["calls"][:n], advanced["calls"][:n])
def test_f2_cap_four_two_targets_three_documents(self):             # §11.8, Fixed locates t1 d1–3, t2 d1
def test_fixed_f2_matches_inline_invocations_outcomes_and_retrieval(self):
def test_deferred_key_of_superseded_plan_is_not_eligible(self):     # not active, or outside the new A
def test_replan_activates_cached_keys_without_extraction(self):     # no Q_g, retrieval or locator
def test_key_outside_new_a_is_not_activated_and_reported(self):
def test_activation_rerun_uses_no_llm_call_and_no_quota(self):
def test_recoverable_gather_reruns_same_draft_and_passes(self):     # F3 → gather → pass
def test_conservative_gather_becomes_unmet(self):                   # F3 → gather → F5
def test_unauthorized_only_failure_repairs_then_refuses_gates_failed(self):
def test_repair_redeclaring_unauthorized_need_is_still_f4(self):
def test_raw_attempt_ungathered_lists_unauthorized_need(self):      # observation lists it as unauthorized
def test_unusable_replan_candidates_are_rejected(self):             # Review Focus 2
def test_duplicate_plan_gives_no_progress_and_consumes_q_r(self):   # §11.7
def test_rejected_replan_consumes_q_r_not_q_s(self):
def test_first_attempt_after_accepted_replan_consumes_q_s(self):
def test_replan_dropping_stated_ticker_is_rejected_by_validator(self):   # §11.6 last row
def test_replan_dropping_inherited_value_is_rejected(self):              # §11.8 last row
def test_g1_blocks_finalize_then_fixed_repairs_then_refuses_evidence_omitted(self):
def test_sandbox_timeout_goes_to_f4(self):
def test_locator_errors_are_cached_not_retried(self):
def test_llm_unavailable_ends_with_error(self):
def test_snapshots_discarded_in_every_terminal_state(self):         # finalize, refuse, clarify, unavailable, error
def test_quota_exhaustion_refuses_with_python_code(self):
def test_initial_boundary_counts_only_the_first_accepted_initial_gather(self):
def test_used_counts_gather_actions_not_initial_gathers_of_accepted_plans(self):   # F2: replan accepted, one gather → used["gathers"] == 1
def test_rerun_keeps_the_attempt_number_and_spends_no_solve(self):                 # F2: used["solves"] unchanged
```

- [ ] **Step 2: Run** `-m unittest tests.test_agent_adaptive`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** it, `tests.test_agent_agent`, goldens, full suite. Expected: PASS; Advanced
  and legacy goldens unchanged.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): adaptive agent with the Fixed default policy`.

---

### Task 12: Dynamic LLM policy and the isolation contract (§5.5, §11.4)

**Files:**
- Modify: `src/agent/policy.py` (add the LLM policy)
- Test: `tests/test_agent_policy.py` (create), `tests/test_agent_isolation.py` (create)

**Interfaces:**
- Produces:
  - `class OrchestratorDecision(BaseModel)`, `ConfigDict(extra="forbid")`: `action: StrictStr`,
    `targets: list[StrictInt] = []` (F3). Lax `int` would turn `True`, `1.0` and `"1"` into `1`
    when LangChain validates the tool-call arguments; strict fields make pydantic raise
    `ValidationError`, which `openai_llm` maps to `LlmMalformedOutput` (`llm.py:18-23, 70-72`),
    so the reply takes the invalid-output path (re-ask, then `orchestrator_invalid`). Range,
    duplicate, `targets`-only-for-`locate` and legality checks stay in `LlmPolicy`; strictness
    replaces none of them.
  - `decision_prompt(observation: dict, notice: str | None) -> str`: a fixed instruction text, the
    legal actions, then `render(observation)` between `<observation>` and `</observation>` (P12),
    then the notice when re-asking.
  - `class LlmPolicy`: `decider = "llm"`, `__init__(llm, max_reasks: int)`. `choose` makes one
    `OrchestratorDecision` call; a reply is valid only if `action` is exactly one of `legal`, and
    `targets` is non-empty, duplicate-free and in range for `locate`, empty otherwise.
    `LlmMalformedOutput` counts as invalid. One re-ask with a Python-built notice; a second invalid
    reply raises `OrchestratorInvalid`, which the agent turns into `refuse(orchestrator_invalid)`.
    The default action is never substituted. It records `call` and `valid` for the decision log.
- Test fixture: `ToolCallClient` (in `tests/test_agent_policy.py`) feeds scripted tool-call
  arguments through LangChain's real `PydanticToolsParser`; no network, no model.
- Test fixture: `FixedEchoLlm` routes `OrchestratorDecision` prompts to `default_choice` over the
  observation parsed from the prompt markers, and other schemas to the scripted replies; usage is
  reported through `_UsageStub`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_near_miss_replies_are_invalid_not_coerced(self):                # Review Focus 1
    for reply in (decision(" Gather"), decision("GATHER"), decision("locate", [9]),
                  decision("locate", [0, 0]), decision("repair", [0])):
        ...  # first invalid → re-ask; second invalid → orchestrator_invalid
def test_non_integer_targets_fail_in_the_real_parser(self):             # F3
    # ToolCallClient.with_structured_output(schema, method) returns
    #   RunnableLambda(lambda _: AIMessage(content="", tool_calls=[call(args)]))
    #   | PydanticToolsParser(tools=[schema], first_tool_only=True)
    # the parser ChatOpenAI uses for method="function_calling"; openai_llm(client=...) wraps it.
    for targets in ([True], [1.0], ["1"], [0, False]):
        llm = openai_llm(client=ToolCallClient({"action": "locate", "targets": targets}))
        with self.assertRaises(LlmMalformedOutput):
            llm("p", OrchestratorDecision)
    ok = openai_llm(client=ToolCallClient({"action": "locate", "targets": [0]}))("p", OrchestratorDecision)
    self.assertEqual(ok.targets, [0])
def test_non_integer_targets_are_reasked_then_refused(self):           # F3, policy level
    # first reply raises LlmMalformedOutput (from the parser above), second valid → chosen;
    # two malformed replies → orchestrator_invalid; the default action is never substituted
def test_strict_targets_still_pass_range_and_legality_checks(self):    # [5] with 2 targets, or "solve" not legal → invalid
def test_two_invalid_outputs_refuse_orchestrator_invalid(self):          # §11.7
def test_single_action_fork_makes_no_decision_call(self):
def test_llm_unavailable_in_decision_is_error(self):

class IsolationTest(unittest.TestCase):                                  # §11.4
    def test_fixed_and_scripted_dynamic_differ_only_where_permitted(self):
        for name in ADAPTIVE_SCENARIOS + list(SCENARIOS):
            fixed, dyn = run_scenario("fixed_adaptive_rag", name), run_scenario("dynamic_agentic_rag", name)
            self.assertEqual(strip_permitted(fixed), strip_permitted(dyn))
            self.assertEqual(dyn["record"]["telemetry"]["llm_calls"],
                             fixed["record"]["telemetry"]["llm_calls"] + decision_calls(dyn))
            self.assertEqual(non_orchestrator_calls(fixed), non_orchestrator_calls(dyn))
    def test_unauthorized_scenarios_classify_identically(self):           # §11.8
```

  `strip_permitted` removes exactly the §11.4 permitted fields (`system`, `orchestrator.policy`,
  each decision's `decider`, `call`, `valid`, the orchestrator-schema rows of
  `llm_calls_by_stage`, `tokens` and `tokens_by_stage`, `telemetry.llm_calls`,
  `telemetry.seconds`) and nothing else.

- [ ] **Step 2: Run** both suites. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** both, full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(agent): LLM orchestrator policy with one re-ask`.

---

### Task 13: Factory, runner records and the per-call usage sidecar

**Files:**
- Modify: `src/agent/factory.py:43-80` (`build_agent`)
- Modify: `src/agent/experiment.py:63-90` (`StageCounter`), `:215-257` (`run_record`), `:445-493` (`ExperimentRunner`)
- Modify: `scripts/run_experiment.py:248-264` (usage sidecar writing), `:215-240` (resume of the sidecar)
- Modify: `tests/test_agent_experiment.py:1032-1048` (`FakeRunner`: add the class attribute `last_calls = []`; nothing else, F4)
- Modify: `tests/golden_harness.py` (`run_scenario`: for `ADAPTIVE_SYSTEMS` only, pass the same
  `FIXTURE_ORCHESTRATOR[system]` object given to `AdaptiveAgent` to
  `ExperimentRunner(orchestrator=…)`; the `advanced_rag` and `agentic_rag` runner construction,
  the stored goldens and every assertion of `tests/test_regression_goldens.py` unchanged)
- Test: `tests/test_agent_factory.py`, `tests/test_agent_experiment.py` (new tests only, apart from the `FakeRunner` line)

**Interfaces:**
- Consumes: Task 11 `AdaptiveAgent`, `AgentRun.orchestration` with `used` (P7); Task 12 `LlmPolicy`.
- Produces:
  - `build_agent(..., orchestrator: OrchestratorConfig | None = None, retrieval_calls: Callable[[], int] | None = None)`:
    an `AdaptiveAgent` with `FixedPolicy()` or `LlmPolicy(llm, orchestrator.max_reasks)` when
    `orchestrator` is given, built with **that** object (its `max_replans` sets `Q_r`); otherwise
    the unchanged `ReasoningAgent` path.
  - `StageCounter.call_log: list[dict]`, one entry per call: `schema`, `input_tokens`,
    `output_tokens`, `complete` (P14).
  - `ExperimentRunner(..., orchestrator: OrchestratorConfig | None = None)`; `record["orchestrator"]`
    = `orchestrator.model_dump()` for adaptive runners in both the run and the error path;
    `last_calls: list[dict]`, always set by `run`, holds this question's rows.
    Revision 4 (A1): for adaptive runners (`orchestrator` given), `record["telemetry"]["locator_calls"]`
    = the agent's `locator_calls` read after `run` returns or raises, in both paths; a missing,
    null, boolean or negative value raises (no zero substituted). Unorchestrated records are unchanged.
  - `run_record`: when `run.orchestration is not None`, adds `orchestration` and applies P8a to
    `telemetry.solver_gather_rounds`, `calculation.attempts` and `verification.attempts`;
    otherwise every line of `experiment.py:224-252` is unchanged.
  - `run_experiment.py` reads `runner.last_calls` (required, no fallback) and writes
    `<out>.calls.jsonl` rows `{"id": question_id, "index": n, **row}` before the record line,
    flushing both; at resume it rewrites the calls file through a temp file and `os.replace`,
    keeping only ids of complete records. Systems and manifest are unchanged in this task.
- `open_runner` and `run_manifest` are not touched here; orchestrator propagation is Task 14.

- [ ] **Step 1: Write the failing tests.**

```python
def test_advanced_and_legacy_records_have_no_orchestrator_keys(self):
def test_advanced_and_legacy_telemetry_serialization_unchanged(self):            # F2: goldens + :443-457 kept
def test_adaptive_records_carry_the_block_and_orchestration(self):
def test_error_record_of_adaptive_runner_carries_the_block(self):
def test_harness_adaptive_record_block_is_the_agents_config(self):               # M2
    for system in ADAPTIVE_SYSTEMS:
        rec = run_scenario(system, "lookup")["record"]
        self.assertEqual(rec["orchestrator"], FIXTURE_ORCHESTRATOR[system].model_dump())
    self.assertNotIn("orchestrator", run_scenario("advanced_rag", "lookup")["record"])
def test_build_agent_uses_the_given_max_replans(self):                            # F1: 0 and 2 reach Budget
def test_adaptive_gather_rounds_come_from_gather_actions(self):                   # F2
    # accepted replan: plan 1 initial gather, replan, plan 2 initial gather, one gather action
    self.assertEqual(rec["telemetry"]["solver_gather_rounds"], 1)
def test_adaptive_attempts_count_distinct_draft_numbers(self):                    # F2
    # attempt 1 fails ungathered → gather → same draft re-runs (still number 1) → repair → 2 passes
    self.assertEqual(rec["calculation"]["attempts"], 2)
    self.assertEqual([a["number"] for a in rec["verification"]["attempts"]], [1, 2])
    self.assertEqual(rec["verification"]["attempts"][0]["outcome"], last_outcome_of_draft_1)
def test_every_llm_call_is_attributed_to_a_stage_including_orchestrator(self):   # §11.7
def test_usage_rows_sum_to_record_totals_for_every_arm(self):                     # §11.7
def test_resume_drops_usage_rows_of_unfinished_questions(self):                  # Review Focus 4
def test_run_experiment_writes_one_usage_row_per_call(self):                     # FakeRunner subclass with rows
# Revision 4 (A1): telemetry.locator_calls
def test_locator_calls_count_found_and_providerless_invocations(self):           # success; no provider call
def test_locator_calls_survive_failed_and_raised_invocations(self):              # failed call; error record
def test_locator_calls_are_zero_when_location_is_disabled(self):
def test_locator_calls_reset_per_question(self):
def test_missing_or_invalid_adaptive_counter_raises(self):                       # None, bool, negative, absent
def test_advanced_and_legacy_records_have_no_locator_calls(self):
# tests/test_agent_isolation.py: Kept delegates locator_calls; Fixed and Dynamic records stay equal (not stripped)
```

- [ ] **Step 2: Run** `tests.test_agent_factory`, `tests.test_agent_experiment`. Expected: FAIL on
  the new tests only; the existing script tests pass with the `FakeRunner` extension and fail
  without it (`AttributeError: last_calls`), which shows the attribute is required.
- [ ] **Step 3: Implement.** `MANIFEST_VERSION` stays 3 in this task.
- [ ] **Step 4: Run** both, goldens, full suite. Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(experiment): adaptive runners, records and per-call usage`.

---

### Task 14: Manifest version 4 (atomic)

**Files:**
- Modify: `src/agent/experiment.py:258-269` (`MANIFEST_VERSION`, next to `_planner_settings`), `:319-367` (`run_manifest`), `:382-440` (`_bind_to_manifest`), `:510-560` (`open_runner`)
- Modify: `scripts/run_experiment.py:49-60` (imports), `:145` (`--system` choices), `:205-212` (resolve once), `:248-251` (`open_runner` call)
- Modify: `scripts/score_experiment.py:63` (import), `:332-345` (`SUPPORTED_MANIFEST_VERSIONS`, `RunIdentity.orchestrator`), `:358-418` (`_manifest_identity`, `_sidecar`), `:467-494` (`check_comparability`)
- Modify: `tests/test_agent_experiment.py:377-388, 741` and the audited current-version builders
- Modify: `tests/test_score_experiment.py:608` and the audited current-version builders
- Modify: `tests/test_regression_goldens.py` (manifest comparison expects the v4 delta)
- Test: `tests/test_manifest_v4.py` (create)

**Interfaces:**
- Consumes: Task 9 `load_orchestrator_config`, `recorded_orchestrator_config`; Task 13
  `build_agent(orchestrator=…, retrieval_calls=…)`, `ExperimentRunner(orchestrator=…)`.
- Produces (orchestrator propagation, P2a, F1; the planner pattern of `_planner_settings`,
  `run_manifest(paraphrase_settings=…)` and `_bind_to_manifest(settings=…)`):
  - `_orchestrator_settings(system: str, given: OrchestratorConfig | None) -> OrchestratorConfig | None`:
    `given` when not `None` (it must be an `OrchestratorConfig` whose policy is the system's, and
    `None` is the only value for an unorchestrated system, else `ValueError`), otherwise
    `load_orchestrator_config(system)`.
  - `run_manifest(..., orchestrator: OrchestratorConfig | None = None)`: records
    `"orchestrator": None` or `_orchestrator_settings(system, orchestrator).model_dump()`.
  - `_bind_to_manifest(..., orchestrator: OrchestratorConfig | None = None)` returns
    `(planner settings, manifest id, temperature, seed, orchestrator config)`; `open_runner` is its
    only caller (no test calls it directly). After the version
    check and before the equality loop it reads `recorded_orchestrator_config(manifest)`; a given
    `orchestrator` must equal the recorded block as canonical JSON and be an `OrchestratorConfig`,
    else `ValueError`. The recorded config is what the runner uses; the environment is not read.
  - `open_runner(..., orchestrator: OrchestratorConfig | None = None)`: bound → the config
    `_bind_to_manifest` returns; standalone → `_orchestrator_settings(system, orchestrator)`. That
    one object is passed to `build(..., orchestrator=config, retrieval_calls=lambda: retrieval.calls)`
    and to `ExperimentRunner(orchestrator=config)`. Both keywords go to `build` **only** for
    `ADAPTIVE_SYSTEMS`; the existing fake `build` callables (`tests/test_agent_experiment.py:396`)
    accept neither.
  - `run_experiment.py`: `--system` choices `ALL_SYSTEMS`; right after `load_paraphrase_settings()`
    it resolves `orchestrator = load_orchestrator_config(args.system)` once (a `ValueError` becomes
    `parser.error` naming `FINAGENT_ORCHESTRATOR_*`) and passes the same object to `run_manifest`
    and `open_runner`.
- Produces (version 4): `MANIFEST_VERSION = 4`; scorer `SUPPORTED_MANIFEST_VERSIONS = (1, 2, 3, 4)`, the reader runs for version 4 next to the
  planner check and before the id, fingerprint and identity checks, and `_manifest_identity` adds
  `orchestrator` for version 4 (an Advanced record without the field compares equal to `null`);
  `check_comparability` takes the common version once and applies the planner rule when
  `version is not None and version >= PLANNER_MANIFEST_VERSION`; two adaptive identities must have
  blocks equal except `policy`.

- [ ] **Step 1: Write the failing tests** (`tests/test_manifest_v4.py`), one per §11.9 manifest row:

```python
def test_each_arm_v4_run_with_valid_block_is_accepted(self):
def test_v4_manifest_without_orchestrator_key_is_refused(self):
def test_v4_record_contradicting_its_manifest_block_is_refused(self):
def test_advanced_v4_null_block_and_records_without_field_accepted(self):
def test_versions_5_string_4_and_true_are_unsupported(self):
def test_two_unmanifested_runs_compare_exploratory_without_type_error(self):
def test_present_sidecar_with_null_or_float_version_is_refused(self):
def test_v3_with_v4_is_refused(self):
def test_two_v4_runs_with_different_planner_settings_refused(self):
def test_two_official_v4_runs_with_equal_planner_compared(self):
def test_fixed_dynamic_blocks_differing_in_q_r_refused(self):
def test_fixed_dynamic_blocks_differing_only_in_policy_compared(self):
def test_runner_bound_to_other_block_raises(self):                # covered for max_replans below
def test_unorchestrated_v4_block_missing_empty_false_or_mapping_refused(self):
def test_adaptive_block_schema_errors_refused_before_equality(self):
def test_swapped_policy_refused(self):
def test_missing_or_unknown_system_refused(self):
def test_v3_manifest_with_orchestrator_key_scored_as_today(self):
def test_binding_with_schema_invalid_block_raises_before_equality(self):
def test_fixed_and_dynamic_manifests_differ_only_in_system_policy_and_id(self):   # §11.4
def test_resuming_a_v3_run_is_refused(self):                       # existing check, run_experiment.py:223-227
def test_changed_fingerprint_changes_manifest_id(self):            # :749 kept
# F1: one resolved config, end to end
def test_non_default_max_replans_propagate_end_to_end(self):
    for value in (0, 2):
        with mock.patch.dict(os.environ, {"FINAGENT_ORCHESTRATOR_MAX_REPLANS": str(value)}):
            main(argv("fixed_adaptive_rag"))                        # FakeRunner records open_runner kwargs
        self.assertEqual(sidecar()["orchestrator"]["max_replans"], value)
        self.assertEqual(opener.call_args.kwargs["orchestrator"].max_replans, value)
def test_bound_runner_uses_the_recorded_block_not_the_environment(self):
    # manifest records max_replans 2; environment says 0 → build gets 2, ExperimentRunner gets 2
def test_bound_runner_with_a_different_given_block_raises(self):    # recorded 2, given 0 → ValueError
def test_given_block_of_other_policy_or_type_raises(self):          # dict instead of OrchestratorConfig; Dynamic block for Fixed
def test_manifest_id_changes_with_max_replans(self):               # 0, 1, 2 → three ids
def test_resume_with_a_changed_max_replans_is_refused(self):        # _manifest_differences names "orchestrator"
def test_scorer_refuses_fixed_dynamic_pair_with_max_replans_0_and_2(self):
def test_unorchestrated_systems_ignore_the_variable_and_record_null(self):
def test_invalid_variable_is_a_parser_error(self):                  # "1.5" → exit 2, names FINAGENT_ORCHESTRATOR_MAX_REPLANS
```

- [ ] **Step 2: Run** the new suite. Expected: FAIL.
- [ ] **Step 3: Implement** the source changes.
- [ ] **Step 4: Audit the migration.** Run the full suite; list every failing existing test. Each
  must fall under the "Intentional behaviour changes" rows of this plan (current-version pins and
  builders only). Update exactly those; v1–v3 fixtures, `:602-611` except `:608`, `:613-669`,
  `:544`, `:1233` stay unchanged. Any other failure is a stop condition. Record the list in the
  completion report.
- [ ] **Step 5: Run** focused suites, goldens (manifest: v4 delta only, R0), full suite. Expected: PASS.
- [ ] **Step 6: Commit** (if authorized): `feat(experiment): manifest version 4 with orchestrator provenance`.

---

### Task 15: Scorer extensions for version 4

**Files:**
- Modify: `scripts/score_experiment.py:207-241` (`_citations`, `_retrieval`), `:244-293` (`score_record`), `:526-596` (`summarize`), `:655-670` (next to `paired`), `main`, `markdown`
- Test: `tests/test_score_experiment.py` (new tests only)

**Interfaces:**
- Produces:
  - `score_record(gold, record, corpus=None, *, version: int | None = None)`: version 4 applies
    the §10.5 matrix's last column; any other value keeps today's rules.
  - For version 4 rows: `initial_recall@K`, `initial_precision@K` computed by `_retrieval` over
    `record["retrieval"][:b]` where `b = record["orchestration"]["initial_retrieval_calls"]`, the
    whole log when the record has no `orchestration`, and `None` when `b` is null. `b` must be an
    `int` (not `bool`) with `0 ≤ b ≤ len(retrieval)`, else `SystemExit` naming the record id.
    Revision 5 (A2): "no `orchestration`" means the key is absent (Advanced, legacy). An
    `orchestration` that is present and null (an adaptive error record that failed before its
    question state existed, P7) is unavailable: both initial metrics are `None` and leave their
    denominators, never the whole log. A present value that is neither null nor a P7 mapping is a
    `SystemExit` naming the record id. No consumer reads a null `orchestration` as zero decisions,
    re-asks or `used` budget; it is counted as unavailable.
  - `summarize(rows, *, version: int | None = None)`: version 4 adds the initial-retrieval means and
    `available_rows: {metric: count}` for `doc_hit`, `doc_recall`, `faithful`, `citation_correct`,
    `citation_page_precision`, each `recall@K`, `precision@K` and initial metric.
  - `paired_bootstrap(rows_a, rows_b, *, seed: int, resamples: int) -> dict` (P16), over common
    answerable ids, `random.Random(seed)`. `main` adds `--bootstrap-seed`, `--bootstrap-resamples`
    and writes `paired_bootstrap` next to `paired` for version-4 comparisons only.

- [ ] **Step 1: Write the failing tests**, one per §11.9 scoring row:

```python
def test_bootstrap_is_deterministic_and_centred_on_the_accuracy_difference(self):
def test_bootstrap_without_discordant_pairs_is_zero_width_at_zero(self):
def test_bootstrap_uses_answerable_common_questions_only(self):
def test_advanced_initial_equals_cumulative(self):
def test_adaptive_initial_uses_the_marked_prefix(self):
def test_bad_initial_boundary_is_refused(self):                        # Review Focus 5
def test_null_orchestration_makes_initial_metrics_unavailable(self):   # Revision 5 (A2)
def test_new_systems_and_reason_codes_are_listed(self):                # evidence_omitted, orchestrator_invalid
def test_without_db_doc_metrics_computed_db_metrics_null(self):
def test_v4_empty_gold_documents(self):                                # doc_* and citation_correct None; page precision computed
def test_v4_gold_pages_without_groups(self):                           # recall None; precisions computed
def test_v4_group_resolving_to_no_page(self):                          # recall None; precisions computed
def test_v4_no_gold_page(self):                                        # both precisions None
def test_unavailable_values_leave_denominators_and_are_counted(self):
def test_historical_runs_score_as_today(self):                         # Task 1 scorer goldens
def test_v4_citation_outside_gold_documents_is_wrong(self):
def test_paired_output_is_unchanged(self):                             # :208-213 kept
```

- [ ] **Step 2: Run** `-m unittest tests.test_score_experiment`. Expected: FAIL on the new tests.
- [ ] **Step 3: Implement.** Scoring rules of versions 1–3 untouched.
- [ ] **Step 4: Run** it, `tests.test_regression_goldens` (historical scorer goldens), full suite.
  Expected: PASS.
- [ ] **Step 5: Commit** (if authorized): `feat(scorer): bootstrap interval, initial retrieval and v4 availability`.

---

### Task 16: Cross-arm contracts, integration and final verification

**Files:**
- Test: `tests/test_agent_arms.py` (create)

**Interfaces:**
- Consumes: every earlier task; `tests/golden_harness.py`.

- [ ] **Step 1: Write the tests.**

```python
class LegacyDifferencesTest(unittest.TestCase):                 # §11.5, one test per difference
    def test_execute_first_at_f3(self):
    def test_unauthorized_need_f4_where_legacy_gathers(self):
    def test_locator_deferral_order(self):
    def test_f6_g1(self):
    def test_new_reason_codes(self):
    def test_need_classification_differences(self):
    def test_system_and_orchestrator_block(self):
    def test_scenarios_without_any_difference_have_equal_behaviour(self):

class FairnessTest(unittest.TestCase):                          # §11.7
    def test_shared_stage_prompts_identical_up_to_first_adaptation(self):  # three arms, every scenario

class TerminationPropertyTest(unittest.TestCase):               # §8.2, §11.7
    def test_bounds_hold_under_random_policies(self):
        for seed in range(200):                                  # RandomPolicy(random.Random(seed))
            ...  # forks ≤ fork_bound; SolutionDraft calls ≤ 4; decision calls ≤ 2 × forks

class EndToEndTest(unittest.TestCase):                          # in process, no network
    def test_three_arms_run_score_and_compare(self):
        # agent → Gatherer → LeafExtractor(InMemoryReportStore) → ExperimentRunner → run file with
        # v4 manifest and calls sidecar → score_experiment.main for the three pairs
```

- [ ] **Step 2: Run** `-m unittest tests.test_agent_arms`. Expected: PASS (all behaviour exists).
  A failure is investigated as a defect of the owning task, never by weakening the test.
- [ ] **Step 3: Final verification** under environment E: full suite twice (`PYTHONHASHSEED=1`,
  `PYTHONHASHSEED=987`); `-m compileall -q src config`; `git diff --check`;
  `git diff 13c5ffd --stat`, and every changed path must be in this plan's union of **Files**
  blocks; goldens untouched since their recording (G-commit if Task 1 Step 7 established it, else
  G-hash against the Task 1 hash list; never against 13c5ffd).
- [ ] **Step 4: Report** per `AGENTS.md` §9: files, test counts, the Task 14 migration audit, and
  the checks not run.
- [ ] **Step 5: Commit** (if authorized): `test(agent): cross-arm, fairness and termination contracts`.

**Live checks (not acceptance; each needs its own human approval, `AGENTS.md` §5).** None runs in
this plan:
1. One non-gold question per arm with the real retriever and GPU, `--llm` replaced by a scripted
   client (no paid call).
2. A paid smoke run of a few non-gold questions per arm.
3. Official runs: after the protocol freeze, the held-out decision, sample size and repeated-run
   decisions (§10.2, §10.3, §13).

---

### Task 17: Scoring semantics 2 for gold schema v2 (R8-A2)

**Baseline [B-4].** B is the governance commit (A10). Its diff from `a18294b` is exactly the
spec and the plan, and their SHA-256 at B equal the approved amended texts. Every Task 17 diff is
taken against B.

**Files (closed allowlist):**
- Modify: `scripts/score_experiment.py`. The changes are limited to:
  - `GOLD_UNITS` (unchanged), plus a new `GOLD_UNITS_V2`;
  - `VERDICTS` (unchanged), plus a new `VERDICTS_V2`;
  - `load_gold`, `answer_in_gold_unit`, `score_record`, `summarize`, `by_question_type`,
    `by_review_status`, `consistency`, `paired`, `paired_bootstrap`, `paired_by_type`,
    `markdown`, `main`;
  - new helpers.
- Create: `tests/test_score_gold_v2.py`, with synthetic gold rows and records built in the test,
  and reuse (read-only import) of `tests/golden_harness.py` input builders. There are no fixture
  files and no ViFinQA content.
- No other file. Existing tests, goldens, fixtures and the harness are not edited. Needing any
  other file is a stop condition.

**Interfaces:**
- `load_gold(path) -> dict[str, dict]` is unchanged in signature. A new module function
  `gold_semantics(gold) -> Literal[1, 2]` derives the semantics from the loaded rows by the R8-A2
  selection rule [B-1].
  - **Semantics 1:** `load_gold` runs today's code and raises exactly what it raises today, in the
    same order. No new check applies.
  - **Semantics 2:** `load_gold` raises `ValueError` on mixed tags and on every v2 row-contract
    violation, including the numeric, comparison, tolerance and rounding checks [B-3]. It names
    the id and the rule. These checks reuse `_decimal` and the mode set of `matches`.
- `score_record(gold, record, corpus=None, *, version=None, semantics: int = 1)`. `semantics=1`
  runs today's code path unchanged. `semantics=2` adds:
  - the category-precedence verdicts [B-6];
  - the `year` and `not_evaluable` branches;
  - `GOLD_UNITS_V2`;
  - `relative_error=None` for year rows;
  - row keys `answer_type`, `evaluation`, `unsupported_reason`.

  `evaluation` is read from the gold row only.
- `summarize(rows, *, version=None, semantics=1)`. Semantics 2 uses the R8-A2 populations and adds
  `population`, `denominators` and `not_evaluable` in `verdicts`. Semantics 1 output is unchanged.
- `confirmatory_ids(gold) -> list[str]`: the AE ids, sorted by `str`. `population_sha256(ids)`:
  SHA-256 of `"\n".join(ids)` in UTF-8.
- `paired(rows_a, rows_b, *, population=None)`, and likewise `paired_by_type`,
  `paired_bootstrap(..., population=None)` and `consistency(runs, *, population=None)`.
  - `None` keeps today's behaviour exactly.
  - A list makes the function use exactly those ids. It raises `ValueError` when an id is missing
    or duplicated in any run, and adds `"population": "answerable_evaluable"` and the population
    hash to its output.
- `paired_abstention(rows_a, rows_b, *, ids) -> dict` over the U ids: `n`, `both_abstained`,
  `only_a_abstained`, `only_b_abstained`, `neither_abstained`. Semantics 2 only.
- `main`: semantics 2 is detected from the gold, and there is no new CLI flag. Under semantics 2:
  - it refuses (`parser.error`) `--allow-partial`, any run whose manifest version is not 4, and
    any run missing a gold id;
  - it counts `extra_record_ids` per run from the run's full id set, read again without changing
    `load_run`;
  - it sets `scoring_scope` [B-2]. Under `subset`, `paired_label` and every
    `consistency_label` are `exploratory`;
  - it writes `scoring_semantics`, `scoring_scope`, `gold.schema_version` and `gold.sha256` (the
    SHA-256 of the gold file bytes);
  - the Markdown shows the scope line (first), the population line, the `not_evaluable` column
    and the abstention table, under semantics 2 only.
- **Imports:** no new import outside the standard library. `config.settings` stays the only
  repository import.

- [ ] **Step 0: Gate and baseline.**
  - Confirm approvals A9 and A10. Confirm that B's diff from `a18294b` is exactly the spec and
    plan, with the approved SHA-256.
  - Run the full suite at B under environment E and record the test count and result.
  - Run check G for the goldens, and record the SHA-256 of `tests/fixtures/goldens/scorer/*.json`
    as fixture integrity only.
  - Check that `git cat-file -e a18294b:scripts/score_experiment.py` succeeds (the baseline
    scorer for the raw-byte test).
- [ ] **Step 1: Write the failing tests** in `tests/test_score_gold_v2.py`:

```python
# compatibility (semantics 1) [B-1, B-5]
def test_semantics_1_raw_outputs_equal_the_a18294b_scorer(self):
    # baseline = `git show a18294b:scripts/score_experiment.py` written to a temp dir and imported
    # under a private module name (sys.path and sys.modules restored afterwards). Cases: the
    # golden-harness inputs (unmanifested, v2, v3 x db, nodb), a version-4 single run, a
    # version-4 two-system paired run with bootstrap, and a v1-tagged gold. Both scorers run
    # main() on the same input paths with separate out-dirs. Assert equal raw bytes of
    # summary.json, scores.jsonl and captured stdout. Missing git or commit -> the test fails
    # (no skip).
def test_semantics_1_legacy_acceptance_and_refusal_are_unchanged(self):
    # extra gold_answer on a valid numeric row: accepted, ignored; unanswerable row with
    # answer_unit "days": accepted; answerable "VND per share"/"days"/"year": refused as an
    # unknown unit; answerable row without gold_answer_numeric: refused as missing; an unknown
    # schema_version value without the v2 tag: semantics 1. Same messages as the baseline
    # scorer.
def test_semantics_1_paired_and_bootstrap_unchanged_without_population(self):
def test_v2_numeric_only_file_matches_v1_metrics(self):                   # every v1 metric value equal
# selection and v2 validation (load time, no run read) [B-3]
def test_partly_tagged_file_is_refused_as_mixed(self):
def test_v2_answerable_must_be_strict_bool(self):                         # missing, 1, "true"
def test_v2_evaluation_required_and_closed(self):
def test_unsupported_requires_known_reason_answer_text_and_answerable(self):
def test_unsupported_and_unanswerable_rows_carry_no_answer_fields(self):
def test_scored_row_answer_type_must_match_its_fields(self):
def test_v2_gold_number_must_be_finite_decimal(self):                     # "NaN", "Infinity", "", true, "1,5"
def test_v2_count_gold_must_be_non_negative_integer(self):                # "2.5", "-1"
def test_v2_comparison_mode_keys_tolerances_and_rounding(self):           # unknown mode, extra/missing key, negative, non-finite, bool, rounding "half_up"
def test_v2_invalid_gold_fails_before_any_run_is_read(self):              # refused record cannot hide it
def test_year_gold_must_be_json_integer_in_range_without_comparison(self):  # 2023.0, "2023", true, 1899, 2101, extra key
def test_unit_aliases_are_refused(self):                                  # "VND/share", "đồng/cổ phiếu", "day"
def test_v2_gold_refuses_non_v4_and_unmanifested_runs(self):
def test_v2_gold_refuses_allow_partial_and_missing_records(self):
# scope [B-2]
def test_full_scope_requires_equal_id_sets(self):
def test_official_runs_against_subset_gold_are_labelled_exploratory(self):
def test_extra_record_ids_are_counted_not_scored(self):
# verdicts [B-6]
def test_status_by_gold_category_matrix(self):                            # answered/error/refused/clarify x AE/U/N
def test_year_exact_match_is_correct(self):
def test_year_off_by_one_is_wrong_value(self):
def test_year_answered_as_quantity_is_unit_mismatch(self):
def test_year_bool_value_is_unit_mismatch(self):
def test_year_has_no_relative_error_and_leaves_numerical_accuracy(self):
def test_vnd_per_share_scored_in_money_per_share_at_scale_one(self):
def test_vnd_per_share_answered_as_money_is_unit_mismatch(self):
def test_days_scored_with_the_gold_comparison_rule(self):
def test_days_answered_as_ratio_is_unit_mismatch(self):
def test_scored_row_answered_with_ticker_or_boolean_is_unit_mismatch(self):
def test_system_answers_never_change_populations(self):                    # same gold, varied records -> identical population block
# populations and denominators (hand-computed mixed fixture: 2 quantity, 1 count, 2 year,
# 1 unsupported, 2 unanswerable)
def test_every_quality_metric_uses_its_r8a2_population(self):
def test_population_counts_hash_and_denominators_are_reported(self):
def test_by_question_type_and_review_status_use_semantics_2(self):
# paired statistics
def test_mcnemar_bootstrap_and_consistency_share_the_frozen_population(self):
def test_paired_refuses_a_population_id_missing_from_a_run(self):
def test_paired_abstention_counts_over_unanswerable_ids(self):
def test_unsupported_rows_never_reach_int_or_mcnemar(self):               # no TypeError
# outputs and environment
def test_semantics_2_summary_keys_and_gold_sha256(self):
def test_markdown_adds_scope_and_columns_under_semantics_2_only(self):
def test_scorer_imports_only_stdlib_and_config_settings(self):            # ast over the scorer file
```

- [ ] **Step 2: Run** `-m unittest tests.test_score_gold_v2`. Expected: the new tests FAIL for
  the stated reasons, except the semantics-1 compatibility tests, which PASS against the unchanged
  scorer. `tests.test_score_experiment` and `tests.test_regression_goldens` PASS.
- [ ] **Step 3: Implement.**
  - Semantics is an explicit parameter passed from `main`, never global state.
  - Semantics-1 code paths are left textually unchanged wherever a new branch can be added beside
    them.
- [ ] **Step 4: Run** the focused tests, then `tests.test_score_experiment`,
  `tests.test_manifest_v4`, `tests.test_regression_goldens` with check G, and the full suite
  under environment E. Then run `-m compileall -q src config` and `git diff --check`. Expected:
  PASS, with the Step 0 test count plus the new tests only.
- [ ] **Step 5: Compatibility evidence [B-4].**
  - `git diff --name-only B` lists exactly the two allowlisted files.
  - `git diff B -- src config docker Dockerfile requirements.lock tests/fixtures tests/golden_harness.py`
    is empty.
  - The raw-byte test passed, and the scorer goldens' SHA-256 equal Step 0.
- [ ] **Step 6: Optional real-data check (separate approval, not part of acceptance).** Inside
  `finagent:a18294b`, score one existing Gold100 run set with the image's scorer and with the
  Task 17 scorer mounted read-only. Compare the SHA-256 of `summary.json` and `scores.jsonl` only;
  no content is displayed. Expected: equal.
- [ ] **Step 7: Independent review** (`AGENTS.md` §8) of the diff against R8-A2 and this task.
- [ ] **Step 8: Commit** (only with authorization A11):
  `feat(scorer): gold schema v2 scoring semantics (R8-A2)`. This commit is S.

---

## Approval checklist

Each item needs explicit human authorization in chat (`AGENTS.md` §5). None is granted by this
plan.

| # | Item | Recommendation | Needed before |
|---|---|---|---|
| A1 | This plan (revision 3) | approve after independent review | Task 0 |
| A2 | Branch `feat/dynamic-agentic-rag` and worktree `D:/finance_project/.worktrees/dynamic-agentic-rag` from `13c5ffd` | approve | Task 0 |
| A3 | Per-task commits on that branch | approve; the Task 1 commit becomes the G-commit baseline only after Task 1 Step 7 passes | Task 1 |
| A4 | D1: `year_intervals` extraction in `src/main/refine_questions.py`, behaviour-preserving | **recommended for approval** | Task 7 |
| A5 | P3: `SYSTEMS` unchanged; `ADAPTIVE_SYSTEMS`, `ALL_SYSTEMS` added | **recommended for approval** | Task 9 |
| A6 | P17: normalization of the listed environment-dependent path values only | **recommended for approval** | Task 1 |
| A7 | P2a: new variable `FINAGENT_ORCHESTRATOR_MAX_REPLANS` for the configurable `Q_r` | approve (the planner-settings pattern) | Task 9 |
| A8 | Live checks of Task 16 (GPU smoke; paid smoke) | separate approval each | after Task 16 |
| — | Holdout selection, sample size, repeated runs, official configuration (`Q_r`, model, seeds, bootstrap seed and resamples, question set), paid workloads | pending, outside this plan | official experiments |
| A9 | Revision 6 (Task 17) with spec amendment R8-A2 | approve after independent review | Task 17 |
| A10 | Governance commit B: exactly the approved R8-A2 and Revision 6 text, the spec and plan only | separate authorization | Task 17 Step 0 |
| A11 | A Task 17 commit S on `feat/dynamic-agentic-rag` | separate authorization after review; S is required for official mounted scoring | Task 17 Step 8 |

## Spec coverage map

| Spec | Task |
|---|---|
| §1, §2 objectives, decisions D1–D5 | architecture of Tasks 10–12; arms in Task 9 |
| §3.1 S1 | 4 |
| §3.1 S2 | 2 |
| §3.1 S3 | 5 (Gatherer and extractor), 11 (use) |
| §3.1 S4 | 6, 11 |
| §3.1 S5 | deferred (R0); not implemented |
| §3.1 S6 | 3 |
| §4.1 state | 10, 11 |
| §4.2 isolation, expansion, validity, satisfiability, classification | 6, 11 |
| §4.3 O1 observation | 10, 12 |
| §5.1 automatic steps, locator demand and execution | 5, 11 |
| §5.2 forks, §5.3 action contracts | 10, 11 |
| §5.4 progress | 10, 11 |
| §5.5 invalid orchestrator output | 12 |
| §6.1 `A`, §6.2 without S5, §6.3 obligations | 7 (D1), 11 |
| §6.4 negative caching | 5, 11 (`test_locator_errors_are_cached_not_retried`) |
| §7 G1 | 8, 11 |
| §8 budgets and termination | 10, 11, 16 |
| §9.1 arms and config placement | 9, 13, 14 (propagation P2a) |
| §9.2 Fixed default policy | 10 |
| §9.3–§9.5 variables, fairness | 9, 12, 16 |
| §10.2 statistics (bootstrap) | 15 |
| §10.4 observed-access metric | P18: after the analysis-plan freeze |
| §10.5 manifest v4, reader, binding, scorer validation, comparability | 9, 14 |
| §10.5 initial retrieval, availability, denominators | 11 (boundary), 13, 15 |
| §11.1, §11.2 goldens | 1, 14 (v4 delta) |
| §11.3 provenance | 1, 14 |
| §11.4 isolation | 12 |
| §11.5 legacy differences | 16 |
| §11.6 G1 tests | 8, 11 |
| §11.7 fairness, budgets, termination | 9, 10, 11, 12, 13, 16 |
| §11.8 authorization, locator, cache, context | 5, 6, 7, 11, 12 |
| §11.9 scorer, manifest, evaluation | 14, 15 |
| §12 limitations | reported, no code |
| §13 open items | gated outside this plan |
| §14 left to the builder | Plan calls P1–P17 |
| §10.5 R8-A2 semantics 2, §11.9 R8-A2 rows | 17 |
| §12 items 19–22 | reported, no code |
