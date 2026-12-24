# Dynamic Agentic RAG — Architecture Design

**Status:** APPROVED and frozen, 2026-11-29. The human owner approved Revision R8 in chat, by its
SHA-256 `92fb46eb8c4c0ab769cc8b9ff261dd608371d90ce53b7362b9e9189d018ba1f6`, and authorized the
freeze. This status paragraph is the only change from that approved text. It consolidates
Decisions 1–5 of the 2026-11-29 brainstorming session. Changing this document now needs a new
human approval (`AGENTS.md` §5–§6).

**Amendment R8-A1 (2026-12-02, post-freeze, plan Task 13).** The human owner authorized this
narrow amendment in chat on 2026-12-02. The frozen R8 file at commit `13c5ffd` (SHA-256
`43fc4c5391aa227d27342be03d6ab3d1d78c4aedcba28ccfb9b3f09787401174`) stays the historical
baseline; this paragraph, its table and the two places marked R8-A1 below (§8.3, §11.7) are the
only changes from it.
Rationale: no approved record channel carried the authoritative locator invocation count. The
`PointerAnswer` stage counts and the per-call usage sidecar count provider calls, and an invocation
can make none (no table fits the prompt) or raise. `LeafLog.tool` is not a count. Advanced and legacy
records, the sidecar and the scorer are unchanged.

| Item | Change | Sections |
|---|---|---|
| A1 | Adaptive records carry `telemetry.locator_calls`, the authoritative locator invocation count, on the run and the error path | §8.3, §11.7 |

**Amendment R8-A2 (2026-12-07, post-freeze, scorer only).** The human owner
authorized this narrow amendment in chat on 2026-12-07. The file as amended by R8-A1 (SHA-256
`925137e549b0e339ad49abc35f4fc2eb223eed8c81889032c750514f0408d8bb`) stays the historical
baseline; this paragraph, its table and the places marked R8-A2 below (§10.5, §11.9, §12, §13)
are the only changes from it.
Rationale: the protocol-freeze answer-type assessment found that about 8% of the eligible
held-out pool has a natural answer that is a year, an amount in VND per share or a number of
days. The scorer cannot express these answers and scores them `unit_mismatch` whatever the system
answers. Substituting a numeric answer would change the questions' natural semantics. The runtime
already produces these answer kinds, so only evaluation changes. The same review found that the
exact McNemar test counted correct abstention on unanswerable questions while `answer_accuracy`
and the bootstrap did not. The confirmatory test and its estimate must use one population.
Runtime, solver, gates, retrieval, the semantic layer, orchestration, the manifest and the
experiment image are unchanged, and so is the scoring of every gold file without the v2 tag.

| Item | Change | Sections |
|---|---|---|
| A2-1 | A gold file that carries the `vifinqa_gold_evidence_v2` tag selects scoring semantics 2. Every other gold file is validated, scored and written exactly as before | §10.5 |
| A2-2 | Semantics 2 adds a `year` answer type scored by exact integer match, the units `VND per share` and `days`, and the verdict `not_evaluable`. Validation and evaluation eligibility come from the frozen gold only | §10.5 |
| A2-3 | Semantics 2 defines populations and denominators explicitly. `answer_accuracy`, exact McNemar, the paired bootstrap and replicate consistency use one frozen population: answerable and evaluable. Abstention is reported separately | §10.5 |
| A2-4 | Semantics 2 validation refuses invalid rows, mixed schemas, partial runs and non-version-4 runs. A subset of the gold is labelled exploratory | §10.5, §11.9 |
| A2-5 | Tests | §11.9 |
| A2-6 | Limitations | §12 |
| A2-7 | Open-items row | §13 |

**Revision R1 (same day).** Addresses the first independent review (REVISION REQUIRED, findings
F1–F7). Decisions 1–5 and the E2 direction are unchanged.

| Finding | Change | Sections |
|---|---|---|
| F1 | Bounded three-pass closure for authorization | §6.1, §6.2, §11.8, §12 |
| F2 | Leaf obligations satisfied through parent-metric fact keys | §7.2, §7.3, §11.6 |
| F3 | Locator demand and allocation in document-level invocations | §4.3, §5.1, §5.2, §5.3, §6.4, §8.3, §9.2, §11.8 |
| F4 | Cache membership separated from active-plan evidence | §3.1 (S4), §4.1, §4.2, §5.3, §5.4, §11.8 |
| F5 | Validated conversational context | §3.1 (S6), §5.3, §6.1, §6.3, §7.2, §11.8, §13 |
| F6 | One global solver quota per question | §5.3, §8.1–§8.3, §11.7 |
| F7 | Frozen-semantic (R0) and S5 (R1) regression regimes | §11.1, §11.3, §13 |

**Revision R2 (same day).** Addresses the second independent review (F1, F2, F6 resolved; F3, F4,
F5, F7 partially resolved; findings N1–N5). Decisions 1–5, the E2 direction and every R1
resolution are unchanged.

| Finding | Change | Sections |
|---|---|---|
| N1 | Need-level, alternative-aware satisfiability over active keys; unmet before ungathered kept | §4.2, §4.3, §5.2, §5.3, §9.2, §11.8 |
| N2 | G1 selection axis: entity or temporal, candidate key and fixed context per axis | §7.2, §11.6 |
| N3 | Canonical locator order as the inline mode reaches leaves; rankings reused | S3, §5.1, §9.2, §11.8 |
| N4 | S6 returns exactly what the validator accepts, bare follow-ups included | S6, §6.1, §11.8 |
| N5 | Runtime versus fixture fingerprints; exhaustive pin updates | §11.1, §11.3, §13 |
| — | Consistency: `A` uses the Gatherer key `(leaf, ticker, year, scope)`; `UNDECLARED_DATA` goes to F4 | §4.1, §5.2, §6.1 |

**Revision R3 (same day).** Addresses the third independent review (N2–N5 resolved; N1 open as
R2-A; findings R2-A to R2-C). Decisions 1–5, the E2 direction and every earlier resolution are
unchanged.

| Finding | Change | Sections |
|---|---|---|
| R2-A | Acquisition expansion kept conservative; satisfiability by the shared `metric()` semantics; missing evidence separated from calculation failures and inapplicable needs; differences from `Gatherer.unmet` listed | §4.2, §5.2, §7.1, §9.2, §11.5, §11.8 |
| R2-B | Locator targets and snapshots identified by the full Gatherer key, bound to their extraction, restricted to active authorized keys, discarded at termination | S3, §4.3, §5.1, §5.3, §6.4, §9.2, §11.8 |
| R2-C | G1 tests aligned with the mapping-consistency rule; L3 qualified | §7.4, §11.6 |

**Revision R4 (same day).** Addresses the remaining MAJOR finding of the R3 review: helper/node
compatibility. Decisions 1–5, the E2 direction and every earlier resolution are unchanged.

| Finding | Change | Sections |
|---|---|---|
| R3-M | Need validity (applicability and helper/node compatibility) is checked before satisfiability; invalid draft usage goes to F4 (refused as `gates_failed`) and is never masked by missing evidence | §4.2, §4.3, §5.2, §5.3, §7.1, §11.8 |

**Revision R5 (same day).** Addresses the single MINOR finding of the fifth review.

| Finding | Change | Sections |
|---|---|---|
| R4-m | The wrong-period `fact()` expectation is qualified: `UNDECLARED_DATA` → F4 only when no unmet or ungathered declared need takes precedence. No classification change. | §4.2, §11.8 |

**Revision R6 (same day).** A pre-freeze amendment, not a review response. It records the human
decisions taken after the review cycle closed and applies amendments A1–A5 of the pre-freeze
audit. Decisions 1–5, the E2 direction and every earlier resolution are unchanged. The reviewed R5
text has SHA-256 `b3d734b5b1d798fc9c254766c5c24b1aedbd3bdebd2627641f4346cb74fedd05`.

| Item | Change | Sections |
|---|---|---|
| A1 | Manifest version 4 for all three arms; the `orchestrator` block (`null` for Advanced) enters manifest identity, runner binding and scorer validation | §9.1, §10.5, §11.1, §11.9, §13 |
| A2 | Scorer: version 4 accepted and versions 1–3 unchanged; planner comparability for every version from 3; the three arms compared pairwise through the existing comparison | §10.2, §10.5, §11.9 |
| A3 | Golden records carry no manifest id; manifests are compared by the manifest rule | §11.1 |
| A4 | Paired bootstrap confidence interval for accuracy differences, in the scorer change | §10.2, §10.5, §11.9 |
| A5 | Relative-year limitation under S5 deferral; initial retrieval separated from cumulative acquisition; cumulative recall read with retrieval calls and cost | §6.2, §10.5, §12 |
| — | Approved-in-principle decisions recorded: S5 deferred, S6, backward-compatible scorer extensions, usage sidecars, `Q_r` = 1 initially, offline metric (descriptive). Evidence and citation ground truth documented; decision statistics descriptive | §3.1, §8.1, §9.1, §9.4, §10.4, §10.5, §11.3, §12, §13, §14 |

**Revision R7 (same day).** Addresses the focused review of R6 (findings R6-1 to R6-5). Decisions
1–5, the E2 direction, every earlier resolution, the paired bootstrap and the retrieval-boundary
contract are unchanged. R6 as reported has SHA-256
`3435e67557bdad9eacc9200a216a11f0433d4f1309f657861e525eaeda460770`. R7 starts from the working
copy, which already held edits for R6-1 and R6-2 (SHA-256
`b28226606bcacc1396a2e24d5f91038b93f13c28e3eabaef0403dcb08c9cf521`). Those edits are kept and
were checked against the source.

| Finding | Change | Sections |
|---|---|---|
| R6-1 | Version comparison guarded against `None`; exploratory comparison of unmanifested runs kept; explicit supported-version validation kept | §10.5, §11.9 |
| R6-2 | Current-version pins and fixtures allowed to change for v4; historical v1–v3 fixtures, rejection tests and provenance-binding assertions kept | §10.5, §11.1, §11.9 |
| R6-3 | Arm-specific `orchestrator` schema, validated before equality and binding checks, version 4 only, through one strict reader on the pattern of `recorded_paraphrase_settings` | §10.5, §11.9, §13, §14 |
| R6-4 | Prior years split into keys outside `A` and keys authorized by formula offsets or the `avg_balance` key; the adaptive acquisition opportunity kept and reported as a system-level difference | §6.2, §12 |
| R6-5 | Ground truth, telemetry and `--db` needs per evidence and citation metric; document metrics without `--db` kept; for version 4, missing annotations are unavailable, not wrong, and leave the denominators | §10.5, §11.9, §12, §13 |

**Revision R8 (same day).** Addresses the two MINOR findings of the R7 review. No capability,
metric, abstraction or architecture change. The reviewed R7 text has SHA-256
`e4ed60c6e3dbfeebf801bee1378521318b55eb7161930c70658f0c999ada63fa`.

| Finding | Change | Sections |
|---|---|---|
| R7-m1 | Annotation availability decided per metric: missing evidence groups affect `recall@K` only; held-out requirements and regression rows follow the per-metric matrix; historical scoring unchanged | §10.3, §10.5, §11.9 |
| R7-m2 | An unauthorized-only data failure goes to F4; F5 and F3 precedence of authorized needs kept; step 0 unchanged; raw `Attempt` fields separated from adaptive classification and gather eligibility; a repair grants no authorization | §4.2, §4.3, §5.2, §5.3, §6.2, §9.2, §11.5, §11.8 |

**Review record.**

| Review | Verdict | Findings |
|---|---|---|
| 1 | REVISION REQUIRED: six MAJOR, one MINOR | F1–F7 |
| 2 | F1, F2, F6 resolved; two MAJOR, three MINOR | N1–N5, resolved in R2 |
| 3 | N2–N5 resolved; one MAJOR, two MINOR | R2-A to R2-C, resolved in R3 |
| 4 | one MAJOR remaining | R3-M, resolved in R4 |
| 5 | **APPROVE WITH MINOR FINDINGS**; no BLOCKER or MAJOR open | R4-m, resolved in R5 |
| 6 | focused review of R6 | R6-1 to R6-5, resolved in R7 |
| 7 | **APPROVE WITH MINOR FINDINGS**; no BLOCKER or MAJOR open | R7-m1, R7-m2, resolved in R8 |

R5 closed the review cycle. R6 applies human decisions; its changes can be checked against the
reviewed R5 text through the checksum above. R7 answers the focused review of R6, and R8 its two
remaining MINOR findings. The status stays DRAFT until a human approves and freezes it.

**Frozen baseline:** commit `d735b2cfa7ffdbaa2d80b55b757c6a339f3be1c3` on `feat/semantic-layer`.
All `file:line` references point to that commit.

**Builds on:**
- the Advanced RAG baseline (`docs/advanced-rag.md`);
- the semantic layer (`2026-11-27-semantic-layer-design.md`);
- the reasoning agent (`2026-11-13-reasoning-agent-demo-design.md`);
- retrieval-guided extraction (`2026-11-12-retrieval-guided-extraction-design.md`).

**Diagnostic evidence:** `outputs/diagnostics/2026-11-29-agentic-acquisition/`. It is git-ignored;
its durable location is pending human approval. Phase 0 (CPU only) and the Phase 1 pilot
(26 purposively selected questions, deterministic extraction, LLM locator disabled) are accepted
as preliminary evidence, with the limitations recorded in `phase1_pilot/PILOT_REPORT.md`.

---

## 1. Research objective

**Question.** Does dynamic orchestration improve financial question answering through
evidence-dependent reasoning and adaptive evidence acquisition, compared with a fixed pipeline
(Advanced RAG) and with a fixed adaptive loop under the same action opportunities?

**Hypotheses.** All three are hypotheses to test, not claimed results.
- **H1, evidence-dependent reasoning.** On questions whose required entities, periods or
  candidates depend on intermediate evidence, the dynamic arm answers correctly more often,
  without a higher wrong-answer rate.
- **H2, adaptive acquisition.** Choosing which evidence to acquire, and when to replan instead of
  repairing, raises coverage without raising the wrong-answer rate.
- **H3, failure recovery (secondary).** Repair and replan decisions recover from failures that the
  fixed default policy cannot recover from.

**Reliability.** Reliability (wrong-answer rate, selective accuracy) is reported next to accuracy.
Gold100 has no unanswerable questions (§10.1), so no claim about correct abstention can be made
from it.

**Generality.** The architecture targets financial QA over annual reports in general. ViFinQA is
an evaluation benchmark, not the specification. No rule may key on a ViFinQA question pattern,
id or phrasing. Lexical resources, for example relative-period phrases, live in the semantic-layer
YAML as general Vietnamese financial vocabulary.

### 1.1 Non-goals and anti-goals

**Non-goals:**
- New retrieval or financial algorithms.
- New formulas or metric definitions.
- Changes to shared verification semantics (gates) or the calculation core (sandbox, helpers,
  `Quantity`).
- Staged acquisition (E3a) and reusing intermediate results (E3b). Both are deferred (§2, D3).
- A shared coverage gate (Option B). Deferred (§2, D4).
- Production hardening: hard token caps, per-question deadlines, retry visibility, sandbox memory
  limits on Windows (§8.4).

**Anti-goals.** The work counts as a failure, even if it works technically, if any of these
happens:
- Advanced RAG behaviour or records change.
- The orchestrator can introduce or alter a financial value, a metric definition, a scope or a
  period.
- Gold answers or execution results influence architecture decisions.
- Results are reported as semantically complete or as compute-matched.

---

## 2. Decision log and rationale

| # | Decision | Rejected or deferred alternatives |
|---|---|---|
| — | **Option B: bounded dynamic orchestrator.** Python keeps deterministic control of validation, constraints, transitions, budgets, termination, gates, acceptance and refusal. | — |
| D1 | **Stage-level orchestration.** The orchestrator chooses among legal stage actions at decision points (forks). It never chooses candidates, values or metric definitions. | Leaf-level ReAct |
| D2 | **O1: structured state observation.** Status codes, identifiers and budgets only. No extraction candidates, raw table content, unresolved values, gate messages or solution code. | O2 (candidate labels): would let replan resolve ambiguity indirectly. O3 (values and tables): ReAct by another route. |
| D3 | **E2: separate generating evidence requirements from deciding acquisition.** Deterministic extraction is unchanged. The orchestrator decides whether and when to acquire declared or authorized evidence, how to allocate scarce locator calls, and when to replan. Authorization works over complete requirements (§6). | E1 (fully deterministic, recovery only): rejected. E3a (staged acquisition): deferred. E3b (reusing intermediate results): deferred. A universal ±1-year window: rejected. |
| D4 | **Option A: action legality and Guard G1.** G1 is an anti-regression guard against omitting evidence during adaptive repair (§7). | Option B (shared coverage gate): deferred, because it needs new semantic machinery. Option C (an extra check for Agentic only): rejected as a verification confound. |
| D5 | **Three arms:** Advanced (baseline), Fixed Adaptive (control), Dynamic Agentic E2 (proposed). Fixed and Dynamic are opportunity-matched. Compute is reported, never claimed to be matched. | Two arms: cannot separate the effect of orchestration from the effect of retries. |

**Conditions for reopening E3a.** Development experiments show systematic failures in
multi-stage reasoning, evidence-dependent selection or evidence acquisition. Locator exhaustion
is not the only criterion. Zero locator demand in the pilot does not show that staging has no
benefit.

**Superseded proposal.** D3 first proposed ending a run on an invalid orchestrator output without
asking again. D5 replaced this with "re-ask once" (§5.5).

---

## 3. Shared financial QA components

All three arms use these components unchanged, unless a change is listed in §3.1.

| Component | Contract kept |
|---|---|
| Planner and validator (`src/query_paraphrase/`) | Strict schemas. Deterministic validation runs before retrieval. Coverage of each question-stated field (`_coverage_issues`, `validator.py:526`). Pairing is checked when verifiable. The LLM never certifies its own plan. |
| Metric mapping (`src/agent/metrics.py`) | catalog → alias → one LLM choice. `unmapped` and `inapplicable` are terminal for that plan. |
| Gatherer and LeafExtractor | Cache key `(leaf, ticker, year, scope)`. One Gatherer per question. Negative results are cached (§6.4). Per-call `_Call` caches do not persist across calls. |
| Retriever | `hybrid_rerank`. One instance shared by every system in a process. The query is `table_query(leaf)`. |
| LLM locator | `CappedLocator` cap of 6 per question (`gather.py:21-35`). Same prompts and checks. |
| Solver, sandbox, helpers | One `solution()` program. `try` is forbidden (`sandbox.py:115`). `fact()` raises `MissingFact`. `metric()` uses the first complete alternative. |
| Gates (`src/calculation/gates.py`) | provenance, fact presence, formula, unit_type, sanity (warning), cross_check, agreement. **Unchanged.** |
| Semantic layer | YAML is the only source of business definitions. The semantic fingerprint is recorded. |

### 3.1 Changes needed in shared code (behaviour-preserving for Advanced)

Each change must pass the regression contracts of §11. These are the only shared-code changes
this design needs.

| # | Change | Why | Advanced impact |
|---|---|---|---|
| S1 | Split `solve()` (`solver.py:150-202`) into step functions that the orchestrator can drive. The existing `solve()` stays as a composition of those steps. | D1: forks inside the solve loop | None. Goldens must be identical (§11.1). |
| S2 | Add `warnings` to `LeafLog`, default `()`. | O1 must see `llm_fallback_error:*`, `from_next_year_report` and similar warnings (§6.4) | None. `run_record` lists its fields explicitly (`experiment.py:239`). |
| S3 | Add a Gatherer mode "deterministic first, locator after", used only by the adaptive arms. In this mode, a NotFound leaf whose locator invocations have not been made can be located later, at document level (§5.1). It keeps a deferred-locator snapshot per deferred request, keyed by the full Gatherer key (§5.1), so locating it later makes no extra retrieval call. Snapshots are discarded when the question terminates. | E2: locator allocation | None. Advanced keeps the inline mode. |
| S4 | Add active-plan evidence membership (§4.2). The prompt, sandbox and gates receive only Found facts whose Gatherer keys are active for the active plan. | Isolates state after replan (§4.2) | None. With one plan, the active keys equal every key the plan requested, which is the whole cache. |
| S5 | Add the relative-period phrase list to the semantic YAML. | Temporal authorization (§6.2) | **Semantic configuration change. Deferred** (§13): not part of this implementation. Reopening it needs separate approval (§11.3). |
| S6 | Add a pure function in the validator module that returns the inherited values the validator accepted for a plan: the `inherited` map `(field, turn) → labels` that `_subquery_issues` already builds (`validator.py:364, 420`). It covers explicit references and bare follow-ups exactly as the validator accepts them, adds no rule of its own, and returns nothing for a plan that is not `valid`. `validate_plan` and `ParaphraseResult` are unchanged. | Validated conversational context (§6.1, F5) | None. Advanced never calls it. |

S5 is the only change to a semantic definition. It is **deferred** (§13), so this implementation
runs under the frozen semantics, regime R0 (§11.1). Temporal derivation by relative phrase is
disabled (§6.2), and the rest of the design still holds.

---

## 4. State and observation contracts

### 4.1 State

The state is a plain dataclass. No class hierarchy represents the state levels.

**Question level:**
- The fixed inputs: question text and history.
- One `Gatherer`, holding the facts, the leaf logs and the locator cap.
- **Cache membership:** every Gatherer key `(leaf, ticker, year, scope)` (`gather.py:17`), whatever
  its outcome. The leaf's definition fixes its period kind (`extractor.py:223-227`). The cache only
  grows, and it is never reset by `replan`.
- The inherited obligations `C_q⁰` (§6.3) and the G1 baseline `B` (§7).

**Plan level (per plan version):**
- The plan and its fingerprint (§5.4).
- The mappings.
- The plan's authorized set `A` (§6.1).
- **Active keys:** the Gatherer keys activated for this plan version (§4.2). They start empty for
  every new plan version.
- An `ExecutionContext` rebuilt for that plan (`named_metrics` come from its mappings).
- A status: active, superseded (with reason) or rejected.

**Attempt level:**
- `(plan_version, Attempt)` pairs. `Attempt` is the shared type from `solver.py:91`.

**Control:**
- The decision log. Each entry records: fork id, legal actions, chosen action, decider
  (`python_default` or `llm`), validity, and an observation digest.
- Counters (§8).

### 4.2 Isolation after replan

- Superseded plans and their attempts are read-only. Their facts stay in the Gatherer cache.
  Facts are keyed independently of the plan.
- **Cache membership and active membership are separate.** A cached key is visible to a plan only
  once it is active for that plan.
- **Expansion of a need into keys.** Python uses the Gatherer's own expansion: per year the need
  covers, its alternatives (`gather.py:109-114`), their union of leaves (`gather.py:116-122`), and
  the two closing years of `avg_balance` (`gather.py:102-103`).
- **Two expansions, kept apart.**
  - **Acquisition expansion** (what to fetch) stays conservative: every alternative's leaves at
    every nesting level. Nested derived nodes contribute all their alternatives
    (`metric_tree.py:406-430`). It drives gathering, `A` (§6.1) and the cache.
  - **Satisfiability** (whether the active evidence suffices) uses the shared evaluation
    semantics. It is not a second formula engine, and it does not use the acquisition expansion.
- **Satisfiable need.** Python evaluates the need with the shared helpers (`build_helpers`,
  `helpers.py:169`) over a FactSet of the active Found facts, with the plan's `ExecutionContext`
  and a scratch trace that is discarded. There is no LLM call, no sandbox run and no record. For
  each year the need covers:
  - a `metric` need calls `metric(node, ticker, year, scope)` (`helpers.py:235-256`). It recurses
    through `eval_node` (`helpers.py:178-217`), takes the first alternative whose facts all exist
    at every level, and skips an alternative only on absence (`helpers.py:203-204`);
  - a `fact` need needs its one key active and Found;
  - an `avg_balance` need needs both closing keys active and Found (`helpers.py:258-270`).
- **Outcomes of that evaluation:**
  - a value → **satisfiable**. Missing operands of unused alternatives, nested or not, do not
    matter;
  - `MetricUnavailable` → **missing evidence**. After the inapplicability check below, absence is
    its only cause (`helpers.py:251-252`): the tree guarantees that every reference applies
    wherever its parent applies (`metric_tree.py:309-326`);
  - any other exception (unit or dimension error, division, `CalculationError`) → **not missing
    evidence**. The first complete alternative had all its facts, so this is a calculation
    failure. The need counts as satisfiable here, and the failure is handled as F4.
- **Need validity (checked before satisfiability).** A declared need is **invalid draft usage**
  when either check fails. Both use only existing metric metadata and helper contracts.
  - **Applicability:** the ticker is known, its template is a calculation template, and the node
    applies to it (`gather.py:105-107`, `metric_tree.py:386-390`).
  - **Helper/node compatibility:**
    - `fact` needs a leaf: `tree.kind(node) == "leaf"` (`metric_tree.py:392`). The helper reads
      one reported line item (`helpers.py:220-233`); a derived id has no fact key.
    - `avg_balance` needs a closing-period leaf: a leaf whose `period_kind` is `closing` for the
      ticker's template (`metric_tree.py:56, 374`). The helper reads two `closing` keys
      (`helpers.py:258-270`), which a flow leaf or a derived node never has.
    - `metric` accepts any applicable node, leaf or derived (`helpers.py:235-243`).

  An invalid need is not an evidence requirement. It is never activated, gathered, unmet or
  ungathered. Without this check it would surface as `MissingFact`, and its expanded leaves could
  then make it look like missing evidence.

  A `fact()` call whose `period` argument differs from the leaf's period kind cannot be seen at
  need level, because a need carries no period (`solver.py:74`). It reads an undeclared key. It
  reaches step 5 (`UNDECLARED_DATA` → F4) only when steps 2 and 3 find no unmet or ungathered
  declared need. Otherwise F5 or F3 takes precedence as usual, and the wrong period stays
  undetected for that attempt. This adds no detection; it is the existing precedence.
- **Activation.** A need may be activated only if it lies inside the plan's `A` (§6.1).
  - Initial requests of a plan version: cached keys are activated without extraction; the others
    are extracted, then activated.
  - Keys added by `gather` are activated when they are extracted.
  - Activating a cached key costs no quota, no retrieval and no locator call. It is not progress
    (§5.4).
  - A key outside `A` is never activated, even if an earlier plan cached it.
- **What the solver sees.** Prompts, sandbox and gates see only Found facts whose keys are active
  (S4).
- **Classifying a data failure.** Python applies these steps in order to the declared needs of the
  latest attempt. Validity comes first, then satisfiability, then the shared precedence.
  0. **Validity.** If any declared need is invalid draft usage, the attempt goes to F4. Steps 1–5
     do not run: there is no activation, no re-run and no gather. Missing evidence on other needs
     cannot mask the invalid usage; it is still shown in the observation (§4.3). Step 0 checks no
     authorization: an invalid need goes to F4 here whether or not it lies inside `A`.
  1. **Activation.** For each need inside `A` that is not satisfiable, Python activates its cached
     keys that are not active. If this makes at least one such need satisfiable, Python re-runs
     the **same draft** through sandbox and gates, with no LLM call and no quota use. This is an
     automatic step.
  2. **Unmet.** Otherwise, if some need inside `A` is not satisfiable and every key of its
     acquisition expansion is cached (and therefore active after step 1), the attempt is unmet:
     F5 (`facts_missing`). The reported logs are that need's non-Found active keys, as
     `Gatherer.failures` reports them (`gather.py:67-69`). Across needs, unmet wins over
     ungathered, as in the shared solver (`solver.py:181-185`).
  3. **Ungathered (possibly recoverable).** Otherwise, the needs inside `A` that are not
     satisfiable and have a key absent from the cache are ungathered: F3. Gathering may complete
     one of their alternatives. The test is conservative: an absent key may belong only to an
     alternative that would still fail. A `gather` round then adds nothing that helps, and the
     need becomes unmet. `Q_g` bounds this. Only needs inside `A` are ever ungathered or eligible
     for `gather`.
  4. **Unauthorized.** Needs outside `A` are unauthorized, whatever their cache state. They are
     never activated, unmet, ungathered or eligible for `gather`, and they never outrank an
     authorized need: an unmet authorized need still gives F5 (step 2), and an ungathered one F3
     (step 3). They are listed in the observation (§4.3).
  5. **Neither.** A satisfiable need is neither unmet nor ungathered. If no authorized need is unmet
     or ungathered, the failure goes to F4: an unauthorized need (step 4), `UNDECLARED_DATA`
     (`solver.py:183`) or a calculation failure. F4 refuses as `gates_failed` (§5.3).
- **Shared records unchanged.** `Attempt` fields (`status`, `ungathered`) keep their shared
  computation (S1, `solver.py:181-185`). Advanced and legacy `agentic_rag` never use this
  classification, so their records are unchanged. In the adaptive arms the classification only
  selects the fork, and it is recorded in the decision log.
- **Raw fields are not the classification.** The raw `Attempt.ungathered` lists the declared needs
  the Gatherer never requested (`gather.py:63`), authorized or not, and only when no need is unmet
  (`solver.py:182-185`). The adaptive arms keep it as raw data. Fork selection, the observation's
  ungathered and unauthorized lists, and `gather` eligibility come from steps 0–5 and `A` only.
- **A repair grants no authorization.** A repaired draft is classified against the same `A`. Only
  an accepted `replan` computes a new `A`, through the validator (§6.1).
- **Intentional differences from `Gatherer.unmet`** (adaptive arms only, pinned by §11.8):

  | Case | `Gatherer.unmet` (legacy) | Adaptive classification |
  |---|---|---|
  | A nested derived node has one complete alternative and a missing operand in another | unmet: each top-level alternative requires the union of the nested alternatives | satisfiable (`metric()` semantics) |
  | Not satisfiable, with a cached non-Found key and a key absent from the cache | unmet → `facts_missing` | ungathered → F3 |
  | Inapplicable need (unknown ticker, unsupported template, node not applicable) | unmet, through the extractor's `NotApplicable` or `UnknownTicker` log | invalid draft usage → F4 (step 0) |
  | `fact` on a derived node, or `avg_balance` on a flow leaf or a derived node | unmet when an expanded key is non-Found; otherwise no unmet need, so `UNDECLARED_DATA` | invalid draft usage → F4 (step 0), whatever the evidence |
  | Keys cached by a superseded plan | whole cache | active keys only |
  | Need outside `A` | legacy has no `A`: the need is gathered like any other (§9.2, F3) | unauthorized: never gathered; alone → F4 (step 5) |

  With one plan version, no nested alternatives, and needs whose keys are all cached, the two
  agree.
- Repair feedback comes only from attempts of the active plan.
- **Finalization:** only an attempt of the active plan that passes every gate can be finalized.
  When G1 applies (§7), it must pass G1 as well.

### 4.3 Observation (O1)

The orchestrator receives a deterministic rendering of the following.

| Field | Content | Supports |
|---|---|---|
| Question | text | all |
| Plans | each version: status (active, superseded, rejected), its reason, `no_progress` flag | replan |
| Subqueries of the active plan | id, ticker, year, scope, period, mapped node, `how` | F1, replan |
| Unmet evidence | for each need that is not satisfiable (§4.2): subquery id, leaf id, ticker, year, scope, outcome class, `reason`, `warnings`, tool | F2, F3, F5 |
| Locator | each eligible target (full Gatherer key) with its invocation count, total demand in invocations, remaining cap (§5.1) | locate |
| Attempts of the active plan | number, outcome, gate **codes**, `named_metrics` and `metrics_used` for `formula`, invalid need ids each with the failed check (§4.2, step 0), ungathered need ids (inside `A`, step 3) and unauthorized need ids (step 4) as separate lists, `repeated` flag | F3, F4, F5 |
| G1 | requirement ids that were dropped without an exception | F6 |
| Legal actions | the set computed by Python | all |
| Budgets | quotas used and remaining | all |

**Never exposed:**
- values;
- row labels;
- candidates of Ambiguous or Conflict outcomes;
- raw table text;
- gate messages (the `agreement` message carries values, `gates.py:462`);
- solution code;
- claimed values.

**Rule for every field:** it is produced by a shared component, rendered deterministically, and
useful for at least one permitted action.

---

## 5. Actions and state transitions

### 5.1 Automatic steps (Python only)

- Plan → validate → map → initial gather → first attempt. This runs as in Advanced, with one
  exception: the adaptive arms defer the locator (S3).
- **Auto-advance.** Python takes every step that has exactly one legal action. The orchestrator
  is called only at a fork with two or more legal actions.
- **Terminal states:**
  - `finalize`: an attempt of the active plan passes the gates, and G1 when it applies.
  - `clarify` and `unavailable`: decided by Python; never overridable.
  - `error` on `LlmUnavailable`.
- **Locator demand and execution.** The cap counts **invocations**, not leaves: `CappedLocator`
  counts one per `locate` call (`gather.py:29-36`), and the extractor makes one call per document
  of a leaf's source (`extractor.py:269-270`).
  - **Locator target:** identified by its full Gatherer key `(leaf, ticker, year, scope)`
    (`gather.py:17`). `CappedLocator.skipped` is keyed `(leaf, year)` only (`gather.py:27, 33`),
    so it never identifies a target; `locator_skipped` is attributed per invocation to the full
    key.
  - **Eligible target:** a key that is active for the active plan, inside its `A`, cached as a
    deferred NotFound (S3), and whose snapshot has at least one locator document. A key cached
    by a superseded plan becomes eligible only once it is activated for the active plan.
  - **Snapshot,** bound to the extraction that produced the deferred NotFound:
    - the full key and its `LeafRequest`, period kind included;
    - the ticker's template and the leaf definition;
    - the source role (`primary` or `fallback`) and source year (`extractor.py:240-247, 265`);
    - the loaded documents of that source, in order, with their ids and scope variants;
    - that source's ranking as `_Call.ranking` returned it, ranks and warnings
      (`extractor.py:112-128, 266`);
    - the deterministic NotFound outcome.

    Location runs the existing `_locate` steps (`extractor.py:260-296`) on the snapshot and
    nothing else.
  - **Snapshot lifetime:** created by deterministic extraction, kept while the target is
    unlocated, consumed when it is located (each invocation is made or skipped once), and
    discarded at every terminal state (`finalize`, `refuse`, `clarify`, `unavailable`, `error`).
    No state survives the question.
  - **Locator source:** the primary documents for the leaf's year and scope, or, when there are
    none, the next-year documents (`extractor.py:240-247`).
  - **Demand:** the sum, over eligible targets, of the number of documents in each snapshot's
    source.
  - **Canonical order:** the order in which the inline mode reaches each leaf and document.
    - Groups `(ticker, scope)` in order of first appearance, as `Gatherer.gather` meets them
      (`gather.py:84-93`).
    - Within a group, the stable concatenation of each need's sorted expansion (`_requests`,
      sorted by `(year, metric_id, period_kind)`, `gather.py:116-122`), in the order the needs are
      passed: subquery order for the initial gather (`agent.py:127-128`), declared-need order for
      `gather`. A key already cached, or a request already in the group, is skipped
      (`gather.py:89`). This is **not** a global sort of the group.
    - The extractor keeps that order (`dict.fromkeys`, `extractor.py:215`).
    - Within a leaf, documents in report-store order (`ORDER BY scope, scope_variant IS NOT NULL,
      scope_variant, doc_id`, `report_store.py:15`), filtered by scope (`extractor.py:130-135`).
  - **Same rankings.** Location uses the snapshot's ranking and documents (S3). The per-call
    caches of `_Call` do not outlive one `extract` call (`extractor.py:100-128`), so a later call
    would otherwise rank again and add retrieval calls.
  - **Execution:** sequential, in canonical order, one cap unit per invocation. Once the cap is
    reached, every remaining invocation is `locator_skipped`, including later documents of a leaf
    already started. Per-document outcomes are combined by the existing code
    (`extractor.py:286-293`), as in the inline mode.
  - **Within the cap.** When demand ≤ remaining cap, Python executes every eligible target. No
    fork is opened.
  - **Inside `gather`.** Newly extracted targets are located the same way, in canonical order,
    under the remaining cap. No fork is opened inside `gather`.

### 5.2 Forks

| Fork | Condition | Legal actions (subject to quotas and §5.3) |
|---|---|---|
| F0 | The plan is `invalid` | `repair_plan`, `refuse` |
| F1 | A subquery is `unmapped` (before any gather) | `replan`, `refuse` |
| F2 | Initial gather done, **before solving**: the locator demand (in invocations, §5.1) exceeds the remaining cap, or an initial need of the plan is not satisfiable (§4.2) | `locate(subset)` when demand exceeds the cap and no `locate` was taken for this plan version; `solve`, `replan`, `refuse` |
| F3 | An attempt ran and hit a data failure with ungathered needs inside `A` and no unmet one (§4.2, step 3; execute first, then branch) | `gather`, `repair`, `replan`, `refuse` |
| F4 | Sandbox failure, gate failure, unparseable claim, malformed draft, invalid draft usage (§4.2, step 0; it takes precedence over F3 and F5), or a data failure with no unmet or ungathered authorized need: an unauthorized need, `UNDECLARED_DATA` or a calculation failure (§4.2, steps 4–5) | `repair`, `replan`, `refuse` |
| F5 | `facts_missing`: a declared need inside `A` is not satisfiable and every key of its acquisition expansion is cached (§4.2, step 2) | `gather` (other declared needs inside `A` that are not satisfiable and have a key absent from the cache), `repair`, `replan`, `refuse` |
| F6 | `finalize` is blocked by G1 | `repair`, `replan`, `refuse` |

**F3 executes before it branches.** Advanced (`max_gather_rounds = 0`) never gathers declared
needs, so the adaptive arms are byte-identical to Advanced up to the end of attempt 1, except for
the locator deferral (§9.4). A draft whose surplus declared needs are never read passes without a
gather round. This is an intentional difference from the historical `agentic_rag` loop, which
gathers before it runs (`solver.py:175-178`).

### 5.3 Action contracts

| Action | Input | Precondition | State change | Budget |
|---|---|---|---|---|
| `repair_plan` | Python-built validator feedback | F0; `Q_p` left | new plan candidate → validate | 1 `Q_p` + planner call |
| `replan` | none; Python builds feedback from the triggering observation | `Q_r` ≥ 1 **and** `Q_s` ≥ 1 left; an unresolved failure observation exists | new plan candidate → validate against the original question and history → inherited-obligation check (§6.3) → map. **Accepted:** the old plan is superseded, the new one is activated (§4.2) and continues through the automatic steps of §5.1 (F2 may open before its first attempt). **Rejected** (invalid, unmapped, an inherited obligation dropped, or a duplicate fingerprint, which gives `no_progress`): not activated; the active plan is unchanged; Python re-opens the triggering fork with its legal actions recomputed. | 1 `Q_r` + planner and mapping calls; if accepted, extraction. Its first attempt draws on `Q_s` like every attempt. |
| `gather` | the valid declared needs of the latest attempt that lie inside `A`, are not satisfiable, and have a key absent from the cache | at least one such need; `Q_g` left | extracts the absent keys (locator as in §5.1), activates every key of those needs, and **re-runs the same draft** through sandbox and gates with no LLM call | 1 `Q_g` + retrieval and locator (shared cap) |
| `locate(subset)` | a non-empty subset of the eligible target keys | F2; demand exceeds the remaining cap; remaining cap ≥ 1; no `locate` yet for this plan version | executes the subset's invocations in canonical order under the cap (§5.1). A subset whose demand exceeds the remaining cap is truncated at the cap; the rest are `locator_skipped`. Unchosen targets keep their deterministic NotFound and their snapshots. | locator invocations (shared cap) |
| `solve` | none | F2; `Q_s` left | first attempt of the active plan | 1 `Q_s` (1 solver call) |
| `repair` | active plan, its active facts (§4.2), latest attempt of the active plan | `Q_s` left | new Attempt bound to the plan version; its needs are classified against the same `A` (a repair grants no authorization, §4.2) | 1 `Q_s` (1 solver call) |
| `refuse` | none | always legal | terminal. **Python chooses the reason code** from the latest unresolved observation: `plan_invalid`, `metric_unmapped`, `data_not_gathered`, `facts_missing`, `gates_failed`, `evidence_omitted` (F6), `orchestrator_invalid` (§5.5). F4, invalid draft usage included, maps to `gates_failed`, the code the shared solver gives a draft that never passes (`solver.py:202`). | 0 |

**One solver quota per question (`Q_s`).**
- Every SolutionDraft call consumes one unit of the same question-level `Q_s`: the automatic first
  attempt of any plan version, `solve` at F2, and `repair`. `replan` never resets it.
- Re-runs after `gather` or after activation (§4.2) reuse the latest draft. They make no solver
  call and consume no `Q_s`.
- A first attempt never meets `Q_s` = 0. The run starts with `Q_s` = 4, `replan` requires
  `Q_s` ≥ 1, and nothing between an accepted replan and its first attempt consumes `Q_s`.
- Historical `agentic_rag` is unaffected. It never replans, and its loop already makes at most
  `1 + max_repairs` solver calls (`solver.py:150-202`).

**Legality from Decision 4:**
- After a data failure on an authorized requirement, `repair` is legal; it is not banned.
- Approved alternative paths are metric-tree alternatives taken through `metric()`, or replacing a
  direct leaf read with `metric()` of its parent node. Re-deriving a metric by hand is not an
  approved path.
- `gather` is limited to A (§6).
- `replan` must re-pass the validator against the **original** question and history, and keep the
  inherited obligations (§6.3).

### 5.4 Progress

- **Plan fingerprint.** Canonical JSON of the full plan after renaming subquery ids by position,
  including inside `relationships`. This keeps operand order, relationships and operation
  parameters. Any difference makes a different plan.
- `execution_equivalent` (same needs and same solver-visible content) is logged for analysis only.
  It never blocks.
- **Code key.** `(plan fingerprint, visible fact keys, ast.dump(code), claim, needs)`. The visible
  fact keys are the active keys (§4.2). A repeated key sets the `repeated` flag in the observation.
  The same code with new evidence is progress.
- **Activation is not progress.** Activating cached keys earns no progress credit and opens no
  fork. Across replans, progress is decided only by the plan fingerprint (`no_progress`).

### 5.5 Invalid orchestrator output

- An unparseable reply or an illegal action is re-asked **once**, with a Python-built notice. The
  re-ask is counted and budgeted.
- A second invalid output ends the run with `refuse(orchestrator_invalid)`.
- The default action is **never** substituted, because that would mix the two policies.

---

## 6. Evidence authorization

### 6.1 Authorized set A (what may be accessed)

`A` is a set of Gatherer keys `(leaf, ticker, year, scope)` (§4.1). Python computes it for each
validated plan version, in three passes. No pass is applied to its own output.

- **Effective context `C`.**
  - The values recognized in the current question: tickers, years (ranges expanded,
    `refine_questions.py:31-49`), catalog metrics, scope and period.
  - Plus the inherited values that the validator accepted for this plan's `context_refs` (S6).
    S6 returns exactly what the validator accepts (`validator.py:360-469`), with no rule of its
    own:
    - a supported follow-up form: a leading "còn", "thì sao", "công ty/doanh nghiệp/chỉ tiêu
      đó|này" or "năm đó" (`validator.py:67-70`);
    - a referenced turn inside the retained window, a value present in that turn's facts, and no
      override of a stated value (`validator.py:388-427`);
    - a metric after "chỉ tiêu đó/này" **or** in a bare follow-up, one that states nothing beyond
      recognized constraints, markers and filler words (`validator.py:71-73, 238, 362-363`);
    - no `ambiguous_context` issue for that value (`validator.py:460-468`), and a `valid` plan.
  - Only values with catalog labels are inherited (`validator.py:418-420`); a free-text
    `metric_text` carries no label and authorizes nothing.
  - History that is not referenced, outside the window, or rejected contributes nothing.
- **Pass 1, base `A₀`.** Every subquery of the validated plan, as
  `b = (node, ticker, year, scope, period)`, subject to the constraints below.
- **Pass 2, temporal, applied once.** For each `b ∈ A₀`, add `(b.node, b.ticker, y, b.scope)` for
  every year `y` of the interval in `C` that contains `b.year` (only `b.year` when no interval
  contains it). Add `b.year ± 1` only when the question contains an approved relative-period
  phrase (S5). Years added by this pass are never expanded temporally again. The result is `A₁`.
- **Pass 3, formula dependencies.** For each `r ∈ A₁`:
  - every atomic leaf of every alternative of `r.node`, at the years its offsets give:
    `tree.required_leaves(r.node, template, r.year)` (`metric_tree.py:406-430`). This is the same
    union the Gatherer requests (`gather.py:116-122`). Nested offsets accumulate, for example the
    `[t-1]` equity of ROE;
  - for every closing-period leaf `(l, t, r.year, s)` of `r` at offset 0, the key
    `(l, t, r.year−1, s)`. That is exactly the second key `avg_balance(l, t, r.year, s)`
    reads (`helpers.py:258-270`, `gather.py:102-103`). Leaves reached through a formula offset get
    no `avg_balance` offset, and keys added by this step are not expanded again.
- **Finite by construction.** The metric tree rejects cycles, offsets included
  (`metric_tree.py:327-334`). Passes 2 and 3 each run once over a finite input.
- **Constraints on every pass:**
  - tickers come from `C`, not from the plan;
  - the scope is the scope of `C` or the default. It is never widened;
  - the node must apply to the ticker's template.
- **A need lies inside `A`** when every Gatherer key of its expansion (§4.2) is in `A`.
- **New metric × ticker combinations** are possible only through `replan`, which means through
  the validator.
- **Rationale.** In the cases examined, evidence-dependent periods fall inside the stated interval
  or inside ±1 of it, and only when a relative phrase is present. Intermediate results narrow what
  is needed; they never widen authorization.

### 6.2 Without S5 (deferred)

S5 is deferred (§13), so the `± 1` branch of pass 2 is disabled. Pass 3 does not depend on S5:
formula offsets and the `avg_balance` prior-year key stay authorized (§6.1).

**A prior year `y−1` of a stated year `y` falls into one of three classes.** Plan years are
checked by the shared validator in every arm: a plan year must be stated in the question or in an
accepted history turn (`validator.py:411-427`; otherwise `invented_year`), and `refine_question`
reads only explicit years and ranges (`refine_questions.py:31-49`). A plan that adds `y−1` is
rejected (F0) and, unless a repaired plan drops it, refused as `plan_invalid`. The classes concern
keys that a draft declares or a formula requires:

| Class of `y−1` key | Advanced | Fixed and Dynamic |
|---|---|---|
| **Outside `A`:** not stated, not inherited, not reached by pass 3 (for example `fact()` of a flow leaf at `y−1`) | never gathered (`Q_g` = 0); a draft need for it is ungathered (`data_not_gathered`) | unauthorized (§4.2, step 4): never activated or gathered. Alone it is F4: `repair` within the same `A`, or `refuse(gates_failed)`. An authorized unmet or ungathered need still takes F5 or F3 |
| **Formula offset** (`[t-1]`, `derived.yaml:144, 154, 185, 195`) | requested by the initial gather, which asks for every leaf of every alternative at its offset year (`gather.py:116-122`, `agent.py:127-128`) | the same keys: in `A` (pass 3), cached by the same initial gather, active |
| **`avg_balance` prior-year key** of a closing leaf reached at offset 0 | not requested by the initial gather: subquery needs use the default helper `metric` (`solver.py:74`), whose only year is `y` (`gather.py:102-103`). A draft `avg_balance` need is ungathered (`data_not_gathered`) | in `A` (pass 3). A draft `avg_balance` need is ungathered → F3, where `gather` can acquire the key (`Q_g` ≥ 1) |

**System-level difference, not unfairness.**
- The first two classes constrain all arms equally: no arm acquires a key outside `A`. The refusal
  code differs: `data_not_gathered` in Advanced, `gates_failed` through F4 in the adaptive arms.
- The third is a legitimate adaptive acquisition opportunity (H2). It is authorized by an existing
  helper dependency, not by a relative phrase, and it is kept: removing it would remove a supported
  financial QA capability to simplify the comparison.
- Fixed and Dynamic have it equally (same `A`, same `Q_g`), so the opportunity match of §9.4
  holds. Against Advanced it is part of the system-level difference, like every other `gather`,
  and it is reported as such.
- Classification and refusal mappings are those of §4.2, §5.2 and §9.2.

Approving S5 later would add `y ± 1` to `A₁` for the adaptive arms only, Fixed and Dynamic
equally. The Fixed-versus-Dynamic match would hold, and the gain would belong to the system-level
Advanced-versus-Dynamic difference.

**Financial QA limitation.** Questions that compare a period with the previous one without stating
it (year-on-year change of a flow item such as revenue or net profit) are a core financial QA
class, and the YAML defines no growth metric. When the prior year is outside `A`, every arm refuses
them. They are refused, not answered wrongly, but neither H1 nor H2 can be tested on them (§12,
item 15). Prior years reached through a formula offset or the `avg_balance` key remain
supported.

### 6.3 Evidence obligations (what must be established)

- **Obligations.** Python derives them from the original question and from `C_q⁰`, the inherited
  values the validator accepted for the **first** validated plan (S6, §6.1):
  - `T_q`: tickers stated in the question or in `C_q⁰`;
  - `Y_q`: years stated in the question (ranges expanded) or in `C_q⁰`;
  - `M_q`: catalog-recognized metrics of the question or in `C_q⁰`;
  - the stated or inherited scope and period.
- **Field-level coverage** is enforced for every plan version by the existing validator
  (`agent.py:150`, `validator.py:526`). As a result, `replan` cannot remove a stated ticker, year
  or metric.
- **Inherited obligations across replans.** A later plan version must still cover every value of
  `C_q⁰`, either stated or inherited through a validator-accepted `context_ref`. Python checks this
  after validation, and a plan that drops one is rejected (§5.3). The validator already rejects a
  follow-up that silently drops a company or year its history depends on (`validator.py:379-383`);
  this check extends the rule to metric, scope and period. History outside `C_q⁰` never becomes an
  obligation.
- **Not derivable with current interfaces:**
  - combination-level obligations ("metric M for ticker T");
  - roles (selection metric versus target metric);
  - conditions, thresholds and selection direction.

  The plan's `Operation` has only four values (`schemas.py:10`), and its descriptions are untrusted
  free text.
- **Across replans:** the G1 baseline `B` is carried over (§7). Removing a condition or threshold
  through replan is **not detected**. This is a documented limitation (L2).

### 6.4 Negative caching (unchanged mechanism)

| Outcome | Deterministic? | Policy |
|---|---|---|
| NotFound (`no_row`, `no_chunk`, `no_period_column`), ReportMissing, NotApplicable, UnknownTicker | yes | cached for the question |
| Ambiguous, Conflict, BlankValue, UnitUnknown | yes (the LLM must not resolve them) | cached; terminal for acquisition |
| Locator "not found" or `REJECTED:<check>` | LLM output plus deterministic checks | cached; asking again would only resample |
| `llm_fallback_error:*`, `llm_fallback_unparsed` (`llm_fallback.py:200-203`) | transient | cached; made visible through S2; counted. No retry, so the shared retry policy is kept. |
| `locator_skipped` | budget-dependent | recorded per invocation against the full key; the target stays eligible for a later plan version's F2 while the cap remains and it is active there (S3, §5.1) |

---

## 7. Guard G1: anti-regression against evidence omission

**Scope.** G1 is an **anti-regression guard against evidence omission during adaptive repair**.
It is **not** a semantic completeness guarantee, and it gives no value-lineage guarantee.
Evidence accessed earlier is not necessarily required evidence.

### 7.1 What a failed attempt leaves (verified)

| Execution path | Trace | Identity of the failing requirement |
|---|---|---|
| `MissingFact` or `MetricUnavailable` | **discarded.** The child sends only the class name (`sandbox.py:386-391`). | not returned. The solver reconstructs it as "declared needs still unmet" (`solver.py:180`, `gather.py:71`). That can be several needs, or none when an undeclared fact was read (`UNDECLARED_DATA`). |
| Other exception, timeout, process died, trace overflow | none | none |
| Static rejection, malformed draft | none (a malformed draft has `needs=()`) | none |
| Gate failure | complete in `ExecutionResult`, but **not kept in `Attempt`** | not applicable |
| Passed | complete | not applicable |

For every attempt, the orchestrator always has `code`, the declared `needs`, `gathered`,
`problems`, `status` and `ungathered`. Keeping partial traces would change the sandbox protocol,
which is part of the calculation core. That is out of scope.

Observed while checking, pre-existing and left unchanged: a template-inapplicable
`MetricUnavailable` is classified as a data failure. The shared `Attempt` keeps that; the adaptive
fork classification sends the inapplicable need to F4 as invalid draft usage (§4.2, step 0).

### 7.2 Definition

- **Baseline `B`.** The union of the **declared** needs of every earlier attempt in the run,
  failed attempts included. It is restricted to `M_q × T_q × Y_q × scope` (inherited values
  included, §6.3), at node level, and carried across replans.
- **When G1 applies.** At `finalize` of any attempt numbered 2 or later, and of any attempt after
  a `replan`. Attempts are numbered across the whole run, not per plan. These states exist only in
  the adaptive arms.
- **Pass condition.** Every `(m, t, y, s) ∈ B` is satisfied by a step of the final trace:
  - a `metric(m, t, y, s)` step. Nested derived nodes of the alternative used record their own
    `metric` step (`helpers.py:209-210`); or
  - when `m` is a leaf, any `fact`, `avg_balance` or `metric` step whose `fact_keys` contain
    `FactKey(m, t, y, s, k)`, where `k` is the period kind of leaf `m` in `t`'s template. A
    `metric()` evaluation of a parent node records the leaf keys its alternative consumed
    (`helpers.py:178-217`). The formula gate accepts leaf reads from the same `fact_keys`
    (`gates.py:286-288`).

  The match is exact on metric id, ticker, fiscal year, scope and period kind. A parent evaluated
  for another year, ticker or scope does not satisfy it. A key read only by a `cross_check` step
  does not count, because that alternative's value is not used.
- **Selection axis.** A selection step's input mapping is recorded frozen, with its keys and
  their order (`helpers.py:155-161, 341, 363`). Its keys fix the axis:
  - **entity axis:** every key is a ticker of `T_q`;
  - **temporal axis:** every key is an integer year of `Y_q`;
  - any other key set (mixed, or a key outside `T_q` and `Y_q`, such as a year written as a
    string) gives the step no axis. It cannot support an exception.

  For a dropped element `e = (m, t, y, s)`, the **candidate key** is `t` on the entity axis and
  `y` on the temporal axis. The **fixed context** is the remaining dimensions: `(y, s)` on the
  entity axis, `(t, s)` on the temporal axis.
- **Selection exception (conditional).** Dropping `e` is allowed only if **all** of the following
  hold for one `argmax`, `argmin` or `filter_by` step of the final trace:
  1. The candidate key of `e` is a key of the step's input mapping and is not in its output. The
     `filter_by` output is recomputed from the frozen args.
  2. **Context matches.** Each value of the mapping equals, in value and dimension, the result of
     a recorded evaluation of a node of `M_q` whose candidate dimension is that value's key and
     whose other dimensions are the fixed context of `e`.
  3. For the candidate key of `e`, that evaluation is of some node `n` at exactly `(t, y, s)`.
  4. `n ≠ m`. A metric that is both selection and target cannot be dropped.

  This establishes only which candidates entered and left a selection step, along one axis, in one
  fixed context. It does not establish direction, threshold or intent (§7.3, L2, L3).
- **On failure.** `finalize` is illegal and the run enters F6.

### 7.3 Verifiable and unverifiable

| Verifiable with the existing trace | Not verifiable |
|---|---|
| Which node was evaluated for which ticker, year and scope | Value lineage (`Quantity` has none, `units.py:61`) |
| Which leaf keys a `metric()` evaluation consumed (`fact_keys`) | Which operand of the formula a leaf key fed |
| Input and output key sets of selection helpers | Selection direction versus question intent |
| Key–value consistency with an evaluation of the same candidate (equal values collide) | Correct threshold. Provenance permits literals but does not require them. |
| Threshold built from question literals | That the selection metric is the one the question intends |
| | Conditions written as `if` or Python comparisons (not traced) |
| | Membership of `mean`/`median`/`count_if` inputs (unlabelled lists) |

### 7.4 Known failure modes

- **Unnecessary obligations from earlier attempts.** If a later draft excludes a candidate with
  `if` instead of a selection helper, G1 blocks it. This is a conservative false refusal and must
  be measured.
- **Required evidence omitted by every attempt.** Invisible to G1 (L1).
- **L1–L6:**
  - L1: first-draft omission;
  - L2: direction, thresholds and conditions;
  - L3: key–value mislabelling that the mapping check of §7.2 does not see: in a selection step
    that supports no exception (nothing is dropped through it), or where equal values collide;
  - L4: untraced conditions;
  - L5: metrics mapped by the LLM, outside `M_q`;
  - L6: combination obligations that no attempt touched.

**Fairness.** G1 adds no shared verification. It restricts only transitions that Advanced does not
have. Both adaptive arms share it.

---

## 8. Resource budgets and termination

### 8.1 Quotas

| Symbol | Meaning | Fixed and Dynamic | Advanced |
|---|---|---|---|
| `Q_p` | plan repairs (`max_plan_repairs`) | 1 | 0 |
| `Q_s` | solver calls per question, across all plan versions (`1 + max_repairs`, §5.3) | 4 | 1 |
| `Q_g` | gather rounds (`max_gather_rounds`) | 2 | 0 |
| `Q_r` | replans (**new**, in `OrchestratorConfig`) | configurable; initial value 1 (R6). The official value is fixed at the protocol freeze (§10.2) | — |
| locator cap | `max_locator_calls` | 6 | 6 |
| re-ask | per fork, for invalid orchestrator output | 1 (Dynamic only) | — |

### 8.2 Termination proof

1. Python offers only actions whose quota remains, and `refuse` is always legal.
2. Every fork either terminates or consumes at least one unit of `Q_p`, `Q_r`, `Q_s` or `Q_g`, or
   is the single `locate` decision of its plan version (which needs remaining cap ≥ 1).
3. `gather` is legal only when a key is absent from the cache, and the cache only grows.
4. A rejected or duplicate plan consumes `Q_r`. Only accepted plans are activated, so there are at
   most `1 + Q_r` plan versions.
5. Every SolutionDraft call consumes the one global `Q_s`, the automatic first attempts included,
   and `replan` requires `Q_s` ≥ 1 (§5.3).
6. The automatic steps are finite for each plan. Each activation re-run (§4.2) activates at least
   one key of the finite set `A`, and active keys only grow within a plan version.
7. An invalid orchestrator output is re-asked at most once, then the run terminates.

Therefore, counting:
- forks whose action consumes `Q_p`, `Q_r`, `Q_s` (`solve`, `repair`) or `Q_g`: at most
  `Q_p + Q_r + Q_s + Q_g`;
- `locate` decisions: at most one per plan version, so at most `1 + Q_r`;
- one terminal fork.

So forks ≤ `Q_p + 2·Q_r + Q_s + Q_g + 2`, and decision calls ≤ 2 × forks. Solver calls ≤ `Q_s`
for the whole question, across all plan versions.
`LlmUnavailable` ends with `error`. A fork that has only `refuse` ends automatically, with no LLM
call.

### 8.3 Logical calls and resources

| Resource | Bound | Observed by |
|---|---|---|
| Planner calls (QueryPlan) | ≤ 1 + `Q_p` + `Q_r` | `StageCounter` by schema (`experiment.py:64-90`) |
| Mapping calls (MetricChoices) | ≤ 1 per plan version | same |
| Solver calls (SolutionDraft) | ≤ `Q_s`, across all plan versions | same |
| Locator calls (PointerAnswer) | ≤ 6 invocations (one per document, §5.1) | same; `CappedLocator`. Adaptive arms (R8-A1): `CappedLocator.calls` recorded as `telemetry.locator_calls`, a strict int ≥ 0 counting started invocations (no provider call, failed or raised included; `locator_skipped` excluded; 0 when the locator is disabled or no Gatherer exists), on the run and the error path; never derived from `LeafLog.tool`, provider calls or usage. Advanced and legacy records do not carry it |
| Orchestrator calls (new schema) | ≤ 2 × forks | same: a new schema appears automatically |
| Retrieval calls | ≤ 2 × leaf requests (primary report plus next-year report) | `RetrievalCounter` |
| Provider requests | ≤ 2 × logical calls (`max_retries = 1`, `llm.py:46`) | **not observable** |
| Tokens | no hard cap; measured from provider usage | `TokenUsage`; cached tokens are not separated |
| Time | per request ≤ timeout × 2; sandbox timeout; no per-question deadline | `telemetry.seconds` |

### 8.4 Research validity versus production hardening

Research validity requires:
- identical retry settings in every arm;
- per-stage logical calls and tokens;
- cost reported as a **lower bound**, because provider retries are invisible;
- latency reported with the confounders listed in §9.5.

Production hardening is out of scope: `max_tokens` and per-question caps, deadlines and
cancellation, retry visibility, and sandbox memory limits on Windows (`sandbox.py:29-32`).

---

## 9. Experimental arms and controlled variables

### 9.1 Arms

| Arm | Preset | Policy | Role |
|---|---|---|---|
| Advanced RAG | `advanced_rag` (unchanged, 0/0/0) | fixed pipeline | primary baseline |
| Fixed Adaptive RAG | `fixed_adaptive_rag` (1/3/2, `Q_r` as above) | Python default (§9.2) | experimental control |
| Dynamic Agentic RAG (E2) | `dynamic_agentic_rag` (1/3/2, same `Q_r`) | LLM orchestrator over O1 | proposed method |

- **Primary comparison:** Advanced versus Dynamic.
- **Fixed versus Dynamic** explains the contribution of dynamic orchestration, under matched
  opportunities.
- **Historical `agentic_rag`.** The preset is kept, unchanged and runnable (§11.2). It is not an
  arm.
- **Config placement.** `AgentConfig` gets no new field. `OrchestratorConfig` (`policy`, `Q_r`,
  re-ask limit) exists only for the two adaptive arms, and only their records carry it. Every
  manifest records an `orchestrator` key, `null` for Advanced (manifest version 4, §10.5);
  Advanced records are unchanged. The two adaptive configs differ only in `policy`.

### 9.2 Fixed default policy

At each fork, Fixed takes the **first legal** action in the preference order below. `refuse` is
always last and always legal, so the policy is a total, deterministic function. When the
preferred action is unavailable (no quota left, or prohibited by §5.3, §6 or §7), the next one is
taken.

| Fork | Preference order | Relation to the historical `agentic_rag` loop |
|---|---|---|
| F0 | `repair_plan` → `refuse(plan_invalid)` | same (`agent.py:150-168`). Missing fields after a valid plan stay terminal (`plan_invalid`). |
| F1 | `refuse(metric_unmapped)` | same (`agent.py:108-119`) |
| F2 | `locate(all eligible targets)`, executed in canonical order and truncated at the cap (§5.1) → `solve` | same sequence of `(key, document)` locator invocations and the same outcomes as the inline mode, which locates each leaf right after its deterministic search, in canonical order, until the cap. Retrieval calls are equal because rankings are reused (S3). **Call interleaving differs** (locator deferred). |
| F3 | `gather` → `repair` → `refuse(data_not_gathered)` | historical gathers *before* running, and gathers unauthorized needs too. **Differences:** execute-first, and authorization (§6). |
| F4 | `repair` → `refuse(gates_failed)` | same. An unauthorized-only data failure also arrives here (§4.2, step 4), where the historical loop gathers the need |
| F5 | `refuse(facts_missing)` | same (`agent.py:140`). F5 follows §4.2, step 2; its differences from `Gatherer.unmet` are listed in §4.2. |
| F6 | `repair` → `refuse(evidence_omitted)` | **new** (G1) |

### 9.3 Variables

- **Independent variable.** The arm. Between Fixed and Dynamic, it is **only** the policy function
  `choose(state, legal_actions)`.
- **Shared by Fixed and Dynamic:**
  - the forks and the state machine;
  - O1 state;
  - legality (§5.3), authorization (§6) and G1 (§7);
  - quotas and termination (§8);
  - Python-chosen refusal codes;
  - the content of each `gather`, determined by the same Python function.
- **Shared by all arms:**
  - model, temperature and seed (recorded);
  - retriever mode and instance;
  - corpus snapshot, BM25 and Chroma indexes;
  - semantic fingerprint, metric tree, gates and sandbox;
  - default scope and locator cap;
  - shared-stage prompts, byte-identical up to the first adaptation;
  - the question set;
  - one process per arm, run in the same order.

### 9.4 Budget fairness and causal attribution

**Fixed versus Dynamic is opportunity-matched.** The arms have equal quotas for every shared action,
equal legality, the same G1 and the same termination. Dynamic additionally spends orchestrator
calls. Their count and tokens are always reported. **Equal quotas are not equal compute.**

**Compute matching** cannot be fixed before the run. The analysis reports:
- per-question cost distributions and cost-normalized outcomes;
- a **descriptive** truncation analysis under common cost ceilings. It uses the per-call usage
  sidecar written for every arm (approved in principle, §13), so the Advanced records stay
  unchanged.

A truncated run is **not** a run under that budget: a policy that knows its budget behaves
differently. Truncation results are never presented as a compute-matched experiment.

**Limits of causal attribution:**
- Fixed versus Dynamic combines three effects:
  1. better choices;
  2. access to actions that the default never picks: `replan` after a solve failure, and
     `gather`/`repair` at F5;
  3. extra compute.

  The design does not separate (2) from (1).
- The default policy is one particular fixed policy, not the best fixed policy.
- Advanced versus Dynamic is a system-level comparison. It is attributed to orchestration only
  through the Fixed arm, and interaction effects remain.
- One run per arm, with LLM nondeterminism: the policy effect cannot be separated from sampling
  variance without repeated runs. Repeated runs are a separate paid decision.
- Action, fork and recovery statistics (§10.5) are **descriptive**. They show what each arm did,
  not why an outcome differed, and are never presented as causal evidence.

### 9.5 Remaining confounders

1. Action usage differs between Fixed and Dynamic (§9.4, effect 2).
2. Retrieval timing: the same content per gather, but in a different order, so different locator
   cap slots are consumed.
3. Prompt identity with Advanced holds only until the first deterministic NotFound that has
   documents, because the adaptive arms defer the locator.
4. Latency: shared GPU, cold start, other processes on the host.
5. Shared defects (L1–L6) may occur at **different frequencies** in different arms, because
   adaptive arms produce more drafts, under failure feedback.
6. Development bias in shared components (§10.1) may not affect the arms equally. For example, the
   adaptive arms read more alternative-formula operands, which were tuned less on Gold100.

---

## 10. Evaluation integrity

### 10.1 Gold100 is a development-exposed benchmark

The audit establishes that Gold100 (`official_gold.jsonl`, 100 questions) influenced the
development of shared components:
- **Extraction** was gated on gold operand scores: 663 operand requests, 642 correct
  (`2026-11-12-retrieval-guided-extraction.md:515`; commits 97a67f0 and c34969a).
- **Semantic layer:** findings F4, F6 and F7 came from a gold run and from the gold
  `gold_documents` labels, and the date notations were designed to cover the gold set's 15 date
  mentions (`2026-11-27-semantic-layer-design.md:90-93, 889`).
- **pilot20** is a subset of Gold100: an Advanced run on 20 gold questions.
- **This session:** two aggregate probes read the question texts of all 1,012 questions, gold
  included, and printed a few samples. No answers or labels were read. From Phase 0 onwards,
  gold and pilot ids were excluded.

**Classification.** Gold100 is a **development-exposed benchmark**, not an independent held-out
test set.
- **Value kept:** continuity with historical Advanced runs, and comparison between arms under one
  frozen protocol.
- **Reporting rule:** absolute scores are labelled development-exposed and are probably optimistic
  for every arm, though not necessarily equally (§9.5, item 6).
- **Known gaps:** Gold100 has 0 unanswerable questions, so correct abstention cannot be evaluated.
  Its multi_hop and cross_document categories are the same 43 questions
  (`docs/advanced-rag.md:270-273`).

### 10.2 Protocol, frozen before any official run

- **Freeze:** commit, semantic fingerprint, `AgentConfig`, `OrchestratorConfig`, manifest, the
  question set, the metric definitions, the bootstrap seed and resample count, and the analysis
  plan, all recorded before scoring.
- **One official run per arm.** No design iteration after scores are seen. If iteration is
  unavoidable, it is reported, and later results count as development-exposed.
- **Development of the adaptive arms** uses only scripted tests and the 912 non-gold questions,
  for behaviour checks; those questions have no answers. Gold answers are never used to tune
  anything.
- **Metrics:**
  - the existing Advanced RAG evaluation framework, reused unchanged for every arm (§10.5):
    accuracy, false-abstention rate, selective accuracy, wrong-answer rate, coverage, evidence
    and citation metrics, retrieval metrics;
  - cost (§9.4);
  - the observed-access metric (§10.4), descriptive.
- **Statistics:** paired comparisons on the same questions: exact McNemar for correctness, and a
  paired bootstrap confidence interval for each accuracy difference (§10.5). The three arms give
  three pairwise comparisons; Advanced versus Dynamic is primary. With n = 100, power is low and
  only large effects can be detected. This is reported.

### 10.3 Feasibility of a separate held-out set (requires human approval)

No dataset is created or annotated without approval. The options:

- **H1: answer-blind sample from the 912 non-gold questions.**
  - Excludes the 42 pilot-reviewed questions, and every id named in repository documents, specs,
    plans or tests.
  - Annotated by people from the source reports, blind to every system output, with double
    annotation and adjudication. Uses a schema compatible with Gold100 and adds unanswerable
    items, so abstention can be measured. Each evidence or citation metric needs only its own
    annotation (§10.5); a missing one makes only its own metrics unavailable.
  - **Caveat:** these texts were seen in aggregate during design, so the set is answer-blind, not
    text-blind.
- **H2: newly authored questions.**
  - Written by annotators over the same corpus, following a written specification of general
    financial QA types, not ViFinQA patterns.
  - Strongest independence, but higher cost and a risk of distribution shift.
- **Size (rough, paired McNemar, α = 0.05, power 0.8):**
  - about 155 questions to detect a 10-point difference with about 20% discordant pairs;
  - about 470 questions for a 5-point difference with about 15% discordant pairs.

  The dataset proposal would finalize this.
- **Rules for either option:** the set stays outside the repository, is never used for
  development, and its answers are used once, under the frozen protocol.
- **If no held-out set is approved,** every conclusion is labelled development-exposed.

### 10.4 Offline observed-access metric

- **Method:** replay `calculation.code` from each record against a FactSet built from its
  `evidence` (`experiment.py:239-246`). Offline and deterministic, with the **same method for
  every arm**.
- **Validity condition:** the replayed answer must equal the recorded answer. Records that differ
  are excluded and counted.
- **Measures:**
  - access to question-stated candidates for each `M_q` node;
  - key coverage of selection steps;
  - key–value consistency.
- **These measure observed evidence access, not semantic evidence completeness.** They are never
  presented as evidence of question-intent correctness.
- It is approved in principle as a **descriptive** metric (§13). Its final definition is frozen
  with the analysis plan (§10.2). It is not a primary outcome, and no hypothesis is decided on
  it.

### 10.5 Evaluation framework across arms

**Reuse.** All three arms are scored by the existing scorer (`scripts/score_experiment.py`), the
framework of the Advanced RAG baseline. For every gold file without the gold-schema-v2 tag,
validation, metric definitions, verdicts, scoring rules, numerical tolerances (1% and 0.1%,
`summarize`, `:526-559`) and outputs are unchanged. A gold file with the tag is scored by scoring
semantics 2 (R8-A2, below), which keeps the tolerances and every existing unit, verdict and
formula. Scoring reads no system name, and
the scorer validates no system name or reason code: the new systems and the codes
`evidence_omitted` and `orchestrator_invalid` appear in `not_answered_reasons` as they are, so
accepting them needs tests, not a code change. The scorer change (§13) is limited to the items
below. It adds no metric except the bootstrap interval and the initial-retrieval split. R8-A2 adds
no metric. It adds one answer type, two units, one verdict, explicit populations, a scoring scope,
and the paired-abstention count table.

**Manifest version 4 (provenance, A1).**
- Every arm writes version 4. The manifest gains one key, `orchestrator`: the `OrchestratorConfig`
  of an adaptive arm, `null` for Advanced. It enters `manifest_id` (`experiment.py:375`) like
  every other key.
- **Orchestrator schema (version 4 only).** The `orchestrator` value is validated against the
  manifest's `system` before any equality or provenance-binding check:
  - `advanced_rag` and the historical `agentic_rag`: the key is present and its value is exactly
    `null`. A missing key, `{}`, `false` or a mapping is refused.
  - `fixed_adaptive_rag` and `dynamic_agentic_rag`: a mapping with exactly the
    `OrchestratorConfig` fields (`policy`, `Q_r`, re-ask limit), each of its exact type and within
    its bounds. `Q_r` and the re-ask limit are non-negative integers, never booleans or floats.
    Nothing is filled from defaults, coerced or ignored.
  - `policy` must be the system's own: the Fixed default policy for `fixed_adaptive_rag`, the LLM
    orchestrator for `dynamic_agentic_rag`. A swapped, unknown or missing policy is refused.
  - A version-4 manifest whose `system` is missing or not one of these four is refused: its
    orchestrator contract is undefined.
  - **One strict reader** serves both boundaries, the runner binding and the scorer. It follows the
    existing reader of recorded planner settings, `recorded_paraphrase_settings`
    (`config/settings.py:88-106`: exact fields, exact types, bounds, a `ValueError` naming the
    problem), and the scorer imports it without the agent package, as it imports that one
    (`score_experiment.py:63`). Field names and policy values are left to the builder (§14).
- **Runner binding.** In `_bind_to_manifest`, after the version check (`experiment.py:403-406`)
  and before the equality checks (`:410-417`), the recorded block is validated as above. It must
  then equal the runner's own `OrchestratorConfig`, `null` for Advanced and legacy. A runner cannot
  bind to a manifest of another policy, `Q_r` or re-ask limit. Resuming a version-3 run is refused
  by the existing check (`run_experiment.py:223-227`).
- **Scorer validation.** `SUPPORTED_MANIFEST_VERSIONS` becomes `(1, 2, 3, 4)`, and any other value
  is refused, as now (`score_experiment.py:390-392`). For version 4 the schema check runs next to
  the planner-settings check (`:393-400`), before the manifest-id, fingerprint and identity checks
  (`:401-418`). The validated block then joins the identity that no record may contradict
  (`_manifest_identity`, `:358-365`; check at `:413-418`). An Advanced record has no
  `orchestrator` field, which compares equal to the required `null`.
- **Versions 1–3 unchanged.** The orchestrator contract applies to version 4 only. Version 1–3
  manifests are validated, labelled and refused exactly as now, and an `orchestrator` key in one
  is ignored, as unknown keys are today. The only test changes are the current-version exceptions
  of §11.1.

**Comparability (existing rules, guarded version check, A2).**
- Runs of different manifest versions are refused, as now (`check_comparability`, `:474-479`), so
  version-3 and version-4 runs are never mixed.
- After the existing mixed-version rejection, take the common version once. The planner-settings
  comparison applies only when `version is not None and version >= PLANNER_MANIFEST_VERSION`
  (`:480`). `_sidecar` returns `None` when there is no manifest (`:379-380`); comparing that value
  directly with 3 would raise `TypeError`. A pair of unmanifested runs still follows the existing
  historical branch: exploratory comparisons are allowed, and official comparisons without
  planner provenance are refused (`:488-494`). There is no new early return that bypasses it.
- This guard does not weaken supported-version validation. A present sidecar still requires an
  exact integer version in `(1, 2, 3, 4)` before any version-dependent validation (`:390-392`).
  `None` denotes an absent sidecar only; a missing/null version inside a present sidecar, a
  boolean, a float, a string or an unsupported integer is refused. Version-3 planner checks stay
  unchanged, and version 4 receives the same checks.
- When both runs are adaptive, their `orchestrator` blocks must be equal except `policy`;
  otherwise the comparison is refused. This is the opportunity match of §9.4.
- **Pairwise.** One invocation still compares at most two systems (`:815`), through the existing
  `paired` and `paired_by_type` (`:655-670`). The three arms take three invocations:
  Advanced–Dynamic (primary), Fixed–Dynamic and Advanced–Fixed. Repeated runs of one system keep
  using `consistency`.

**Paired bootstrap confidence interval (A4).**
- For systems a and b: the difference in `answer_accuracy` (b − a) over the answerable questions
  both runs scored, with a 95% percentile interval from resampling those questions with
  replacement, each question's pair kept together.
- Deterministic: a fixed seed and resample count (proposed 10 000), both written in the output and
  frozen with the analysis plan. Standard library only; no new dependency.
- Reported next to `paired`, not inside it, so `paired()` and its pinned output
  (`tests/test_score_experiment.py:212-213`) are unchanged.
- It quantifies uncertainty; McNemar stays the test. Neither replaces a power analysis (§10.3).

**Initial retrieval versus cumulative acquisition (A5).**
- `recall@K` and `precision@K` (`_retrieval`, `:231-241`) pool the ranked lists of **every**
  retrieval call of a record. They measure cumulative evidence acquisition, and an arm that makes
  more calls can raise them mechanically.
- **Initial retrieval quality** is the same metric over the calls of the first accepted plan's
  initial gather (`agent.py:127-128`). No new metric is defined: the existing function runs on a
  prefix of the retrieval log.
- **Telemetry.** A retrieval-log entry records ticker, scope, report year, leaf id and the ranked
  chunk ids (`experiment.py:112-123`), but not the round, plan version or action that made it.
  - Advanced: every call belongs to the initial gather (`Q_g` = 0, no replan), so initial equals
    cumulative by construction. Its records are unchanged.
  - Adaptive arms: the boundary **cannot** be recovered from the current log. The adaptive record
    must mark it, for example as the number of log entries the initial gather made; the field name
    is left to the builder (§14). This is the one instrumentation gap for the distinction, and it
    goes to the implementation plan.
  - Deferred locator invocations make no retrieval call (S3), so they enter neither measure.
- **Reading.** Cumulative recall is always reported with `retrieval_calls` (mean and p95) and cost
  (`summarize`, `:560-596`) for the same arm. A cumulative gain without an initial gain is
  attributed to acquisition, at its reported cost; it is not better retrieval. The retriever is
  shared and is not an experimental variable.
- No other retrieval metric is added. One would need a demonstrated research need and approval.

**Evidence and citation metrics: requirements and availability (R6-5, R7-m1).** Each metric is
decided on its own row. A missing annotation affects only the metrics whose row needs it.

| Metric | Annotation it needs | Record telemetry | `--db` | Historical rule (versions 1–3, no manifest) | Version 4, annotation missing |
|---|---|---|---|---|---|
| `doc_hit` | non-empty `gold_documents` | `sources[].doc_id` | no | records with a source; empty `gold_documents` gives false (`_citations`, `:211-212`) | unavailable |
| `doc_recall` | non-empty `gold_documents` | `sources[].doc_id` | no | records with a source; `null` when `gold_documents` is empty (`:213`) | unavailable, as today |
| `faithful`, `ungrounded_citations` | none | `sources[].chunk_id`, `raw_text` | yes: chunk text | answered records (`:216-228`) | — (no annotation) |
| `citation_correct` | non-empty `gold_documents` | `sources[].doc_id`, `faithful` | yes | answered records; empty `gold_documents` gives false | unavailable |
| `citation_page_precision` | non-empty gold evidence pages (`gold_evidence[].page_ids`, `evidence_pages`, `:127-133`); no evidence group needed | `sources[].chunk_id` | yes: chunk-to-page map | answered records with a source; no gold page gives 0 | unavailable |
| `hallucination_rate` (aggregate) | `answerable` | `faithful` of every answered record | yes | runs where every answered record has `faithful` (`summarize`, `:536-539`) | — (unchanged) |
| `recall@K` | at least one evidence group, each resolving to a page | `retrieval[].ranked` | yes: chunk-to-page map | answerable records with a group (`_retrieval`, `:231-241`); a group with no page counts as a miss | unavailable |
| `precision@K` | non-empty gold evidence pages; no evidence group needed | `retrieval[].ranked` | yes: chunk-to-page map | `null` without a group, through the shared early return (`:234-235`); 0 when groups resolve to no page | unavailable without gold pages; computed with gold pages even without a group |

- **Without `--db`.** `doc_hit` and `doc_recall` are still computed: they read only `sources` and
  `gold_documents`. The other metrics are `null`, as now.
- **Historical scoring is unchanged** (versions 1–3 and runs without a manifest): the historical
  column above, including the cases where a missing annotation scores as a wrong outcome. Historical
  reports are reproduced exactly.
- **Version 4.** A metric whose own annotation is missing is **unavailable** (`null`) for that
  question, as the last column says. Missing evidence groups make only `recall@K` unavailable;
  `citation_page_precision` and `precision@K` stay available when gold pages exist. Missing
  `gold_documents` make only `doc_hit`, `doc_recall` and `citation_correct` unavailable. The
  database metrics need `--db`, as now.

  With its annotation present, a metric keeps its existing definition: a citation outside the
  labelled documents or pages is still wrong. An answered unanswerable item is still counted by
  the hallucination rate.
- **Denominators.** An unavailable value is left out of its aggregate, which `_mean` already does
  for `null` (`:507-509`). Each such aggregate reports its number of available rows, as
  `token_rows` and `cost_rows` do (`:566, :568`). No metric is added.
- **Why version-scoped.** Comparisons never mix manifest versions (`:474-479`), so both sides of a
  comparison follow the same rule.
- **What they measure:**
  - document hit and recall: cited documents against `gold_documents`;
  - citation page precision: cited chunks on a gold evidence page;
  - faithfulness: each cited raw text occurs in its cited chunk (`grounded`, `:198-203`). This is
    string containment; it does not show that the right cell, row or period was read;
  - hallucination rate: answered records that are not faithful or that answer an unanswerable
    item.
- **Limits:**
  - They are computed for answered records only. They are conditional on answering, and are read
    with each arm's answer rate beside them.
  - On Gold100 the labels are development-exposed (`gold_documents` shaped the semantic layer,
    §10.1).
  - Incomplete page labels lower precision: a correct citation from an unlabelled page counts as
    off-page.
  - A held-out set (§10.3) supports each metric only with that metric's annotation in the Gold100
    schema (matrix above): `gold_documents` for `doc_hit`, `doc_recall` and `citation_correct`;
    gold evidence pages for `citation_page_precision` and `precision@K`; evidence groups for
    `recall@K`; the `answerable` label for the hallucination rate and abstention. A missing
    annotation makes only its own metrics unavailable (version 4); each is reported with its
    available-row count.

**Gold schema v2 and scoring semantics 2 (R8-A2).**
- **Selection [B-1].**
  - A gold file in which **any** row carries `schema_version: "vifinqa_gold_evidence_v2"` is
    under the v2 contract. Every row must then carry that exact value, or the file is refused
    (mixed schema).
  - A file in which no row carries the v2 value is scored by semantics 1. Semantics 1 accepts,
    refuses, scores and writes exactly what the scorer did before R8-A2, whatever other
    `schema_version` value it carries. In particular:
    - extra fields (including `gold_answer`) are ignored;
    - unanswerable rows are not unit-checked;
    - an answerable row with an unknown unit (including `VND per share`, `days`, `year`) is
      refused as an unknown unit;
    - an answerable row without `gold_answer_numeric`, `answer_unit` or `comparison` is refused
      as a missing field.
  - There is no flag.
- **Row contract (v2).** It is validated in full when the gold is loaded, before any run is read.
  No check depends on a record [B-3].
  - `answerable` is required and is a strict bool.
  - `evaluation` is required: `scored` or `unsupported`.
  - An `unsupported` row:
    - is answerable;
    - carries `unsupported_reason` in {`ticker`, `boolean`, `compound`};
    - carries a non-empty `answer_text`;
    - carries no answer field (`answer_type`, `gold_answer_numeric`, `answer_unit`,
      `comparison`, `gold_answer`).
  - An unanswerable row is `scored` and carries no answer field.
  - A scored answerable row carries `answer_type` in {`quantity`, `count`, `year`}.
    - `quantity`:
      - `answer_unit` is a v1 unit or a v2 unit of kind quantity;
      - `gold_answer_numeric` is a JSON string or number (not a bool) that parses as a finite
        decimal;
      - `comparison` is valid (below).
    - `count`:
      - `answer_unit` is `count`;
      - `gold_answer_numeric` is as for `quantity` and is also an integer ≥ 0;
      - `comparison` is valid.
    - `year`:
      - `gold_answer` is `{"kind": "year", "value": <JSON integer, not a bool, 1900–2100>}` with
        no other key;
      - none of `gold_answer_numeric`, `answer_unit`, `comparison` is present.
  - **A valid `comparison` [B-3]** is an object with exactly the keys of one mode:
    - `{"mode": "exact_decimal", "rounding": "none"}`;
    - `{"mode": "absolute_tolerance", "tolerance": t, "rounding": "none"}`;
    - `{"mode": "math_isclose", "relative_tolerance": r, "absolute_tolerance": a, "rounding": "none"}`.

    Each of `t`, `r` and `a` is a JSON string or number (not a bool) that parses as a finite
    decimal ≥ 0. Any other mode, key or `rounding` value is refused. These are the rules that
    `matches` already applies, so a gold row that loads can never fail at comparison time.
  - Evidence fields are validated as in v1 (`evidence_pages`) for every answerable row. Other
    fields are ignored.
  - Every refusal names the id and the rule.
- **Units (v2 only).** These are added to the v1 units:
  - `VND per share`: kind quantity, record dimension `money_per_share`, scale 1;
  - `days`: kind quantity, record dimension `days`, scale 1.

  They are exact spellings with no aliases.
- **Verdicts (v2) [B-6].** The gold category takes precedence over the record:
  - an `unsupported` row is `not_evaluable` whatever the record's status or answer, with
    `correct` null and its status and reason kept;
  - an unanswerable row is as v1: `answered_unanswerable` if answered, else `abstained`;
  - a scored answerable row that is not answered (any status other than `answered`, including
    `error`, `refused` and `clarify`) is `not_answered`;
  - a scored answerable `quantity` or `count` row that is answered follows the v1 rule;
  - a scored answerable `year` row that is answered is:
    - `correct` iff `answer.kind == "year"` and the value is an integer (not a bool) equal to
      the gold year;
    - `wrong_value` for a different integer;
    - `unit_mismatch` for any other kind or value type.

    It has no relative error, so it never enters `median_relative_error` or
    `numerical_accuracy_*`.
- **Eligibility.** `not_evaluable` and every population below are computed from the gold alone,
  before any record is read. A record's status or answer, right or wrong, never moves a question
  between populations. A system that returns an unsupported or unexpected answer kind for a scored
  row gets `unit_mismatch`, never `not_evaluable`.
- **Populations and denominators (v2).**
  - Notation:
    - G: the gold rows;
    - A: answerable rows; U: unanswerable rows;
    - N: `unsupported` rows;
    - AE = A \ N, the **confirmatory population**;
    - AEN: the rows of AE whose `answer_type` is `quantity` or `count`.
  - `answer_accuracy`, `false_abstention_rate` and `wrong_answer_rate` are over AE.
  - `selective_accuracy` and `answer_relevance` are over the answered rows of AE.
  - `numerical_accuracy_1pct`, `numerical_accuracy_0.1pct` and `median_relative_error` are over
    AEN (answered rows with an error, for the median).
  - `abstention_accuracy` is over U.
  - Evidence, citation, retrieval and engineering metrics keep their semantics-1 populations
    (unsupported rows included: they do not read the answer).
  - Every quality metric reports its denominator. The summary reports |G|, |A|, |U|, |N| by
    reason, |AE|, |AEN| and the SHA-256 of the sorted AE ids.
- **Paired statistics (v2).**
  - `paired` (exact McNemar), `paired_by_type`, `paired_bootstrap` and `consistency` take the
    frozen AE id list from the gold. They never intersect run ids.
  - Every AE id must have exactly one record in every compared run, or the invocation is refused.
    So the arms are paired on identical ids, and a missing record can never shrink the population.
  - Abstention is reported separately: per run, `abstention_accuracy` over U; for two systems, a
    paired count table over U (both abstained, only a, only b, neither).
- **Runs (v2).**
  - Every run must be manifest version 4.
  - `--allow-partial` is refused.
  - A run missing any gold id is refused.
  - Records whose id is not in the gold are counted per run (`extra_record_ids`).
- **Scoring scope [B-2].**
  - `scoring_scope` is `full` iff every run's set of record ids equals the gold's set of ids.
    Otherwise it is `subset`; for example, an evidence-dependent subset gold scored against
    full-holdout runs.
  - Under `subset`, the paired and consistency labels are `exploratory` whatever the runs'
    provenance, and the Markdown report says so in its first line. The runs' identity block is
    unchanged.
  - Only a `full`-scope invocation can carry the `official` label. An official result also
    requires the provenance bindings below: the frozen gold hash, the frozen AE hash, and the
    frozen question-file hash in every run manifest.
- **Outputs (v2).** These keys are added; none are removed or renamed:
  - `scoring_semantics: 2` and `scoring_scope`;
  - `gold.schema_version` and `gold.sha256`;
  - the `not_evaluable` verdict count;
  - `population`, `denominators` and `extra_record_ids`;
  - the `population` field of the paired outputs, and `paired_abstention`.

  Semantics-1 outputs are byte-identical to before R8-A2.
- **Scoring provenance.** Official scoring records:
  - the scorer commit and the scorer file's SHA-256;
  - the image identity and its dependency lock;
  - the arguments, including the bootstrap seed and resample count;
  - the SHA-256 of every input (gold, run files and their sidecars, corpus) and of every output.

  An official result requires all of these:
  - `scoring_semantics: 2` and `scoring_scope: full`;
  - the gold SHA-256 and the AE-id SHA-256 equal to the values frozen with the protocol;
  - every run manifest's `dataset.sha256` equal to the frozen question-file hash.

  A scorer used from a later commit than the run image may differ from the image's source only in
  the scorer file, apart from this amendment's own spec and plan text. The corpus must be a
  single sealed file: SQLite rollback-journal format with no `-wal`, `-shm` or `-journal`
  companion. Otherwise scoring stops [B-7].

**Action, fork and recovery statistics.** Per-arm counts of forks reached, actions chosen,
re-asks, replans, gathers, and recoveries (an answer reached after a failure observation) come
from the decision log of the adaptive arms. They are descriptive (§9.4): they describe behaviour
and are never evidence of causality. Their aggregation is frozen with the analysis plan.

---

## 11. Regression and acceptance criteria

Unit tests follow `AGENTS.md` §3: `unittest`, deterministic, scripted LLM, no network, GPU,
PostgreSQL or paid calls.

### 11.1 Advanced RAG versus d735b2c

**Golden scenarios**, run at d735b2c with Advanced RAG:
- lookup, change, ROE, `plan_invalid`, `data_not_gathered`, `gates_failed`;
- a retriever stub: found, `TableRetrievalError`, an unknown chunk;
- locator: found, `REJECTED`, `llm_fallback_error`, and seven or more NotFound leaves (so that
  `locator_skipped` is reached);
- fallback to the next-year report;
- `_UsageStub` with and without usage;
- an exception;
- `facts_missing`, `metric_unmapped`, `clarify`, `llm_unavailable`.

**Each scenario stores:**
- the canonical record JSON;
- the `(schema, prompt)` sequence from `ScriptedLlm.prompts`;
- the retrieval log.

**Comparison rules:**
- **Exact equality, except `telemetry.seconds`.** That is the only field shown empirically to
  differ between two processes (`PYTHONHASHSEED` 1 and 987).
- **Two semantic regimes.** The manifest is built from the same fixture at both commits. S5 is
  deferred (§13), so this implementation is accepted under R0; R1 applies only if S5 is approved
  later.
  - **R0, frozen semantics (S5 not applied).** `semantic_fingerprint` is compared for equality like
    every other field. The manifest must be equal except for the `code` block and the version-4
    changes: `manifest_version` (3 → 4) and the added `orchestrator` key, `null` for Advanced
    (§10.5).
  - **R1, S5 approved and applied.** One assertion per golden is **replaced, not dropped**: its
    `semantic_fingerprint` must equal the value the approved change gives the layer that golden
    uses, pinned in the test (runtime or fixture, below). The manifest's `semantic` block must
    equal the expected block pinned with it: `fingerprint`, `version`, and an unchanged
    `vocabulary_chars` (`experiment.py:354-355`). Every other record field, and the rest of the
    manifest except the `code` block and the version-4 changes, must be equal to the d735b2c
    goldens. This proves that only
    the fingerprint, and the version if the encoding changed, moved.
- **Manifest id.** Golden records are produced by a runner without a manifest, so `manifest_id` is
  `null` at both commits (`experiment.py:455, 491`). A record's manifest id hashes its manifest,
  the `code` block included, so it could not be equal across commits. The manifest itself is
  compared by the rule above, and the binding tests check the id (§11.9).
- **Two kinds of fingerprint.**
  - **Runtime fingerprint:** `default_layer()` over the shipped `config/metrics`,
    `config/semantic`, the company list and the ticker templates. Records and manifests carry it
    (`experiment.py:354, 492, 561`). No existing test pins its value; tests compute it from the
    loaded layer (`tests/test_agent_experiment.py:468, 741-744`). Under R1 its new value is
    `F_run_new`, issued by the approved `check`.
  - **Fixture fingerprints:** layers built inside tests. `test_golden_fingerprint`
    (`tests/test_semantic_fingerprint.py:152-178`) combines synthetic metrics with a **copy of the
    shipped `config/semantic`**, so an S5 edit there changes its pinned value even when the
    encoding does not change. `test_fingerprint_document_encoding` (`:180-216`) is fully
    synthetic; its expected document changes only when the encoding changes.
  - Each golden scenario records which kind of layer it loads. R1 pins the expected value per
    kind.
- **Pin updates under R1 (exhaustive).**

  | Pin | Changes when | Update |
  |---|---|---|
  | `tests/test_semantic_fingerprint.py:178` (fixture fingerprint) | always under S5, because the fixture copies `config/semantic`; also on an encoding change | re-pin to the fixture's new value |
  | `SEMANTIC_FINGERPRINT_VERSION` (`src/semantic/layer.py:42`) | only if S5 adds a field to the fingerprint encoding | 1 → 2, as the comment at `tests/test_semantic_fingerprint.py:175-177` requires |
  | `tests/test_semantic_fingerprint.py:173-174` (document and constant version) | with the version bump | 1 → 2 |
  | `tests/test_semantic_fingerprint.py:216` (expected encoding document) | with the version bump | the new field and version |
  | `tests/test_agent_experiment.py:745` (`manifest["semantic"]["version"] == 1`) | with the version bump | 1 → 2 |
  | Golden records and manifest `semantic` blocks | always under S5 | the pinned R1 values above |

- **Current-version migration exceptions for manifest v4 (both regimes).** These are changes to
  expected current-version metadata, not permission to weaken a test:
  - `tests/test_agent_experiment.py:741` (`manifest["manifest_version"] == 3`) changes to 4.
  - `tests/test_score_experiment.py:608` (`MANIFEST_VERSION == 3`) changes to 4. The preceding
    assertion at `:607`, `(identity.manifest_version, identity.paraphrase) == (3, PLANNER)`, still
    tests a historical v3 fixture and stays unchanged.
  - Current-version manifest builders that use `MANIFEST_VERSION`, including `bound()` and
    `BOUND` (`tests/test_agent_experiment.py:377-388`), gain the required `orchestrator` metadata:
    explicit null for Advanced/legacy, or the valid arm-specific object for an adaptive fixture
    (§10.5). Expected current-version manifest shapes and hashes may be updated for exactly that
    addition and the version bump. Existing config, model, sampling, planner and semantic values
    are preserved; ids are recomputed from the full manifest, never hard-coded to bypass binding.
  - Tests that already compare current-version metadata with `MANIFEST_VERSION` (for example
    `:1209`) keep that assertion. A fixture does not become historical merely because it was
    written before this amendment.
- **Historical fixtures and substantive assertions.** Explicit v1–v3 fixtures and their expected
  versions, labels, scores, refusals and identity checks stay unchanged, including
  `tests/test_score_experiment.py:602-611, 613-669` except the current-writer pin at `:608` above.
  Historical resume-refusal cases (`tests/test_agent_experiment.py:544, 1233`) stay historical.
  Do not promote their versions to 4 or add required v4 metadata to them.
- **Existing tests.** Apart from the semantic pins above and these current-version metadata/fixture
  exceptions, the manifest-binding, resume and scorer tests pass without modification. Their
  substantive rejection and provenance-binding assertions stay intact: a changed fingerprint
  changes the manifest id (`tests/test_agent_experiment.py:749`), and model, config, planner,
  fingerprint or manifest-id contradictions are still rejected. New v4 cases supplement those
  assertions. No old rejection is removed, skipped or converted to acceptance. The later
  implementation must audit the migration test by test against this allowlist.
- **Any other difference fails the test.** It is investigated; no exclusion is added without
  approval.

### 11.2 Historical `agentic_rag`

The same golden procedure applies to its preset at d735b2c. The preset stays runnable, and its
records must be identical.

### 11.3 Semantic provenance (three layers)

1. **Behavioural compatibility:** under R0, goldens are equal, `semantic_fingerprint` included.
   Under R1, goldens are equal on every field except `semantic_fingerprint`, which must equal the
   pinned value for its layer kind (§11.1).
2. **Semantic configuration change (S5 only; deferred, §13).** If it is reopened:
   - separately approved;
   - the S5 phrase list is part of the fingerprint document, so any change to it changes the
     fingerprint;
   - the phrases do not enter `vocabulary_block` (`prompts.py:63`), so shared prompts and
     `vocabulary_chars` are unchanged;
   - `check` is run and a new fingerprint is issued;
   - tests prove that Advanced does not read the new YAML part;
   - old and new fingerprints are never mixed in a resume or a paired comparison.
3. **Provenance integrity:** the manifest binds the runtime fingerprint (the d735b2c value under
   R0, `F_run_new` under R1), and the existing binding tests pass unmodified (§11.1). The R0
   goldens keep the d735b2c fingerprint; R0 and R1 records are never mixed.

### 11.4 Fixed versus scripted Dynamic (isolation contract)

**Setup.** A scripted orchestrator that always returns the Fixed default action. Its decision calls
get a usage stub.

**Permitted differences** (exhaustive):

| Field | Permitted difference |
|---|---|
| `system` | `fixed_adaptive_rag` versus `dynamic_agentic_rag` |
| `orchestrator` block | the `policy` value only |
| Decision log entries | `decider` (`python_default` versus `llm`), plus Dynamic's per-decision call index and validity flag. Fork id, legal set, chosen action and observation digest must be **equal**. |
| `telemetry.llm_calls` | Dynamic = Fixed + the number of decision calls |
| `llm_calls_by_stage`, `tokens` | only the orchestrator-schema row; every other row equal |
| `telemetry.seconds` | excluded |
| Manifest | `system` and `policy`, hence `manifest_id`; everything else equal (the `code` block is equal at the same commit) |

**Must be equal:**
- status, reason, text, answer, sources, evidence, retrieval log, calculation, verification;
- the `(schema, prompt)` sequence for every non-orchestrator schema, in the same order.

**Any other difference fails.** Assertions are not weakened to accommodate it.

### 11.5 Fixed versus historical `agentic_rag` (documented differences)

This is informational, not a byte-equality contract. A dedicated test pins each intentional
difference:
- execute-first at F3;
- authorization blocking unauthorized needs: an unauthorized-only data failure goes to F4
  (`gates_failed`), where the historical loop gathers the need;
- locator deferral order (S3);
- F6 / G1;
- the new reason codes;
- the need classification differences listed in §4.2;
- the `fixed_adaptive_rag` system and its orchestrator block.

Scenarios that trigger none of these must give equal behavioural fields.

### 11.6 Guard G1 (synthetic traces and attempts)

| Test | Expected |
|---|---|
| A required candidate is omitted during repair (dropped, no selection helper) | `finalize` blocked → F6 |
| Unnecessary evidence from an earlier attempt, excluded through `argmax`, meeting all four conditions with matching context | pass |
| The same, excluded with `if` | blocked; recorded as a known false refusal |
| Wrong selection direction (`argmin` used for `argmax`) | **pass**; recorded as L2, never claimed as caught |
| Wrong key–value association on the excluded key | blocked |
| Wrong key–value association on a non-excluded key, in a step that supports an exception | blocked (condition 2) |
| The same mislabelling hidden by an equal-value collision | pass; recorded as L3 |
| Mislabelled key in a selection step that supports no exception | pass (the check is not invoked); recorded as L3 |
| Context mismatch: the exclusion step is in another year or scope | blocked |
| Entity selection: `argmax` over a ticker-keyed mapping of one year and scope; the excluded ticker's target dropped | pass |
| Temporal selection: `argmax` over a year-keyed mapping of one ticker and scope; the excluded year's target dropped | pass |
| Year-keyed mapping whose values come from another ticker or scope | blocked |
| Mapping with mixed or unrecognized keys (for example years as strings) | no axis; blocked |
| Missing or incomplete failure traces: `MissingFact` on an undeclared need, timeout, process died, malformed draft | G1 uses declared needs only and never assumes a trace |
| Valid alternative formula path (ROA through `metric()`) | pass |
| Leaf obligation read only inside `metric()` of a parent node, exact key in `fact_keys` | pass |
| The same leaf read through a parent for another year or scope, or only in a `cross_check` step | blocked |
| Leaf obligation read through `avg_balance` | pass for both years' elements |
| Obligations across replan: `B` carried over; a replan that drops a stated ticker | validator rejects the plan |

### 11.7 Fairness, budgets and termination

- **Fairness:**
  - `AgentConfig` is identical for Fixed and Dynamic, and differs from Advanced only in the three
    experimental fields;
  - `OrchestratorConfig` differs only in `policy`, and the scorer refuses a Fixed–Dynamic
    comparison whose `orchestrator` blocks differ in anything else (§10.5);
  - shared-stage prompts are byte-identical across the three arms up to the first adaptation.
- **Budgets:**
  - every LLM call is attributed to a stage, the orchestrator schema included;
  - sidecar totals equal record totals.
  - adaptive records carry the authoritative locator invocation count `telemetry.locator_calls`
    (§8.3, R8-A1), reset per question and kept on the error path; locator invocations are not
    LLM calls and never enter the sidecar.
- **Termination:**
  - two invalid orchestrator outputs → `orchestrator_invalid`;
  - a duplicate plan → `no_progress`, quota consumed;
  - locator errors are cached;
  - sandbox timeout → F4;
  - `LlmUnavailable` → `error`;
  - quota exhaustion → `refuse` with the Python-chosen code;
  - `replan` is illegal when `Q_s` = 0; the first attempt after an accepted replan consumes `Q_s`;
    a rejected replan consumes `Q_r` and no `Q_s`;
  - SolutionDraft calls ≤ `Q_s` across plan versions, under random scripted policies;
  - the fork bound of §8.2 holds under random scripted policies (property test with a fixed seed).
- **Checks:**
  - the full suite (`AGENTS.md` §3 commands), `compileall` and `git diff --check`;
  - no live LLM, GPU or corpus run is part of acceptance.

### 11.8 Authorization, locator, cache and context (scripted)

| Test | Expected |
|---|---|
| Base year, stated range, and `± 1` with an approved S5 phrase | authorized; `± 1` of a `± 1` year is not |
| Nested formula offset (ROE `[t-1]` equity) and the `avg_balance` prior-year closing key | authorized; year `y−2` is not |
| Two eligible targets with three documents each, remaining cap 4 | demand 6 → F2. Fixed locates target 1 documents 1–3 and target 2 document 1; target 2 documents 2–3 are `locator_skipped` |
| Same leaf and year deferred for two tickers; the cap runs out between them | `locator_skipped` attributed to the right full key |
| Deferred key cached by a superseded plan, not active or outside the new `A` | not eligible |
| Deferred location from a snapshot | no retrieval call; same documents, variants and ranking as the deterministic search |
| Question ends with unlocated snapshots, in every terminal state | discarded; nothing reaches the next question |
| Fixed F2 versus the inline mode on the same scripted locator | same `(key, document)` invocation sequence, outcomes and retrieval calls |
| Two needs in one group whose sorted expansions interleave by year, with a shared key | stable concatenation, shared key once; not a global sort |
| Replan whose plan needs keys the old plan cached | activated without extraction; no `Q_g`, retrieval or locator call |
| Key cached by the old plan but outside the new `A` | not activated; reported as unauthorized |
| Draft declares a need that becomes satisfiable once its cached, authorized keys are activated | activated; same draft re-run; no LLM call, no quota |
| Need whose first alternative has a NotFound operand and whose second is complete and active | satisfiable; neither unmet nor ungathered; no F5 |
| Need with no complete alternative and all keys cached, plus another need with absent keys | F5 (unmet wins) |
| Need with no complete alternative, a cached non-Found key and an absent key | F3 (documented difference) |
| Nested alternatives: the target's formula uses a derived node whose first alternative is complete and whose second has a NotFound operand | satisfiable; `Gatherer.unmet` reports unmet (documented difference) |
| Missing unused operand at the top level and at a nested level | satisfiable |
| Genuinely unsatisfied formula: every alternative lacks a Found fact at some level, all keys cached | unmet → F5 |
| Recoverable requirement: an absent key whose gathering completes an alternative | F3; after `gather`, the same draft re-runs and passes |
| Conservative recovery: the absent key belongs only to an alternative that still fails | F3, then unmet after `gather` |
| Calculation failure in the first complete alternative (unit mismatch) | not missing evidence; F4 |
| Inapplicable need (node not applicable to the template) | invalid draft usage → F4, never F5 |
| `fact()` need on a derived metric, its expanded leaves all Found | invalid draft usage → F4; nothing activated or gathered |
| `fact()` need on a derived metric, an expanded leaf NotFound | invalid draft usage → F4, not F5 |
| `avg_balance()` need on a flow leaf, both years Found as flow facts | invalid draft usage → F4 |
| `avg_balance()` need on a derived metric | invalid draft usage → F4 |
| Valid leaf access: `fact()` need on a leaf whose key is active and Found | valid and satisfiable |
| Valid closing balance: `avg_balance()` need on a closing leaf, both years active and Found | valid and satisfiable |
| The same `avg_balance()` need with the prior year absent from the cache | F3; after `gather` the draft re-runs |
| Genuine missing evidence: valid `fact()` need whose key is cached NotFound | F5 (`facts_missing`) |
| Mixed: one invalid need and one valid need with genuine missing evidence | F4 (invalid wins); the unmet evidence is still in the observation; no gather |
| `fact()` with a `period` argument that differs from the leaf's period kind, every other declared need satisfiable | `UNDECLARED_DATA` → F4 |
| The same wrong-period call, with another declared need unmet | F5 (`facts_missing`); precedence kept |
| The same wrong-period call, with another declared need ungathered and none unmet | F3; precedence kept |
| Unauthorized-only data failure (a draft declares `fact()` of a flow leaf at an unstated `y−1`), every authorized need satisfiable | F4; no activation or gather; Fixed repairs, then refuses `gates_failed` |
| An unauthorized need plus an authorized unmet need | F5 (`facts_missing`) |
| An unauthorized need plus an authorized ungathered need, none unmet | F3; `gather` acquires only the authorized keys |
| Unauthorized need whose key a superseded plan cached, the only failure | not activated; F4 |
| A repair that declares the same unauthorized need again | still unauthorized; F4 |
| Invalid helper usage on a need outside `A` | F4 at step 0; no authorization check |
| Raw `Attempt.ungathered` for an unauthorized need never requested | lists it (shared computation); the observation lists it as unauthorized, not ungathered |
| Fixed and scripted Dynamic on each unauthorized scenario above | identical classification and fork |
| The scenarios above through Advanced and legacy `agentic_rag` | unchanged records; `Attempt` fields use the shared computation |
| One plan version, flat alternatives, all keys cached: adaptive classification versus `Gatherer.unmet` | the same unmet needs |
| Advanced and legacy `agentic_rag` goldens | unchanged; `Attempt` fields use the shared computation |
| Follow-up whose ticker is inherited through an accepted `context_ref` | ticker in `A` and in `T_q` |
| Bare follow-up that states only a new ticker and inherits the metric | metric in `A` and in `M_q` |
| `context_ref` in a question with no supported follow-up form | validator rejects (`unsupported_context`); nothing inherited |
| History turn not referenced, or outside the window | contributes nothing to `A` or the obligations |
| Replan that drops an inherited ticker or metric | rejected; `Q_r` consumed |

### 11.9 Scorer, manifest and evaluation (scripted)

| Test | Expected |
|---|---|
| Existing scorer tests and current-version runner fixtures | only the current-version pin/fixture exceptions of §11.1 change; historical v1–v3 expectations, `test_paired_counts` (`tests/test_score_experiment.py:208-213`), unsupported-version rejection (`:654-669`) and provenance-binding assertions stay intact |
| Version-4 run of each arm with a valid `orchestrator` key | accepted; scored as before |
| Version-4 manifest without the `orchestrator` key | refused |
| Version-4 record whose `orchestrator` contradicts its manifest | refused |
| Advanced version-4 manifest with `orchestrator: null`, records without the field | accepted |
| Manifest version 5, `"4"` or `True` | refused as unsupported |
| Two historical runs without sidecars (`manifest_version = None`) | exploratory comparison preserved; no `TypeError`; the existing official-without-provenance rejection remains |
| Present sidecar with a missing/null version or version `4.0` | refused by explicit supported-version/type validation; never treated as an absent sidecar |
| A version-3 run with a version-4 run | refused (different versions) |
| Two version-4 runs with different planner settings | refused |
| Two official version-4 runs with equal planner settings | compared; labelled by the existing rule |
| Fixed and Dynamic runs whose `orchestrator` blocks differ in `Q_r` | refused |
| Fixed and Dynamic runs whose blocks differ only in `policy` | compared |
| Runner bound to a manifest with another `orchestrator` block | `ValueError` |
| Advanced or legacy version-4 manifest whose `orchestrator` is missing, `{}`, `false` or a mapping | refused |
| Adaptive version-4 block with a missing or extra field, `Q_r` as `True` or `1.0`, or a negative value | refused, before any equality or binding check |
| `fixed_adaptive_rag` manifest with the Dynamic policy, or the reverse | refused |
| Version-4 manifest with a missing or unknown `system` | refused |
| Version-3 manifest that holds an `orchestrator` key | scored as today; the key is ignored |
| Runner binding with a schema-invalid block | `ValueError` before the equality checks |
| Bootstrap on a fixed paired table with a fixed seed | the same interval on every run; the point estimate equals the `answer_accuracy` difference |
| Bootstrap with no discordant pair | a zero-width interval at 0 |
| Bootstrap with unanswerable questions in the runs | interval over the answerable common questions only |
| Advanced record: initial and cumulative recall | equal |
| Adaptive record with later gather calls | initial uses only the marked prefix; cumulative uses every call |
| New systems and reason codes (`evidence_omitted`, `orchestrator_invalid`) | accepted; listed in `not_answered_reasons` |
| No `--db`, any version | `doc_hit` and `doc_recall` computed; database metrics `null` |
| Version-4 run; empty `gold_documents`, gold pages present, answered with a source | `doc_hit`, `doc_recall` and `citation_correct` unavailable; `citation_page_precision` computed |
| Version-4 run; gold pages present, no evidence group | `recall@K` unavailable; `citation_page_precision` and `precision@K` computed |
| Version-4 run; an evidence group that resolves to no page, other evidence pages labelled | `recall@K` unavailable; `citation_page_precision` and `precision@K` computed |
| Version-4 run; no gold evidence page | `citation_page_precision` and `precision@K` unavailable |
| Every unavailable value above | left out of its denominator; the available-row count is reported |
| The same questions in a version-3 run or a run without a manifest | scored as today, by the historical column (`precision@K` `null` without a group) |
| Version-4 run; citation outside non-empty `gold_documents` | wrong, as today |
| R8-A2: any gold file without the v2 tag (every existing scorer test, golden and historical gold, any other `schema_version` value) | validated, scored and written byte-identically to the pre-R8-A2 scorer (raw `summary.json`, `scores.jsonl` and Markdown); no semantics-2 key |
| R8-A2: semantics-1 legacy acceptance | an extra `gold_answer` on a valid numeric row is ignored; an unanswerable row with any `answer_unit` is accepted; an answerable row with `VND per share`, `days` or `year` is refused as an unknown unit; an answerable row without `gold_answer_numeric` is refused as a missing field (all as before) |
| R8-A2: a file in which some rows carry the v2 tag and others do not | refused |
| R8-A2: each v2 row-contract violation, numeric value, comparison mode, key, tolerance and rounding included | refused at load, before any run is read, naming the id |
| R8-A2: v2 gold with a version-1–3 or unmanifested run; with `--allow-partial`; with a run missing a gold id | refused |
| R8-A2: official version-4 runs scored against a subset of their gold | `scoring_scope: subset`; paired and consistency labels `exploratory` |
| R8-A2: year exact, off-by-one, quantity answer, bool value | `correct`, `wrong_value`, `unit_mismatch`, `unit_mismatch`; no relative error |
| R8-A2: VND per share and days, in and out of dimension | scored by the existing comparison rule; other dimensions `unit_mismatch` |
| R8-A2: statuses `answered`, `error`, `refused`, `clarify` on AE, unanswerable and unsupported rows | AE: v1 verdicts / `not_answered`; unanswerable: `answered_unanswerable` / `abstained`; unsupported: `not_evaluable` |
| R8-A2: scored row answered with a ticker or boolean kind | `unit_mismatch`, never `not_evaluable`; populations unchanged |
| R8-A2: a mixed fixture | every denominator equals its §10.5 population; counts reported |
| R8-A2: paired, bootstrap and consistency | over the frozen AE ids; equal populations; unanswerable and unsupported rows excluded; `paired_abstention` over U |
| R8-A2: v2 file of only quantity and count rows equal to a v1 fixture | every v1 metric value equal |
| R8-A2: the scorer's imports | the standard library and `config.settings` only |

---

## 12. Research limitations

1. Gold100 is development-exposed (§10.1).
2. n = 100 gives low power.
3. There are no unanswerable questions, so abstention cannot be evaluated.
4. multi_hop and cross_document are confounded.
5. One run per arm; the provider may not honour the seed.
6. Compute is not matched; truncation is descriptive (§9.4).
7. Causal attribution between Fixed and Dynamic mixes choice quality, action availability and
   compute (§9.4).
8. Provider retries and cached tokens are invisible, so cost is a lower bound.
9. Advanced equivalence is proven on scripted goldens only; live LLM runs are nondeterministic.
10. G1 limitations L1–L6 (§7.4).
11. Correctness of numerical execution is guaranteed by gates. Provenance is partial: the fact
    must exist, but reading the correct cell is not guaranteed. Question-intent correctness is not
    guaranteed and must be measured.
12. Deterministic frames cover about half of the non-gold questions. The unframed half leans
    towards out-of-catalog single-hop lookups, where orchestration is not expected to help.
13. The pilot was purposive. Its rates and bounds are not generalized.
14. `A` is a bounded superset of what a question needs: it authorizes every formula alternative
    and the prior-year balance of every closing leaf. It limits access; it does not establish that
    accessed evidence is required (§7).
15. S5 is deferred: questions that need a prior year outside `A` (not stated, not inherited, not
    reached by a formula offset or the `avg_balance` key), year-on-year change of flow items
    included, are refused in every arm. A core financial QA class is therefore untested (§6.2).
    The `avg_balance` prior year remains an adaptive acquisition opportunity, reported as a
    system-level difference.
16. Cumulative `recall@K` grows with the number of retrieval calls. It is read with retrieval
    calls and cost, and initial retrieval quality is reported separately (§10.5).
17. Evidence and citation metrics depend on gold document and page labels and on string
    containment, and are conditional on answering. In version-4 scoring a missing annotation
    makes a metric unavailable for that question; historical runs keep today's rule (§10.5).
18. Action, fork and recovery statistics are descriptive, not causal (§9.4).
19. (R8-A2) Answers that are a company or ticker, a yes/no, or a compound of several values are
    not evaluated. Such held-out items are `not_evaluable`, excluded from answer-quality
    denominators and reported by count with each arm's status. Yes/no answers are also unsupported
    by the runtime.
20. (R8-A2) The scorer verifies the answer value, not the entity or period that a selection step
    chose. A correct extreme value reached through the wrong key is scored correct.
21. (R8-A2) Correctness of year, VND-per-share and day-count answers depends on the gold
    conventions (fiscal-year label, basic or diluted EPS, day-count basis, balance averaging),
    which were frozen before annotation.
22. (R8-A2) Subset analyses (for example the evidence-dependent subset) are exploratory by
    construction; only full-scope scoring of the frozen held-out gold is confirmatory.

---

## 13. Open items requiring human decisions

"Approved in principle" means the human accepted the direction. Each such item still needs final
authorization when the specification is frozen (`AGENTS.md` §5).

| Item | Status (R6) | Gate | Needed before |
|---|---|---|---|
| S5: relative-period phrases in the semantic YAML | **deferred**; regime R0; limitation in §6.2 | semantic configuration change, if reopened (R1 and the pins of §11.1) | — |
| S6: validator function exporting accepted inherited values (behaviour-preserving) | approved in principle | final authorization | implementation |
| Backward-compatible scorer extensions: version 4, guarded version check, orchestrator schema and check, bootstrap interval, initial-retrieval split, version-4 annotation availability, tests for the new systems and reason codes (§10.5) | approved in principle | final authorization; scorer change | implementation |
| (R8-A2) Scoring semantics 2: gold schema v2, year, VND per share, days, `not_evaluable`, explicit populations, scoring scope, one confirmatory population for the paired statistics | approved in principle | final authorization (plan Task 17); scorer change | the held-out gold freeze |
| Per-call usage sidecar for all arms | approved in principle | final authorization | implementation |
| Manifest version 4 for all arms (§10.5) | decided in R6 (A1) | final authorization | implementation |
| `Q_r` | configurable; initial value 1 | official value at the protocol freeze | official experiments (implementation is parametric) |
| Offline observed-access metric (§10.4) | approved in principle, descriptive | analysis-plan freeze | official experiments (protocol freeze, §10.2) |
| Held-out dataset H1 or H2 (§10.3) | pending; both options kept | dataset creation and annotation | official experiments |
| Final sample size | pending; needs a justified estimate of the discordant-pair rate (§10.3) | dataset proposal | official experiments |
| Repeated runs | pending | paid-run approval | official experiments |
| Official experiment configuration: model, seeds, bootstrap seed and resample count, question set | pending | protocol freeze (§10.2); paid-run approval | official experiments |
| Durable location of the diagnostic artifacts | pending | human | independent; soon, because `outputs/` is git-ignored |
| `PROJECT.md` capability table looks stale (reported earlier, not edited) | pending | governance edit | independent |

## 14. Left to the builder

These are covered by the implementation plan, not this spec:
- module layout (a new `src/agent/orchestrator.py` is proposed);
- the exact shape of the S1 step functions;
- the observation rendering format;
- the orchestrator prompt and schema name;
- the decision-log field names;
- the output keys of the bootstrap interval and the record field that marks the initial-gather
  boundary;
- the `OrchestratorConfig` field names, the policy values, and the module of its strict reader
  (importable by the scorer without the agent package, §10.5).

Each must satisfy §4–§11.
