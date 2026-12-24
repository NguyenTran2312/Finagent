# Semantic Layer — Design

**Status:** draft for approval, 2026-11-27. Revision R1 (same day) addresses the independent
specification review (REQUEST CHANGES). It adds findings F9–F13 and sections 5.7 and 5.8. The
architecture (approach A), the non-goals and all formulas are unchanged. Revision R2 (same day)
applies the user's decisions:
- period preservation for all period kinds (§5.5);
- clean-tree official benchmarks and token measurement (§5.9);
- fresh-process import tests (T7).

Revision R3 (same day) addresses the second independent review:
- half-year wording is recognized (§5.5);
- the fingerprint covers effective definitions, injected ones included (§5.8);
- the migration of existing context checks is explicit, with complete-plan fixtures P1–P11 (§5.5,
  T2);
- one scope rule in the prompt, with its exception (§5.5);
- no per-call token percentiles (§5.9).

**Branch:** proposed `feat/semantic-layer`, cut from `feat/advanced-rag`.
**Builds on:** the metric tree (`2026-11-10-calculation-core-design.md`), query paraphrasing
(`2026-11-09-query-paraphrasing-design.md`) and the Advanced RAG baseline (`docs/advanced-rag.md`).

## 1. Intent

The semantic layer becomes the single source of truth for Vietnamese financial business semantics:
metric definitions, business descriptions, aliases, formulas, dependencies, business dimensions
(entity, time, report scope), units, constraints and source mappings.

It mirrors how a company splits the work:
- **The Data team** defines and maintains the metrics in YAML. This means Financial Analysts, Data
  Analysts and Analytics Engineers.
- **The AI team** builds question answering on top of those definitions.

**Why now.** In the 20-question Advanced RAG pilot of 2026-11-27, 34 of the 37 failed runs stopped
at the planning or semantic stage. The main causes:
- **Two vocabularies.** The planner and the validator know 6 metrics (`METRIC_CATALOG`). The
  calculation side knows 64 (`MetricTree`). `CATALOG_TO_TREE`, written in Python, bridges the two.
- **Business vocabulary inside Python.** Scope and period terms live in regexes and in prompt text.
- **Silent broadening and false refusals.** These are verified in §3.

**Most important acceptance criterion.** Add a valid metric to YAML that uses only existing
calculation capabilities. Then the planner, the validator, metric mapping and the calculation engine
all use it, with no change to Python or to a prompt template.

## 2. Goals, non-goals, anti-goals

**Goals**
1. `MetricTree` and its YAML stay the metric engine and the metric source. `src/semantic/` is a thin
   facade that gives every consumer one interface.
2. Remove `METRIC_CATALOG` (`src/query_paraphrase/metric_catalog.py`), `CATALOG_TO_TREE`
   (`src/agent/metrics.py`) and the hardcoded metric list in the planner prompt. The planner
   vocabulary is generated from the semantic layer.
3. Model the business dimensions declaratively, within today's data:
   - Entity: `EntityRegistry` and ticker templates.
   - Report scope: consolidated or separate.
   - Time: annual periods, and verified fiscal year-end dates.
4. Add regression tests for every verified defect. Add a test that adds a metric through YAML only.
5. Advanced RAG and Agentic RAG share one semantic layer instance through `build_agent`.
6. Every experiment run records the fingerprint of the semantic inputs it loaded. A resume, a
   consistency measure or a paired comparison never mixes two fingerprints (§5.8).
7. Official benchmarks run on a clean working tree and report the planner's token use (§5.9).

**Non-goals (this phase)**
- Public API, query language, dashboard or admin UI.
- Quarterly or half-year data, industries or sectors. There is neither data nor a request for them.
- The question frame (`2026-11-13-multi-hop-question-frame-design.md`). That is planning. When it is
  built, it consumes this layer's vocabulary.
- Changing how operation cues are detected (`_OPERATIONS`, `_NOT_OPERATIONS`). Example 136
  ("Lỗ chênh lệch tỷ giá") stays a known limitation, because the line item is not a metric.
- Migrating the YAML format (for example, one file per metric).
- Deleting `src/calculation/proposals.py` and `MetricTree.with_derived`. Both become unused at
  runtime; removing them is a follow-up.

**Anti-goals (a failure even if it works)**
- A second metric engine, or a second place where a metric is defined.
- Planning, retrieval strategy or agent state inside `src/semantic/`.
- Any change to an existing financial formula.
- Guessing missing data, such as a fiscal year-end. Falling back to a broader metric or a broader
  scope.
- Refactoring modules this change does not need.

## 3. Verified findings this design acts on

Each was checked against source and data on 2026-11-27 before any change was proposed.

| # | Finding | Evidence | Decision |
|---|---|---|---|
| F1 | Bare "doanh thu" is an alias of no tree node. Only `CATALOG_TO_TREE` (`revenue → net_revenue`) makes it work. | `find_by_alias("doanh thu")` is empty for both templates. | Add `doanh thu` as an alias of corporate `net_revenue`. This keeps today's behaviour. |
| F2 | "LNST hợp nhất" is a catalog metric that maps to `profit_after_tax`. The validator masks metric phrases before it detects scope, so a plan with `scope="consolidated"` for this question is rejected as `invented_scope`. | `validator._facts` applies `_METRIC_PHRASES` before `_SCOPES`. | Scoped aliases (§5.2). |
| F3 | In the bank template, "lợi nhuận sau thuế thuộc cổ đông công ty mẹ" silently resolves to `profit_after_tax`. The shorter alias is contained in the longer one, and the bank template has no parent-share node. | `find_by_alias(..., "bank") == {"profit_after_tax"}`. | Resolve across all templates, longest alias first. If the winning node does not apply to the template, the match is `inapplicable`, which is terminal: no contained alias and no LLM choice (§5.4, F11). |
| F4 | "CFO" is a metric alias (`cfo`), but entity detection reports it as an unknown ticker. In the gold run this sent question 406 to `clarify`. | `FINANCE_ACRONYMS` in `entities.py` lacks it. Metric aliases are not consulted. | A ticker candidate is excluded only when the whole token is a complete metric recognition term (for example CFO, LNST, ROE). A word that only occurs inside a longer term (for example SAN, TIN, VON) stays a candidate (§5.5). F4 amendment (user-approved 2026-11-28). |
| F5 | Costs are mostly printed positive. In 7–28% of documents (by row) they are printed in parentheses. Six formulas wrap these leaves in `abs()`. Financial expenses are in parentheses in 159 documents, some of which may be genuine reversals. | Count over income-statement table chunks of the corpus. | **No change.** The convention is documented in the YAML header and the new `description` fields. |
| F6 | The corpus has annual reports only. In the gold set, 13 questions name a date: 12 name 31/12 and one names 30/09/2017 (HSG, which closes its fiscal year on 30/09). In the corpus, 21 documents end their fiscal year on 30/09, 1 on 30/06 and 1 on 31/10; 261 have no parseable end date. Today every date is refused (`_annual`), which caused the false refusals of questions 18 and 118. | `documents.source_text` contains "kết thúc ngày D tháng M". | A date is an annual closing **only when it equals the verified fiscal year-end of that ticker and fiscal year**. Otherwise refuse (§5.3). |
| F7 | All 24 gold questions that contain "công ty mẹ" use separate statements; all other questions use consolidated statements. The corpus has 929 ticker-years with both scopes, 22 with consolidated only and 19 with separate only. | Gold `gold_documents`; corpus `documents`. | Scope vocabulary moves to YAML with the same terms. The default stays consolidated. A missing scope is refused, never swapped. |
| F8 | `map_metrics` lets the LLM propose and register new derived metrics at runtime (`validate_proposal`, `with_derived`). | `src/agent/metrics.py` lines 101–105. | Remove the proposal path. The LLM may only pick an existing node. Ad hoc arithmetic stays in the solver's sandboxed program (§5.6). |

Findings F9–F13 come from the specification review (R1). Each was reproduced against the code
before the design changed.

| # | Finding | Evidence | Decision |
|---|---|---|---|
| F9 | 9 nodes have a `label_vi` that is none of their aliases. Examples: `days_inventory` "Số ngày tồn kho bình quân", `roe` and `roa` in both templates, `loan_to_deposit`. The draft vocabulary showed `id — label_vi`, so the planner would see labels that the validator and the resolver do not recognize. | `fold_text(label_vi)` against the folded aliases, over all nodes. Adding all labels to the term set causes no clash, within or across templates, and no token equal to a ticker. | One recognition contract (§5.2). The prompt shows exactly the recognized terms. |
| F10 | A plan that drops a question's date passes validation and is answered as an annual figure. Dates are no period label, so `missing_period` cannot fire, and `_annual(None)` is `True`. | `validate_plan` for "Tổng tài sản của HSG tại ngày 30/09/2017…" with `period=None` returns `valid` with no issue. | Dates become period facts in the validator, with the same parser as `period_support` (§5.3, §5.5). |
| F11 | When the plan's metric or alias does not apply to the template, `map_metrics` asks the LLM, which can pick another node. The draft's `resolve_metric → None` kept this path. For example, a bank question about "hàng tồn kho" (corporate only) goes to the LLM. | `src/agent/metrics.py` lines 79–93; `find_by_alias("hàng tồn kho", "bank") == set()`. | `MetricMatch.status`: `matched`, `inapplicable` or `unrecognized`. Only `unrecognized` reaches the LLM (§5.4, §5.5). |
| F12 | A run's manifest identifies code only by commit and a dirty flag. An edit to the metric YAML in an already dirty tree leaves `manifest_id` unchanged, so `--resume` mixes definitions. The scorer pairs systems without comparing anything semantic. | `experiment._git_state`; `score_experiment.load_run` checks one system and one manifest id per file only. | Semantic fingerprint in the manifest and in every record. The scorer enforces it (§5.8). |
| F13 | The draft had `src/semantic` import `EntityRegistry` from `src.query_paraphrase.entities`, while the validator imports `src.semantic`. Importing that module runs `src/query_paraphrase/__init__.py`, which loads the paraphraser, prompts, validator, `refine_questions` and `retrieval.filters`. That is a planner dependency and an import cycle. | `sys.modules` after `import src.query_paraphrase.entities`. `entities.py` itself needs only the standard library and `src.preprocess.cleaner`. | Move `entities.py` into `src/semantic/` unchanged, and keep a re-export at the old path (§5.7). |

## 4. Approaches considered

| | Approach | Trade-off | Outcome |
|---|---|---|---|
| **A** | Extend `MetricTree` in place. Add a thin `src/semantic/` facade, plus `config/semantic/` for dimensions. | Smallest change. The engine is untouched. Adds one small package. | **Chosen** (2026-11-27). |
| B | Put the dimensions inside `MetricTree`. | Fewer modules, but the `calculation` package would own entity, time and scope semantics. | Rejected. It mixes the engine with business dimensions. |
| C | A new YAML format, one file per metric (in the style of dbt or MetricFlow). | Friendlier for many editors. It migrates 64 working definitions without a technical need. | Rejected for now. Possible later, if the metric count grows a lot. |

## 5. Design

### 5.1 Responsibilities

| Component | Owns | Uses the semantic layer for |
|---|---|---|
| **Semantic layer** (`src/semantic/`, `config/metrics/`, `config/semantic/`) | Definitions, descriptions, aliases, canonical ids, formulas and dependencies (through `MetricTree`), dimensions, units, constraints, source mappings, resolution and validation rules. | — |
| Planner (`QueryParaphraser`, `prompts.py`) | Understanding the question, decomposition, the plan (later, the question frame). | The generated vocabulary: metric ids, recognition terms (§5.2), scope terms. |
| Validator (`validator.py`) | Checking the plan against the question; parsing regexes. | Metric ids, recognition terms, scope terms, the date parser, metric terms that are not tickers. |
| Metric mapping (`src/agent/metrics.py`) | Choosing a node for each subquery. | Id lookup, alias resolution, the node listing. |
| Agent (`agent.py`) | Orchestration and refusals. | Period support (§5.3). |
| Retrieval, extraction, calculation | Execution. | Unchanged. They already read `MetricTree`. |

Parsing regexes may stay in Python if they define no business term. Examples: years, operation
cues, follow-up markers, and period labels used only to *recognize* a mention (`_PERIODS`).

### 5.2 Metric definitions (`config/metrics/*.yaml`, parsed by `MetricTree`)

The existing schema stays, with two **optional** keys on leaves and on derived nodes:

```yaml
- id: profit_after_tax
  label_vi: Lợi nhuận sau thuế thu nhập doanh nghiệp
  description: >-            # optional, non-empty string; business meaning, owned by the Data team
    Lợi nhuận sau thuế TNDN của toàn doanh nghiệp (mã số 60), trước khi chia cho cổ đông không kiểm soát.
  aliases: [...]             # unchanged
  scope_aliases:             # optional; each alias also implies a report scope
    consolidated: [lnst hợp nhất, lợi nhuận sau thuế hợp nhất]
  ...
```

- `description` goes into `LeafDef` / `DerivedDef` with default `None`. Validation: when present, a
  non-empty string.
- `scope_aliases` maps a scope id (from `config/semantic/dimensions.yaml`) to a list of aliases.
  They join the alias-uniqueness checks like plain aliases. When one resolves, the result carries the
  implied scope.

**Recognition contract (F9).** A node's *recognition terms* are, after `fold_text`:
- its `label_vi`;
- its `aliases`;
- its `scope_aliases`, each tagged with its scope.

The contract:
- Question text names a metric only through a recognition term. Matching is longest first, over
  whole words, as `find_by_alias` does today. One term set serves the validator, the resolver and the
  planner vocabulary.
- A canonical id is a plan value (`Subquery.metric`), not question text. It is recognized in a
  question only if it is also listed as an alias, as `roe`, `roa`, `ebit` and `cfo` are today.
- The planner vocabulary (§5.5) shows exactly the recognition terms. A term is either shown and
  recognized, or neither.
- A folded term maps to one id per template, and to the same id across templates, whether it is a
  label, a plain alias or a scoped alias (load check 1, §5.4).
- A YAML metric with a label and aliases is therefore recognized and listed without any Python or
  prompt change. This is part of acceptance test T1.

**Scoped aliases (F2, R1).** A scoped alias names the metric *and* states its scope.
- In the vocabulary it is shown with its scope, for example `lnst hợp nhất (scope: consolidated)`.
- The resolver returns the node and the implied scope.
- In the validator, the implied scope counts as a scope stated in the question. The plan must
  therefore set it in `Subquery.scope`; if it does not, the result is `missing_scope` as today.
- For behaviour when scope information conflicts, see §5.5.
- Formulas, codes, dimensions and all existing nodes stay as they are. The only YAML content
  changes are:
  - F1: add `doanh thu` to `net_revenue`;
  - F2: add the scoped aliases of `consolidated_profit_after_tax` to `profit_after_tax`, in both
    templates;
  - any descriptions the Data team supplies (§8, open point O1).

### 5.3 Business dimensions (`config/semantic/`)

**`dimensions.yaml`**: declarative, small.

```yaml
scopes:
  consolidated: {label_vi: Báo cáo hợp nhất, aliases: [hợp nhất]}
  separate:     {label_vi: Báo cáo riêng,    aliases: [riêng lẻ, báo cáo riêng, công ty mẹ]}
periods:
  annual:
    words:   [năm, cả, trọn, tài, chính, fy, full, fiscal, year, annual]   # today's _ANNUAL_WORDS
    phrases: [12 tháng, cuối năm]                                          # today's _TWELVE_MONTHS, _END_OF_YEAR
    explicit: [cả năm, trọn năm, năm tài chính, 12 tháng, cuối năm, fy, full year, fiscal year, annual]
  fiscal_year_end_dates: true     # a date equal to the verified fiscal year-end is the annual closing
```

The `words` and `phrases` terms are exactly today's terms, so behaviour is unchanged
(regression-tested).

`explicit` (R2) lists the phrases with which a question *states* a full year. A bare "năm 2023"
states only a year. These phrases are used for one thing: deciding whether the current question
replaces a period from the conversation (§5.5). They are not period facts. A question such as
"Doanh thu cả năm 2023" is still valid with `period=None`, as today. Entity
definitions stay where they are: `data/code_stock.csv` (`EntityRegistry`) and
`config/ticker_templates.yaml`. The semantic layer composes them; it does not copy them.

**`fiscal_year_ends.yaml`**: verified data only, one entry per ticker and fiscal year.

```yaml
HSG:
  2017: "09-30"
FIT:
  2015: "12-31"
```

- The entries come from a manual, read-only script, `scripts/extract_fiscal_year_ends.py`, in the
  style of `verify_metric_codes.py`.
- The script reads "kết thúc ngày D tháng M năm Y" from `documents.source_text`. It writes an entry
  only when every document of that ticker and year that states an end date agrees. Conflicts and
  unparseable documents go to a report, not to the YAML.
- Per-year entries let a company change its year-end. A missing entry means "not verified". It is
  never inferred from other years, from the calendar or from other companies.
- The Data team reviews the generated file before it is committed.

**Period support** (`SemanticLayer.period_support(period, ticker, year)`) replaces `agent._annual`:

| Plan `period` | Result |
|---|---|
| `None`, or only annual words and phrases plus years | `supported`. Same as today. |
| A date (`D/M/YYYY`, `ngày D tháng M năm YYYY`) equal to `fiscal_year_ends[ticker][year]`, with the date's year equal to `year` | `supported` (annual closing). |
| A date with no verified entry for that ticker and year | `unverified`: refused, *"ngày kết thúc năm tài chính chưa được xác minh"*. |
| A date that differs from the verified entry, or any other period | `unsupported`: refused, with today's message. |

**Recognizing a date.** The plan's `period` counts as a date when all of these hold:
- it contains exactly one date, written `D/M/YYYY` or `ngày D tháng M năm YYYY`;
- once that date is removed, only the connector words `vào`, `đến`, `tại` and `ngày` remain.

Examples: "31/12/2015", "vào ngày 31/12/2015" (question 18), "đến ngày 31/12/2015" (question 118),
"đến ngày 30/09/2017" (question 350).

This recognition is parsing. The connector words and the date regex therefore stay in Python, in
`src/semantic/dimensions.py`. Any other text in the period makes it `unsupported`, as it is today.

**One date parser (F10).** `dimensions.find_dates(text) -> frozenset[tuple[int, int, int]]`
(year, month, day) is the only date recognizer. The validator uses it on the question, on history questions, on `Subquery.period`
and on subquery texts. `period_support` uses it on `Subquery.period`.
- Notations: `D/M/YYYY`, `D-M-YYYY`, `D.M.YYYY` and `[ngày] D tháng M năm YYYY`. The gold set uses
  the first and the last (13 and 2 occurrences). The other two cost nothing and keep a differently
  written date from being dropped silently.
- Recognition is syntactic. An impossible calendar date (for example 31/02/2017) is still a date
  fact, so the plan must keep it, and `period_support` returns `unsupported` for it. It never
  disappears and never turns into an annual question.
- A period containing a recognized date is never `supported` through the annual words. It is
  `supported` only through the fiscal-year-end rule. Otherwise it is `unverified` or `unsupported`
  and refused, never answered with the annual figure.

A date check needs a ticker. A subquery whose ticker is null is already refused by
`_missing_fields`.

### 5.4 Metric resolution (`SemanticLayer`)

```python
class SemanticLayer:
    @classmethod
    def load(cls, metrics_dir=DEFAULT_METRICS_DIR, semantic_dir=DEFAULT_SEMANTIC_DIR,
             registry=None, templates=None) -> "SemanticLayer": ...
    tree: MetricTree                    # the existing engine, unchanged
    entities: EntityRegistry            # src.semantic.entities (§5.7)
    templates: TickerTemplates
    fingerprint: str                    # §5.8

    def metric_ids(self) -> frozenset[str]
    def metric_vocabulary(self) -> list[MetricTerm]      # id, label_vi, aliases, scoped aliases, templates, description
    def resolve_metric(self, text, template) -> MetricMatch          # status, node_id, implied_scope
    def resolve_id(self, metric_id, template) -> MetricMatch         # a plan's canonical id
    def metric_mentions(self, text) -> tuple[MetricMention, ...]     # id, implied_scope, span; longest first
    def find_metrics(self, text) -> set[str]             # ids of metric_mentions(text)
    def metric_phrase_pattern(self) -> re.Pattern        # for masking metric names (validator)
    def is_metric_term(self, token) -> bool              # F4: whole recognition term only
    def scope_terms(self) -> dict[str, tuple[str, ...]]
    def find_scopes(self, text) -> set[str]              # metric phrases masked first, as today
    def period_support(self, period, ticker, year) -> PeriodSupport
    def states_annual(self, text) -> bool                # an `explicit` annual phrase occurs (R2)
```

All methods are stateless functions of their arguments. The layer holds no conversation, history or
plan state (R2).

- **One term index for all templates.** Recognition terms (§5.2) are matched longest first, as
  `MetricTree.find_by_alias` does today.
- **`MetricMatch.status` (F11)** is one of three values:
  - `matched`: the node applies to the template;
  - `inapplicable`: a node is recognized but does not apply to the template;
  - `unrecognized`: no recognition term occurs, or the id is unknown.
- `resolve_metric(text, template)` takes the longest match. If that node does not apply, the result
  is `inapplicable`. It never retries with a shorter, contained term (F3).
- `resolve_id(metric_id, template)` applies the same statuses to a canonical id.
- `inapplicable` is a **terminal semantic rejection**. No later step may turn it into a match: not
  a shorter alias, not another template, not an LLM choice (§5.5).
- **The tree's own validation is unchanged:** schema, references, cycles, offsets, unit inference,
  `expected_range`, and duplicate aliases per template. `SemanticLayer.load` adds these checks:
  1. a folded recognition term (label, alias or scoped alias) maps to one id within a template and
     to the same id in every template where it appears. It is true today, labels included. A label
     repeated among its own node's aliases is one term, not a conflict. A term that is both a plain
     and a scoped alias of the same node is a conflict, because its scope would be ambiguous;
  2. no recognition-term token equals a registry ticker (true today; guards future conflicts);
  3. `scope_aliases` keys are known scopes;
  4. `dimensions.yaml` and `fiscal_year_ends.yaml` schemas: known keys, valid `MM-DD` dates, at
     most one entry per ticker and year, tickers known to the registry.
- Any load error raises with the file, id and reason, at startup. There is no fallback and no
  partial load.
- `python -m src.semantic.check` runs the same load and prints a summary. It is the Data team's
  pre-commit check. The tests call the same function.

### 5.5 Consumers

- **Planner prompt** (`prompts.py`): `build_paraphrase_prompt(..., semantic=None)`.
  - The `{catalog}` block lists `metric_vocabulary()`, one line per node:
    `id [templates]: label_vi; aliases; scoped aliases with their scope`, plus the description when
    present. These are exactly the recognition terms (§5.2).
  - Rule 5 says that `metric` takes the listed id. This sentence is fixed and generic; it names no
    metric.
  - Rule 6 lists the scope terms from `scope_terms()`. Its generic part becomes one instruction with
    one stated exception (R3):
    - a scope word inside a metric phrase does not set `scope`;
    - **unless** the vocabulary lists that phrase as a scoped alias. Then `scope` is the listed
      scope.

    The current example sentence ("cổ đông công ty mẹ" inside a metric name is not a separate
    report) stays, because that phrase is an ordinary alias. No other sentence about scope remains
    in the prompt.
  - Ordinary metric phrases never imply a scope, in the prompt, the resolver or the validator. Only
    `scope_aliases` entries do (§5.2).
  - Rule 10 (follow-ups) gains one generic sentence (R2). If the referenced turn states a period
    and the current question states none, the subquery inherits that period through
    `context_refs["period"]`; the planner never drops it or replaces it with a full year.
  - The rule text stays the same apart from these generated parts, the rule 6 exception and the
    rule 10 sentence. Adding a metric changes only the generated block.
- **Validator** (`validator.py`): `validate_plan(..., semantic=None)`.
  - `METRIC_CATALOG` becomes `semantic.metric_ids()`; `find_metrics` becomes `semantic.find_metrics`;
    `_METRIC_PHRASES` becomes `semantic.metric_phrase_pattern()`; `_SCOPES` becomes
    `semantic.find_scopes()`.
  - An alias's implied scope counts as a scope stated in the question (F2).
  - **Scope conflicts (R1).** Let a subquery's `metric_text` (or, if it has none, its metric
    mention in `question`) resolve with implied scope S:
    - `Subquery.scope` set to T ≠ S: `INVALID` `scope_alias_conflict`. The plan contradicts the
      term, and the agentic repair may fix it.
    - `Subquery.scope` null: `INVALID` `missing_scope`, through today's coverage rule.
    - The question has exactly one metric mention, that mention implies S, and it also contains an
      explicit scope term T ≠ S (for example "LNST hợp nhất trên báo cáo riêng"):
      `needs_clarification` `conflicting_scope`. The question itself is contradictory, and no plan
      can resolve it.
    - With two or more metric mentions, each scope term can belong to a different metric, as in
      "LNST hợp nhất so với lợi nhuận sau thuế trên báo cáo riêng". Coverage, `invented_scope` and
      the per-subquery rule above apply as today.
  - **Dates (F10).** `find_dates` labels join the `period` facts of the question, of history
    questions and of each subquery's `period`, `question` and `search_query`. The existing rules
    then cover dates with no new mechanism:
    - a question date that no subquery's `period` keeps: `missing_period`;
    - a subquery date absent from the question (or from the referenced history turn):
      `invented_period` (or `context_value_not_in_history`);
    - a date in subquery text but not in its `period`: `search_text_conflict`.
  - **Period preservation in follow-ups (R2, all periods).** This rule covers every period fact:
    `_PERIODS` labels (quarters, halves, 6 or 9 months, cumulative) and `find_dates` labels. It
    supersedes the R1 rule that covered dates only. `stated_before` keeps ticker and year only, as
    today.
    - **Half-year wording (R3).** `_PERIODS` gains these patterns, so they become period facts in
      current questions, in history questions and in plan fields:
      - `h1`: "nửa đầu năm", "nửa năm đầu";
      - `h2`: "nửa cuối năm", "nửa năm cuối".

      This is recognition only. The labels are the existing `h1`/`h2`, so a plan that writes "H1"
      for "nửa đầu năm" matches. `period_support` still returns `unsupported` for them; no
      half-year retrieval or calculation is added. Before `states_annual` or the annual words are
      applied to a text, the validator masks `_PERIODS` matches and dates. So "nửa cuối năm" never
      counts as "cuối năm", the end of a full year.
    - **Which history counts.** A subquery *references* turn t when t is a value of its
      `context_refs`, for any field. Only referenced turns can *require* a period to be kept.
      Unreferenced retained turns never require one. They can still make an inheritance ambiguous
      through the retained `ambiguous_context` check (migration table below). A question without a
      follow-up marker consults no history, as today.
    - **The current question wins.** The current question *states a period* when it has a period
      fact or `semantic.states_annual(question)` holds. Then:
      - no history period is required;
      - the current period is checked as above (`missing_period`, `invented_period`);
      - inheriting `period` is `INVALID` `context_overrides_question`. This existing check now also
        fires on an explicit annual statement.
    - **Otherwise the referenced period is kept.** The current question states no period, and a
      subquery references a turn t whose question has period facts P(t). Then:
      - the subquery must inherit it: `context_refs["period"] = t` and a `period` whose labels are a
        subset of P(t). A changed period is `context_value_not_in_history`, as today;
      - a null `period` with no `context_refs["period"]` is `needs_clarification`
        `unresolved_period_context`. It is never read as annual. With `context_refs["period"]` set
        and `period` null, the retained `context_ref_unused` (INVALID) applies instead;
      - every label of P(t) must be kept by some subquery that references t. A partial drop (two
        quarters asked, one kept) is `unresolved_period_context`;
      - a subquery that references two turns with different P(t) and inherits from neither is
        `unresolved_period_context`.
    - **The referenced turn is unknown.** The question has a follow-up marker and states no
      period, no subquery references any turn, and some retained turn has period facts. This is
      `needs_clarification` `unresolved_period_context`: which period to inherit cannot be
      determined, so none is guessed.
    - **Inheriting is not support.** An inherited quarter or half-year goes to `period_support`,
      which returns `unsupported`. The question is refused with today's message, never answered
      with the annual figure. No quarterly or half-year data handling is added.
    - All of this lives in the validator, with the planner's `context_refs` as input. The semantic
      layer contributes only the stateless `find_dates` and `states_annual`.
    - **Migration of existing context checks (R3).** The final status keeps today's rule: `invalid`
      if any issue is INVALID, else `needs_clarification` if any issue is CLARIFY, else `valid`.

      | Existing check | R3 decision | Change |
      |---|---|---|
      | `_bare_follow_up` (gate for metric inheritance) | **Adjusted** | It also masks the `explicit` annual phrases from `dimensions.yaml`, after `_PERIODS` and dates. "Còn cả năm 2023 thì sao?" then counts as bare, and no longer raises `unverified_metric_inheritance` (the "cả" was left over). |
      | `context_overrides_question` | **Adjusted** for `period` | It also fires when the current question states a full year (`states_annual`, after masking). Other fields are unchanged. |
      | `context_ref_unused` | **Retained** (INVALID) | `context_refs["period"]` with a null `period` contradicts the plan itself. `unresolved_period_context` is not added on top of it. |
      | `context_value_not_in_history` | **Retained** | It now also sees half-year and date labels. |
      | `ambiguous_context` (later turns) | **Retained** | When a later retained turn states another value for an inherited field, the antecedent is ambiguous. This is CLARIFY, never a silent change, and it agrees with "ask rather than guess". |
      | `unverified_metric_inheritance`, `unsupported_context`, `context_ref_out_of_window` | **Retained** | Unchanged. |
      | `unresolved_follow_up`, `stated_before` | **Retained** | Ticker and year only. Periods use the new rule. |
      | Coverage: `missing_period`, `invented_period`, `search_text_conflict` | **Retained** | They now see half-year and date labels. |
      | — | **New** | `unresolved_period_context` (CLARIFY), under the conditions above. |

      No existing validator check is replaced or removed. Outside the validator, the only
      replacement is `agent._annual`, which becomes `period_support` (§5.3).
  - `_unknown_entities` drops candidates for which `semantic.is_metric_term` holds (F4): the
    whole folded candidate is a complete recognition term. Registered tickers and the
    unknown-entity clarification for every other candidate are unchanged (F4 amendment (user-approved 2026-11-28)).
  - `None` means `SemanticLayer.load()` with the default directories, cached once per process. The
    public signatures stay compatible.
- **Paraphraser**: `QueryParaphraser(..., semantic=None)` passes the layer to the prompt and the
  validator. `registry` stays accepted. When both are given, they must be the same object.
- **Metric mapping** (`src/agent/metrics.py`):
  - The plan's `metric` is now a tree id, checked with `semantic.resolve_id`. `matched` maps it;
    the `how` value stays `"catalog"`, meaning "id from the plan".
  - If the plan has no id, `semantic.resolve_metric(metric_text, template)` runs (`how="alias"`
    when `matched`).
  - `inapplicable`, from either step, is terminal (F11). The mapping is `how="inapplicable"` with
    `node_id=None`, and the subquery is not sent to the LLM. A plan id that is `inapplicable` is not
    rescued by its `metric_text` either.
  - Only `unrecognized` subqueries go to the existing LLM choice among the nodes that apply to the
    template (`how="llm"`). An LLM choice outside that list stays `unmapped`, as today.
  - The agent refuses `inapplicable` subqueries with reason `metric_unmapped`, as today. The detail
    line says that the metric does not apply to the company's report template, so the record tells
    the two causes apart without a new reason code.
  - Remove `MetricChoice.proposal`, the proposal sentence in the prompt, and the
    `validate_proposal` call (F8). `map_metrics` returns the tree unchanged.
- **Agent** (`agent.py`): `_missing_fields` calls `semantic.period_support`. `_ANNUAL_WORDS`,
  `_TWELVE_MONTHS` and `_END_OF_YEAR` move to `dimensions.yaml`.
- **Factory** (`factory.py`): `build_agent(..., semantic=None)`. It uses the given layer, or loads
  `SemanticLayer` once when none is given, and passes it to the paraphraser,
  `map_metrics` and the agent. Both systems go through `build_agent`, so they share it. `AgentConfig`
  is unchanged. `default_scope` must be a scope id of the layer; this is checked at build time.
- **Experiment runner** (`src/agent/experiment.py`, `scripts/score_experiment.py`): records and
  enforces the fingerprint (§5.8).

### 5.6 Runtime metrics policy (F8)

- The LLM can neither redefine an existing metric nor register a new one at runtime.
- The solver may still write ad hoc arithmetic over facts and metrics in its `solution()` program.
  The AST sandbox and the gates check it, as today.
- An official business metric exists only in YAML, after `python -m src.semantic.check` passes.
- This supersedes decision D4 of `2026-11-13-multi-hop-question-frame-design.md`, which allowed an
  "accepted derived-metric proposal". When the question frame is built, a metric it cannot map is
  `metric_unmapped`.

### 5.7 Dependency boundary (F13)

`src/semantic/` may import only:
- the standard library and `yaml`;
- `src.preprocess.cleaner`;
- `src.calculation.metric_tree` (and what it imports);
- `src.extraction.templates`.

It never imports `src.query_paraphrase`, `src.agent`, `src.retrieval`, `src.main` or `config.settings`.
Planner and agent modules import the semantic layer, never the reverse.

The smallest correction supported by the code:
- **Move** `src/query_paraphrase/entities.py` to `src/semantic/entities.py`. The content is
  unchanged (`EntityRegistry`, `FINANCE_ACRONYMS` and the candidate regex), apart from the
  read-only `EntityRegistry.definition()` needed by the fingerprint (§5.8). It needs only the
  standard library and `src.preprocess.cleaner`. The entity dimension is semantic data anyway.
- **Keep** `src/query_paraphrase/entities.py` as a re-export:
  `from src.semantic.entities import *`, with `__all__` listing the same names. The six importers
  (`factory.py`, `paraphraser.py`, `validator.py` and three test files) keep working unchanged. New
  code imports from `src.semantic`.
- **Rejected:** lazy imports inside functions. They hide the cycle instead of removing it.
- **Rejected:** a registry protocol injected into the layer. It adds an abstraction that the move
  makes unnecessary.

The guard is test T7. Each import runs in a fresh interpreter, both from `src.semantic` and from
`src.query_paraphrase`, and through the old re-export path.

### 5.8 Semantic fingerprint (F12)

**Definition (R3: effective definitions, not files).** `SemanticLayer.fingerprint` is computed
from the definitions the layer actually holds after `load`, whether they came from files or from
injected `registry` and `templates` objects. It is the SHA-256 of the UTF-8 bytes of
`json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))`. `doc` holds:

| Key | Content | Order |
|---|---|---|
| `version` | `SEMANTIC_FINGERPRINT_VERSION`, an integer constant in `src/semantic/layer.py` | — |
| `leaves` | every `LeafDef`, all fields, including `description` and `scope_aliases` | sorted by (template, id) |
| `derived` | every `DerivedDef`, all fields; formulas as their `Formula.text` | sorted by id |
| `dimensions` | scopes (label, aliases), annual `words`, `phrases`, `explicit` | scopes sorted by id; term lists as loaded |
| `fiscal_year_ends` | `[ticker, year, "MM-DD"]` | sorted |
| `entities.companies` | `[ticker, company name]` | sorted by ticker |
| `entities.keys` | `[folded mention key, sorted tickers]`. These are the effective keys: tickers, names, legal-form variants and injected aliases. | sorted by key |
| `templates` | `[ticker, extraction template]`, every assignment, not only calculation templates | sorted by ticker |

**Value encoding:**
- `StrEnum` (`Dimension`) and `Literal` values are encoded as their string.
- `Decimal` (`expected_range`) is encoded as `str(value)`.
- Tuples are encoded as lists, in definition order. Alias order can matter for ties.
- Sets are encoded as sorted lists.
- `None` is encoded as `null`.
- Nothing depends on dict insertion order, set iteration order or `PYTHONHASHSEED`.

**Read-only accessors.** These are the only code additions outside `src/semantic/` that the
fingerprint needs:
- `EntityRegistry.definition()` returns the companies and the effective keys. It is added to the
  moved module (§5.7). Otherwise that module's content is unchanged.
- `TickerTemplates.items()` returns every assignment.

**Consequences:**
- Comments, line endings and indentation in the files cannot change the fingerprint, because files
  are not hashed.
- Any change to an effective definition, alias, label, description, scope term, fiscal year-end,
  company, entity alias or template assignment does change it, through files or through injection.
- An injected registry or template mapping that equals the file-loaded one gives the same
  fingerprint.
- The version constant is bumped when a parsing rule in `src/semantic/` changes meaning, for
  example the date notations or the connector words. Those rules are code; they are also covered by
  the manifest's git commit.

**Manifest.**
- `run_manifest` gains `"semantic": {"fingerprint": …, "version": …}`. The layer is loaded once
  for this, without models or network.
- `open_runner` passes that same instance to `build_agent(..., semantic=layer)`, so the recorded
  fingerprint is the fingerprint of the definitions the agent uses.
- Because `manifest_id` hashes the manifest, `--resume` already refuses a changed fingerprint.
  `_manifest_differences` names the `semantic` key. No new resume mechanism is needed.

**Records.** Every record carries `semantic_fingerprint`, so a single JSONL file is self-describing.

**Scorer** (`scripts/score_experiment.py`):
- Within one file, the records share one fingerprint. This is already implied by one `manifest_id`
  and is checked again.
- Across files used together, for the consistency metrics of repeated runs or for the paired
  Advanced-versus-Agentic comparison, the fingerprints must be equal. Otherwise the scorer exits
  with an error that names both fingerprints and files. There is no override flag. Each file can
  still be scored alone.
- Records written before this change have no fingerprint:
  - if every file used together lacks it, scoring proceeds and the report states "semantic
    identity not recorded";
  - if only some files lack it, the scorer refuses.

### 5.9 Benchmark protocol (R2)

**Official runs use a clean working tree.**
- `scripts/run_experiment.py --official` refuses to start unless:
  - git is available and `HEAD` resolves;
  - `git status --porcelain --untracked-files=all` is empty. Ignored paths, such as `outputs/`,
    `data/databases/` and `data/indexes/`, do not count. All semantic inputs are tracked, including
    `data/code_stock.csv`, `config/ticker_templates.yaml` and `config/metrics/`.
- The manifest's `code` entry becomes `{commit, dirty, untracked, official}`. `untracked` is
  computed for every run. `official` is true only for `--official` runs.
- `--resume` of an official run checks the clean tree again. The existing manifest equality then
  pins commit and fingerprint.
- Runs without `--official` (pilots, development) work as today and are labelled exploratory.

**Scorer.**
- The report header shows, for each run: `official`, commit and fingerprint.
- A consistency figure or a paired comparison is labelled *official* only when every run used is
  official, at one commit, with one fingerprint. Otherwise it is labelled *exploratory*.
- A fingerprint mismatch is still refused (§5.8). A commit mismatch between official runs only
  makes the result exploratory.

**Token consumption is measured, not optimized (R2).**
- The planner prompt grows with the vocabulary (§9). This phase does not shorten it.
- Measurement:
  - `StageCounter` attributes provider-reported usage to the reply schema of each call, from
    `TokenUsage` snapshots around the call. A runner calls the LLM sequentially. Only the per-record
    sum per schema is persisted; nothing is stored per individual call (R3). Missing usage stays
    missing and is never estimated, as today.
  - Each record gains `tokens_by_stage`: for each schema, `{calls, input_tokens, output_tokens,
    complete}`, summed over that question's calls.
  - The manifest's `semantic` entry adds `vocabulary_chars`, the length of the generated vocabulary
    block.
  - The scorer reports, per system, over records with complete usage:
    - the existing per-question metrics: total tokens (mean, P50, P95), latency (P50, P95), LLM
      calls and cost;
    - planner (`QueryPlan`) input tokens per question (mean, P50, P95);
    - stage-level aggregates per schema: total calls, total input and output tokens, and the mean
      per question.

    No percentile over individual LLM calls is reported. No existing research metric needs one
    (`docs/advanced-rag.md` specifies tokens per query, not per call), and the per-record sums
    cannot support one.
- Records from before this change have no per-stage tokens. The first comparison is therefore on
  total input tokens per question (pilot of 2026-11-27: about 3.7k per query). The first official
  run becomes the per-stage baseline.
- Whether and how to shorten the vocabulary is decided after that run (O3).

## 6. Testing

Use `unittest`, deterministic, with no model, network or database. Temporary directories hold YAML
copies.

**T1. Add a metric through YAML only** (the main acceptance test).
- Copy `config/metrics` and `config/semantic` to a temporary directory. Append one derived metric
  built from existing leaves and helpers. Example: `equity_to_assets = owners_equity / total_assets`,
  `dimension: ratio`, aliases `[tỷ lệ vốn chủ sở hữu trên tổng tài sản]`. Then load
  `SemanticLayer` from that directory and assert:
  1. the planner prompt lists `equity_to_assets` with its label and its alias;
  2. the validator accepts a plan with `metric="equity_to_assets"` for a question that uses the
     alias, and for one that uses only the `label_vi`. It rejects the plan for a question that uses
     neither;
  3. `map_metrics` maps by id, by alias and by label without calling the LLM;
  4. `required_leaves` and the sandbox's `metric()` compute the value from synthetic facts;
  5. every term the prompt's vocabulary block shows is recognized by `metric_mentions`, and every
     recognized term is shown. This is checked over the whole loaded vocabulary, not only the new
     metric;
  6. the layer's fingerprint differs from that of the unmodified copy.
- A second YAML-only case adds a scoped alias to the new metric. The prompt shows it with its scope,
  and the validator requires that scope.
- No Python file and no prompt template is edited.

**T2. Regressions for the verified defects.**
- F1: "doanh thu" maps to corporate `net_revenue`.
- F2: "LNST hợp nhất" with `scope="consolidated"` is valid.
- F3: the bank parent-share text is unmapped, not `profit_after_tax`.
- F4: "CFO" is no unknown entity. An unregistered code that is only a word of a longer term
  (for example "Doanh thu SAN năm 2023?") still gives `unknown_entity` (F4 amendment (user-approved 2026-11-28)).
- F6: with entries `FIT 2015: 12-31` and `HSG 2017: 09-30`:
  - "31/12/2015" for FIT 2015 is supported;
  - "30/09/2017" for HSG 2017 is supported;
  - "31/12/2017" for HSG 2017 is unsupported;
  - a date for a ticker and year with no entry is unverified.
- F7: the same scope labels as today on the existing validator test phrases.
- F8: `map_metrics` never returns `how="proposal"` and never changes the tree.
- F9: for each of the 9 nodes whose label was not an alias, a question that uses the label is
  recognized (`metric_mentions`), and a plan with that id is valid.
- F10, dates:
  - "Tổng tài sản của HSG tại ngày 30/09/2017…" with `period=None` gives `missing_period`.
  - The same question with `period="năm 2017"` also gives `missing_period`.
  - With `period="30/09/2017"` but a `search_query` without the date, the plan is valid.
  - A plan date absent from the question gives `invented_period`.
  - An inherited period whose date differs from the history turn gives
    `context_value_not_in_history`.
  - Each notation (`/`, `-`, `.`, `ngày D tháng M năm YYYY`) is recognized.
  - `period_support` returns `unsupported` for "31/02/2017" and for "năm 2017 (30/06/2017)".
  - A date period is never `supported` without a verified fiscal-year-end entry.
- F11, terminal rejection, with an LLM stub that fails the test if it is called:
  - "hàng tồn kho" for a bank ticker gives `how="inapplicable"`;
  - the bank parent-share text gives `inapplicable`, not `profit_after_tax`;
  - a plan id that does not apply to the template gives `inapplicable`, even when its
    `metric_text` would match;
  - an `unrecognized` text still reaches the LLM;
  - the agent's refusal reason is `metric_unmapped`, and its detail names the template.
- Scope conflicts:
  - "LNST hợp nhất" with `scope="separate"` gives `scope_alias_conflict`;
  - with `scope=None` it gives `missing_scope`;
  - "LNST hợp nhất trên báo cáo riêng" gives `needs_clarification` `conflicting_scope`;
  - the two-metric comparison of §5.5 with one subquery per scope is valid.
- R2, period preservation in follow-ups. Each case is run with each of these in the referenced
  turn: a quarter, "6 tháng", "lũy kế", "nửa đầu năm", "nửa cuối năm" (R3) and a date. Turn 1 is
  "Doanh thu VNM quý 2/2023?" (or the variant). In case 2, the plan has no `context_refs["period"]`.
  1. "Còn HPG thì sao?", with `context_refs` naming turn 1 and the period inherited: valid. The
     agent then refuses it as `unsupported` (a date with a verified fiscal year-end is `supported`).
     It is never answered annually.
  2. The same, with `period=None`: `unresolved_period_context`.
  3. The same, with the period inherited but changed (quý 3): `context_value_not_in_history`.
  4. "Còn quý 3 thì sao?": the new period replaces the old one. Inheriting the old one is
     `context_overrides_question`.
  5. "Còn cả năm 2023 thì sao?", with `period=None`: valid (explicit annual replaces). The same plan
     with the quarter inherited: `context_overrides_question`.
  6. "Còn năm 2023 thì sao?", with `period=None`: `unresolved_period_context`. A bare year does not
     state a full year.
  7. Turn 1 asks for two quarters, and the plan keeps one: `unresolved_period_context`.
  8. A subquery references turn 1 (quý 2) and turn 2 (quý 3), and inherits neither:
     `unresolved_period_context`.
  9. A follow-up with no `context_refs` at all, while a retained turn has a period:
     `unresolved_period_context`.
  10. A retained turn that is not referenced has a period, and the plan references another, later
      turn without one: valid with `period=None`. Unreferenced history requires nothing (fixture P10).
  11. A question without a follow-up marker, after a quarter turn: valid with `period=None`, as
      today.
  12. A referenced turn with no period fact ("Doanh thu cả năm 2022"): valid with `period=None`.
  13. `SemanticLayer` has no attribute or argument holding history (checked with `inspect` on its
      public methods).
- R3, half-year recognition:
  - `_PERIODS` gives `h1` for "nửa đầu năm" and "nửa năm đầu", and `h2` for "nửa cuối năm" and
    "nửa năm cuối".
  - `period_support("nửa cuối năm", …)` is `unsupported`, not annual.
  - `states_annual` is false for "nửa cuối năm 2023" once periods are masked.
- **R3, complete-plan fixtures.** Each fixture holds the retained history questions, the current
  question and a complete `QueryPlan` dict (every field, realistic `question` and `search_query`).
  The test asserts the exact `status` and the exact set of issue codes, so an unexpected extra
  issue fails it. "Today" is the current code's result where it was reproduced in memory.
  The metric in every fixture is "doanh thu thuần".

  | # | History | Current question | Plan essentials | Expected | Today |
  |---|---|---|---|---|---|
  | P1 | "…VNM nửa đầu năm 2023…" | "Còn HPG thì sao?" | HPG; metric and year from turn 0; `period=None`, no period ref | `needs_clarification` {`unresolved_period_context`} | `valid` |
  | P2 | as P1 | as P1 | as P1, but `period="nửa đầu năm"` with `context_refs["period"]=0` | `valid` {}; the agent then refuses it as `unsupported` | — |
  | P3 | none | "Doanh thu thuần của VNM nửa cuối năm 2023?" | `period=None` | `invalid` {`missing_period`} | — |
  | P4 | none | as P3 | `period="nửa cuối năm"` | `valid` {}; `period_support` is `unsupported` | — |
  | P5 | "…VNM quý 2 năm 2023…" | "Còn cả năm 2023 thì sao?" | ticker and metric from turn 0; year 2023; `period=None` | `valid` {} | `needs_clarification` {`unverified_metric_inheritance`} |
  | P6 | as P5 | as P5 | as P5, but `period="quý 2"` with `context_refs["period"]=0` | `invalid` {`context_overrides_question`} | — |
  | P7 | turn 0 "Doanh thu thuần của VNM quý 2 năm 2023 là bao nhiêu?", turn 1 "Doanh thu thuần của VNM quý 3 năm 2023 là bao nhiêu?" (same company, metric and year; only the period differs) | "Còn HPG thì sao?" | metric, year and period ("quý 2") from turn 0 | `needs_clarification` {`ambiguous_context`} (retained); exactly one issue, and it names `period` | same (one `period` issue, reproduced) |
  | P8 | as P5 | "Còn HPG thì sao?" | metric and year from turn 0; `context_refs["period"]=0`, `period=None` | `invalid` {`context_ref_unused`} (no `unresolved_period_context` added) | same |
  | P9 | as P5 | "Còn năm 2024 thì sao?" | ticker and metric from turn 0; year 2024; `period=None` | `needs_clarification` {`unresolved_period_context`} | — |
  | P10 | turn 0 "…VNM quý 2 năm 2023…", turn 1 "Doanh thu thuần của HPG năm 2023?" | "Còn FPT thì sao?" | metric and year from turn 1; `period=None` | `valid` {} | — |
  | P11 | as P5 | "Doanh thu thuần của HPG năm 2023 là bao nhiêu?" | no `context_refs`; `period=None` | `valid` {} | — |

**T3. Load validations.** One failing fixture each:
- unknown key;
- empty description;
- unknown reference;
- cycle;
- unit mismatch;
- duplicate alias within a template;
- the same alias mapping to different ids across templates;
- a `label_vi` equal to another node's alias;
- a term that is both a plain and a scoped alias of one node;
- an alias token equal to a ticker;
- an unknown scope in `scope_aliases`;
- a bad `MM-DD` date;
- a duplicate ticker and year;
- an unknown ticker.

**T4. Equivalence.**
- The annual-period verdicts of `_annual` and of the new `period_support` agree on today's test
  phrases.
- `find_scopes` gives the same labels as `_SCOPES`.

**T5. Guard.**
- No module imports `metric_catalog`; `CATALOG_TO_TREE` is gone.
- The prompt template has no literal metric id.
- `config/metrics/derived.yaml` formulas are unchanged against the branch base (checked by a test
  that compares the parsed formulas).

**T6. Migrate existing tests.**
- Six test files use catalog ids: `test_agent_metrics`, `test_calculation_metric_data`,
  `test_multi_query`, `test_query_contracts`, `test_query_paraphrasing`, `test_query_validation`.
  About 108 references to `revenue` or `consolidated_profit_after_tax` move to tree ids. The
  expected behaviour stays the same.

**T7. Dependency boundary (F13, R2).** Each case runs in a fresh subprocess (`sys.executable -c`),
so no earlier import in the test process can hide a cycle:
1. `import src.semantic`: it succeeds, and no module of `src.query_paraphrase`, `src.agent`,
   `src.retrieval`, `src.main` or `config.settings` is in `sys.modules`.
2. `import src.query_paraphrase` first: it succeeds, with no `ImportError` from a partially
   initialized module, and `src.semantic` is loaded.
3. `import src.query_paraphrase.entities` first (the old path, which runs the package
   `__init__`): it succeeds.
4. `import src.semantic`, then `import src.query_paraphrase`; and the reverse order.
5. The old path re-exports every name that the repository imports from it today (`EntityRegistry`,
   `FINANCE_ACRONYMS`). Each is the identical object (`is`) to its `src.semantic.entities`
   counterpart.
6. `src.semantic.check` runs as `python -m src.semantic.check` in a subprocess and exits 0.

**T8. Semantic fingerprint (F12).**
- Loading the same inputs twice gives the same fingerprint. So do two fresh subprocesses with
  different `PYTHONHASHSEED` values.
- Changes that leave the fingerprint unchanged:
  - CRLF instead of LF, an added comment, changed indentation;
  - an injected `EntityRegistry` and `TickerTemplates` built from the same data as the files, with
    keys inserted in a different order.
- Changes that do change it:
  - an alias, a label, a description, a scope term, a fiscal year-end;
  - a `code_stock.csv` row, a template assignment;
  - (R3) two injected registries with identical companies but different `aliases`. The test first
    shows that they resolve the same text differently;
  - (R3) an injected `TickerTemplates` that differs in one assignment, including a non-calculation
    template such as `securities`.
- Golden value: a small fixed layer (two leaves, one derived node, one company, one template) has
  a fingerprint pinned in the test. An accidental change of the serialization therefore fails
  loudly. `SEMANTIC_FINGERPRINT_VERSION` must be bumped together with it.
- `run_manifest` contains it, so a changed fingerprint changes `manifest_id`, and `--resume`
  refuses, naming `semantic`.
- Every record carries `semantic_fingerprint`.
- The scorer refuses two systems, or two repeated runs, whose fingerprints differ. It refuses when
  only one run lacks a fingerprint. It accepts two runs that both lack one and adds the report note.

**T9. Benchmark protocol (R2).** Use a temporary git repository with stubbed agents and no LLM.
- `--official` refuses when there is a tracked modification, when there is an untracked file, and
  when git is unavailable. It starts when the tree is clean apart from ignored paths.
- Without `--official`, a dirty tree runs, as today, with `official: false`.
- `--resume` of an official run refuses once the tree has become dirty.
- The scorer labels a pair official only when both runs are official at one commit with one
  fingerprint. Otherwise it labels the pair exploratory.
- With a stub LLM that reports usage, `tokens_by_stage` sums per schema to the record's total. A
  stub without usage yields `complete: false` and no invented numbers.
- (R3) A record holds per-schema sums only, with no per-call list. The scorer's output has
  per-question planner tokens (mean, P50, P95) and per-schema aggregates, and no per-call
  percentile key.
- `vocabulary_chars` equals the length of the generated block.

**Checks:** `python -m unittest discover -s tests -v`, `python -m compileall -q src config scripts app`,
`python -m src.semantic.check`.

A live LLM run on the gold set is **not** part of acceptance. If it is run, it is reported
separately and only with the user's go-ahead.

## 7. Files

| New | Changed | Removed |
|---|---|---|
| `src/semantic/__init__.py`, `src/semantic/layer.py`, `src/semantic/dimensions.py`, `src/semantic/check.py` | `src/calculation/metric_tree.py` (two optional keys) | `src/query_paraphrase/metric_catalog.py` |
| `src/semantic/entities.py` (moved from `src/query_paraphrase/entities.py`, content unchanged) | `src/query_paraphrase/entities.py` becomes a re-export (§5.7) | |
| | `src/agent/experiment.py` (manifest keys, record fields, per-stage tokens), `scripts/run_experiment.py` (`--official`), `scripts/score_experiment.py` (fingerprint checks, official label, planner tokens), `tests/test_agent_experiment.py`, `tests/test_score_experiment.py` | |
| `config/semantic/dimensions.yaml`, `config/semantic/fiscal_year_ends.yaml` | `config/metrics/corporate_leaves.yaml`, `bank_leaves.yaml` (F1, F2 aliases only) | `CATALOG_TO_TREE`, proposal path in `src/agent/metrics.py` |
| `scripts/extract_fiscal_year_ends.py` | `src/query_paraphrase/{prompts,validator,paraphraser}.py` | |
| `tests/test_semantic_layer.py` | `src/agent/{metrics,agent,factory}.py`, `src/extraction/templates.py` (read-only `TickerTemplates.items()`, R3) | |
| `docs/semantic-layer.md` (Data-team guide: how to add a metric) | six test files (T6), `docs/advanced-rag.md` | |

Nothing changes in retrieval, extraction, the sandbox, the gates, PostgreSQL or Chroma, or the
indexes and their cache identity.

## 8. Open points and calls

- **O1 (user):** who writes the business `description` texts for the 64 existing nodes? Engineering
  adds the field and its validation. The content belongs to the Data team.
- **Call:** `scope_aliases` sit on the metric node, not in `dimensions.yaml`. The alias is part of
  the metric's vocabulary.
- **Call:** the period recognition labels (`_PERIODS`) stay in the validator as a parsing aid. The
  support policy and the annual terms move to YAML.
- **Call:** `MetricMapping.how="catalog"` keeps its name, to avoid changing records and
  presentation.
- **Call (R1):** `MetricMapping.how` gains `"inapplicable"`. The refusal reason stays
  `metric_unmapped`, so scorer and report categories do not change. The detail line tells the
  causes apart.
- **Call (R1):** canonical ids are not recognized in question text unless they are listed as
  aliases. Otherwise an id such as `net_revenue` written in a question would become a hidden
  vocabulary that no Data-team member wrote.
- **Call (R1):** `conflicting_scope` is limited to questions with exactly one metric mention. With
  several mentions, assigning scope terms to metrics is planning, and coverage plus
  `scope_alias_conflict` keep the plan honest.
- **Decided (R2, was O2):** period preservation in follow-ups covers every period fact, not only
  dates (§5.5). It is limited to the current question and to the turns the plan references.
- **Call (R2):** an omitted inherited period is `needs_clarification`, not `invalid`. The planner
  may have dropped it, or the user may have meant a full year ("Còn năm 2023?"). Asking is the only
  answer that does not guess. One consequence: the agentic repair round does not run for this case.
- **Call (R2):** a full year counts as stated only through the `explicit` phrases. A bare "năm
  2023" does not count, because the prompt's own follow-up example ("Còn năm 2023?") is exactly the
  ambiguous case.
- **Call (R1):** two runs without a fingerprint may still be compared, with a report note, so that
  the existing pilot outputs remain scorable. A mixed pair is refused.
- **Call (R3):** `context_ref_unused` stays INVALID when `context_refs["period"]` is set and
  `period` is null. The plan contradicts itself, so the agentic repair may fix it. The new CLARIFY
  rule covers only the case without a period reference.
- **Call (R3):** `ambiguous_context` keeps consulting later retained turns, even unreferenced
  ones. It never requires a period; it only asks when the antecedent is ambiguous. That matches
  "ask rather than guess", and it keeps today's behaviour.
- **Call (R3):** half-year phrases stay in `_PERIODS` (validator recognition), like the other
  period labels. Only "nửa đầu/cuối năm" and "nửa năm đầu/cuối" are added. "Nửa năm sau" is left
  out, because it can also mean "half a year later".
- **O3 (user, after the first official benchmark):** whether to shorten the planner vocabulary,
  for example by listing only the template of the question's ticker. The decision uses the
  measured planner tokens (§5.9).

## 9. Risks

- **Results change.**
  - The planner sees 64 metrics instead of 6. With all recognition terms shown (241 unique
    folded terms, about 10k characters), its prompt grows by an estimated 3–4k tokens per planner
    call. This is an estimate. The benchmark measures it (§5.9), and nothing is optimized before
    the measurement.
  - The validator recognizes many more metric phrases. Plans that were valid may now fail
    `missing_metric` or `metric_not_normalized`, and the reverse.
  - Advanced RAG and Agentic RAG change together, so the comparison stays fair. But pilot results
    from before this change are not comparable with results after it, and the baseline must be
    re-run.
- **Fiscal year-end coverage.** 261 documents have no parseable end date. Date questions for those
  tickers stay refused (`unverified`), by design.
- **The bare "doanh thu" alias.** It keeps today's mapping to `net_revenue`. In question text it can
  also match "doanh thu hoạt động tài chính" when no longer alias exists. The validator has the same
  risk today. The Data team should review it.
- **Behaviour change from removing runtime proposals.** Questions that relied on an accepted
  proposal become `metric_unmapped` until the metric is added to YAML.
- **Date notations (R1).**
  - A date written in a notation that `find_dates` does not know is no fact, so it can still be
    dropped. Examples: "31 tháng 12, 2015", or a month and year such as "tháng 12/2015".
  - The four notations cover the 15 date mentions found in the gold set.
  - A new notation is a parsing change: a code change plus a fingerprint version bump.
- **Scoped aliases are stricter (R1).** A plan that leaves `scope` null for "LNST hợp nhất" was
  valid before and is now `missing_scope`. Advanced RAG has no repair round, so such plans are
  refused until the planner follows the vocabulary.
- **More clarifications in follow-ups (R2).**
  - Follow-ups that used to drop a referenced period now ask back. "Còn năm 2023?" after a quarter
    question is one of them.
  - So is a follow-up with no `context_refs` while some retained turn has a period.
  - Clarification rates in multi-turn evaluations will rise. Those were silent annual answers
    before.
- **Official runs need a commit (R2).** Today's uncommitted scorer and experiment changes, and
  any local edit, block `--official` until they are committed.
- **Other unrecognized period wording (R3).** Preservation works only on recognized period
  facts. Wording outside `_PERIODS` and the date notations can still be dropped and answered
  annually. Examples: "cuối quý" without a number, "quý gần nhất", a month such as "tháng 6/2023".
  None of them occurs in the reproduced failures. Recognizing them is a recognition change like
  R3's half-year patterns: a regex entry plus T2 cases, no data handling.
- **Fingerprint scope (R1).**
  - The fingerprint covers semantic inputs only. Code changes are covered by the manifest's git
    commit. For official runs, the clean-tree rule (§5.9) excludes uncommitted code. Exploratory
    runs still rely on the `dirty` and `untracked` flags only.
  - The scorer does not compare code commits across systems; that is today's behaviour.
