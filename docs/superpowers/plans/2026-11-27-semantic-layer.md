# Semantic Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One semantic layer (`src/semantic/`) is the single source of metric, scope, period and
entity semantics for the planner, the validator, metric mapping and the agent. It sits over the
unchanged `MetricTree` engine, and every experiment run is pinned to a fingerprint of those
definitions.

**Architecture:** Approach A. `src/semantic/` is a thin facade. It composes:
- `MetricTree` (YAML under `config/metrics/`);
- `EntityRegistry` (moved into `src/semantic/entities.py`, re-exported at the old path);
- `TickerTemplates`;
- two small YAML files under `config/semantic/`.

Consumers stop using `METRIC_CATALOG` and `CATALOG_TO_TREE`, and the planner vocabulary is
generated from the layer. The layer is stateless: it holds no conversation state. Context
resolution stays in the validator.

**Tech Stack:** Python 3 standard library, PyYAML, `unittest`. No new dependency.

**Spec:** `docs/superpowers/specs/2026-11-27-semantic-layer-design.md`, R3, approved with the P7
fixture fix. Executors read both. Section references below (§5.5, T2, …) point into the spec.

## Global Constraints

- `src/semantic/` imports only the standard library, `yaml`, `src.preprocess.cleaner`,
  `src.calculation.metric_tree` (and what it imports), and `src.extraction.templates`. It never
  imports `src.query_paraphrase`, `src.agent`, `src.retrieval`, `src.main` or `config.settings`
  (§5.7).
- Formulas, codes, dimensions and existing nodes in `config/metrics/*.yaml` do not change. The only
  YAML content changes are:
  - F1: `doanh thu` added to corporate `net_revenue`;
  - F2: the scoped aliases `consolidated: [lnst hợp nhất, lợi nhuận sau thuế hợp nhất]` added to
    `profit_after_tax`, in both templates.
- There is no quarterly or half-year data handling. Half-year wording is *recognized* only.
  `period_support` returns `unsupported` for it (§5.5 R3).
- Missing or unsupported data is never guessed, never broadened and never turned into an annual
  answer. When unsure, the result is clarify or refuse.
- Public signatures stay compatible:
  - `validate_plan`, `build_paraphrase_prompt`, `QueryParaphraser` and `build_agent` gain a
    keyword argument `semantic=None`. `None` means the process-cached default layer.
  - `from src.query_paraphrase.entities import EntityRegistry` keeps working.
- Advanced RAG and Agentic RAG share one `SemanticLayer` instance through `build_agent`.
- Status rule (unchanged): `invalid` if any issue is INVALID, else `needs_clarification` if any
  issue is CLARIFY, else `valid`.
- New issue codes: `unresolved_period_context` (CLARIFY), `scope_alias_conflict` (INVALID) and
  `conflicting_scope` (CLARIFY). New `MetricMapping.how` value: `"inapplicable"`. The refusal reason
  stays `metric_unmapped`.
- Unverified-date refusal text: `ngày kết thúc năm tài chính chưa được xác minh`. The unsupported
  text stays `kỳ {period} không được hỗ trợ (chỉ có số liệu năm)`.
- The fingerprint is the SHA-256 of
  `json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))`. Its constant is
  `SEMANTIC_FINGERPRINT_VERSION = 1`, in `src/semantic/layer.py`.
- Tests are deterministic. They use no model, no network, no PostgreSQL and no real corpus;
  temporary directories hold YAML copies. Existing `unittest` conventions apply: flat `tests/`,
  no `__init__.py`.
- No commit, push or merge without the user's explicit authorization. Each "Commit" step below is a
  proposed boundary: show the diff, then commit only once authorized.
- Never claim that a test passed unless the command was run in this session and its output was
  read.
- **Environment E (Task 0).** Every `python` command in this plan runs under it.
  - The working directory is the worktree root.
  - The interpreter is `D:/finance_project/.venv/Scripts/python`, Python 3.14.10.
  - `PYTHONPATH="src;."` is set. Some tests import bare `retrieval…` and `indexing…`.
  - `TMP`/`TEMP` point to a writable directory outside every git work tree.
  - `git` is on `PATH`.

  Commands are written for Git Bash. Their PowerShell form is
  `$env:PYTHONPATH="src;."; python -X utf8 -m unittest …`.
- **File allowlists are closed.** A task edits only the files in its **Files** list. If a gate can
  only pass by editing another file, the implementer stops and reports it. The file is never edited
  silently.
- **Fixture migration has three kinds, and only three** (T6). A migrated test keeps every answer,
  refusal, status and orchestration assertion, except for the listed intentional changes I1–I6.
  - **R (rename).** A catalog id becomes a tree id: `revenue` → `net_revenue`, and
    `consolidated_profit_after_tax` → `profit_after_tax` plus `scope="consolidated"`.
  - **N (normalize).** A fixture whose `metric_text` or question now names a recognized tree
    metric gets `metric="<tree id>"`. Its `metric_text` is **kept**, so the mapper's alias path
    keeps working until Task 10.
  - **I (intentional).** Only the cases in "Intentional behaviour changes" below. Any other
    expectation change is a stop-and-report finding.

## Review Focus

These are inputs the spec implies but its tests do not name. Each has a test in the task that owns
the code.

1. **Alias text in NFD form or with uppercase letters in YAML.** A YAML alias typed as decomposed
   Unicode (NFD) or with capitals must be recognized like its NFC lowercase form. Load check 1 must
   see "LNST" and "lnst" as one term. *Task 4, `test_terms_are_folded_from_nfd_and_case`.*
2. **Dates followed by punctuation or wrapped in brackets.**
   - In a question: "ngày 30/09/2017?", "(31/12/2015)" and "31/12/2015," are each one date.
   - In a period: "30/09/2017." is still date-only.

   *Task 3, `test_find_dates_ignores_surrounding_punctuation`.*
3. **Year keys in `fiscal_year_ends.yaml` written as strings or duplicated.**
   - `"2017": "09-30"` is rejected, because the year must be an integer.
   - A ticker repeated, or a year repeated under one ticker, is rejected. PyYAML silently keeps
     the last key, so this needs an explicit check.

   *Task 3, `test_fiscal_year_ends_rejects_string_year_and_duplicate_keys`.*
4. **A paraphraser built with only an injected `registry`.** It must not silently validate
   against the default layer's registry. It builds its layer from that registry, so the layer's
   entities are that registry. *Task 8,
   `test_paraphraser_with_registry_only_builds_layer_on_that_registry`.*
5. **Resuming a run after `--official` was toggled.** An exploratory output resumed with
   `--official`, or the reverse, is refused, with `code` named in the differences.
   *Task 13, `test_resume_refuses_when_official_flag_changes`.*

## Plan calls (decisions the spec leaves to the builder)

- **`MetricTerm` groups by id.** A leaf id present in both templates has different labels and
  aliases per template. Examples: `liabilities` is "Nợ phải trả" in one template and "Tổng nợ
  phải trả" in the other; `profit_after_tax` and `profit_before_tax` also differ. Verified on
  2026-11-27. So `MetricTerm` carries:
  - `labels: tuple[str, ...]`, distinct, corporate first;
  - `aliases`: the union in definition order;
  - `descriptions`: distinct, non-empty.

  The vocabulary line shows all labels. This keeps "shown = recognized" exact (T1-5).
- **`find_by_alias` and `_alias_index` stay plain-alias only.** Scoped aliases join only the
  uniqueness check inside `MetricTree._validate` and the layer's term index. `scripts/verify_metric_codes.py`
  and `proposals.py` are untouched.
- **`find_scopes(text)` returns explicit scope terms only**, after masking metric phrases, as
  today. Implied scopes come from `metric_mentions(text)[i].implied_scope`. The validator unions
  the two for the question's scope facts, and keeps them apart for `conflicting_scope`.
- **`SemanticLayer.mask_annual(folded) -> str`** is added next to `states_annual`. The adjusted
  `_bare_follow_up` needs to remove the `explicit` phrases, not only detect them.
  `states_annual(text)` is defined as "`mask_annual(fold_text(text))` differs from its input".
- **Explicit-phrase matching.** It runs on folded text with the boundary
  `(?<![a-z0-9]) … (?![a-z])`, so "FY2023" contains "fy" and "annually" does not contain
  "annual".
- **Impossible calendar date.** A date that is syntactically recognized but not a real calendar
  date (31/02/2017) makes `period_support` return `unsupported` before any fiscal-year-end lookup.
  This satisfies T2 F10 for tickers with and without an entry.
- **Date labels** in validator facts are `"date:YYYY-MM-DD"`. They cannot collide with `_PERIODS`
  labels.
- **Paraphraser with `registry` only.** It builds `SemanticLayer.load(registry=registry)`, which
  takes about 0.07 s, measured on 2026-11-27. With neither argument, it uses `default_layer()`. With
  both, they must satisfy `semantic.entities is registry`.
- **`fiscal_year_ends.yaml` ships as `{}`.** The generated content (Task 15) is committed only
  after the Data team or the user reviews it.
- **Version bumps.** `MANIFEST_VERSION` becomes 2. `SEMANTIC_FINGERPRINT_VERSION` starts at 1.

## Contradiction found between the spec and the code (reported, not resolved here)

T6 says that migrated tests keep "the expected behaviour". Two spec sections disagree with that
for one existing test:
- **The test.** `tests/test_query_validation.py:216` asserts that "LNST hợp nhất…" with
  `metric="consolidated_profit_after_tax"` and `scope=None` is `valid`.
- **§5.5 (F2).** The scoped alias's implied scope counts as stated in the question, so the plan
  must set `scope`, and `scope=None` gives `missing_scope`.
- **§9 ("Scoped aliases are stricter").** It names this exact behaviour change.

The plan follows §5.5 and §9. In Task 8 the test becomes `metric="profit_after_tax",
scope="consolidated"` → `valid`, and a sibling test with `scope=None` expects `missing_scope`.

Any *other* migrated test whose expected status changes, rather than only its id, is a finding. The
implementer stops, lists it in the task report with the spec section that justifies it, and does
not silently edit the expectation.

## Intentional behaviour changes (each one documented in its commit message)

**Evidence.** On 2026-11-27, Task 8's recognition change was simulated in memory: tree ids and
terms plus the F1 alias, patched into today's validator. The script is
`C:/Users/ADMIN/AppData/Local/Temp/claude/b115c3b1c8005ee2/b1b081ab-debe-4b5d-b306-943e3af38620/scratchpad/r4_sim_task8_renamed.py`.
It was run over the five validator-reaching test files.
- Without migration, 105 of 195 tests fail.
- With the R renames applied, 43 still fail. Each of them is either an N fixture or one of I1–I3.
- The simulation does not model scoped aliases or periods, so Tasks 8 and 9 still run their own
  gates.

The intentional changes:

| # | Test (today) | Today | After | Spec | Task |
|---|---|---|---|---|---|
| I1 | `test_query_validation.py:216` and the `consolidated_profit_after_tax` row of `PreservationTests.test_recognized_metrics_and_distinct_variants_are_preserved` | `consolidated_profit_after_tax`, `scope=None` → `valid`; `profit_after_tax` for "LNST hợp nhất" → `invented_metric` | `profit_after_tax` + `scope="consolidated"` → `valid`; `scope=None` → `missing_scope` | F2, §5.5, §9 | 8 |
| I2 | the "Doanh thu thuần" row of `test_recognized_metrics_and_distinct_variants_are_preserved` | `revenue` vs "doanh thu thuần" → `invented_metric` (two catalog variants) | the variants are one tree id (`net_revenue`), so the row is removed; the distinct-variant intent is kept by a row with two genuinely distinct tree metrics, `gross_profit` vs `net_revenue` | F1 | 8 |
| I3 | `ReviewFixRoundOneTests.test_metric_inheritance_needs_metric_reference_or_bare_follow_up`, the case whose question names "vốn chủ sở hữu" | `needs_clarification` {`unverified_metric_inheritance`} | `invalid` {`context_overrides_question`, `missing_metric`}, because the question's own metric is now recognized (`owners_equity`); the original intent is kept by a new case with an unrecognized phrase that still gives `unverified_metric_inheritance` | §9 (wider recognition) | 8 |
| I4 | `test_agent_agent.py:67` mapping event | `{"node_id": "interest_expense", "how": "alias"}` | `"how": "catalog"`, because the plan now carries the tree id (N) and the mapper resolves ids first | §5.5 mapping | 10 |
| I5 | `PreservationTests.test_unknown_metric_keeps_metric_text_without_forcing_catalog` (line 226) | `metric_text="tiền và tương đương tiền"` → `invented_metric_text` | that phrase now names `cash_and_equivalents` (verified with `find_by_alias`), so the fixture phrase becomes `"chỉ số hạnh phúc"`, which no YAML term names; the expectation `invented_metric_text` is **unchanged** | §9 | 8 |
| I6 | `tests/test_query_contracts.py:172`, `find_metrics("doanh thu thuần và doanh thu")` | `{"net_revenue", "revenue"}` | `{"net_revenue"}` | F1 | 12 |

I5 changes a fixture, not an expectation. It is listed so that a reviewer sees why the phrase
changed.

---

## Task 0: Branch precondition (no code)

**Objective:** Start `feat/semantic-layer` from a committed `feat/advanced-rag`, with a known test
baseline.

**Files:** none.

- [ ] **Step 1: Ask the user for authorization.** The `feat/advanced-rag` worktree currently has
  uncommitted work that the spec depends on:
  - `M docs/advanced-rag.md`, `M src/agent/experiment.py`, `M tests/test_agent_experiment.py`;
  - `?? scripts/score_experiment.py`, `?? tests/test_score_experiment.py`;
  - `?? docs/superpowers/specs/2026-11-27-semantic-layer-design.md`, and this plan.

  Ask: commit these on `feat/advanced-rag`, then cut `feat/semantic-layer` from it. **Do not
  commit without a yes.**
- [ ] **Step 2: Create the branch** with superpowers:using-git-worktrees. Example: a worktree
  `.worktrees/semantic-layer` on the new branch `feat/semantic-layer`, based on the new
  `feat/advanced-rag` HEAD.
- [ ] **Step 3: Check environment E** (Global Constraints) in the new worktree:
  - `python -V` prints `Python 3.14.10`, and `python -c "import sys; print(sys.executable)"` names
    the `.venv` interpreter. Activate `D:/finance_project/.venv` if it does not.
  - `git -C "$TMP" rev-parse --show-toplevel` fails with "not a git repository". If it succeeds,
    the temp dir is inside a work tree. Then either point `TMP`/`TEMP` elsewhere, or set
    `GIT_CEILING_DIRECTORIES` to the temp dir's parent.
    - **Evidence (2026-11-27).** With `TMP` inside the worktree,
      `ManifestTest.test_git_state_is_none_outside_a_repository` fails.
    - With `GIT_CEILING_DIRECTORIES` set, it passes.
  - `python -c "import tempfile, os; d = tempfile.mkdtemp(); os.rmdir(d)"` succeeds, so the temp
    dir is writable.
- [ ] **Step 4: Record the baseline.**
  - Run: `PYTHONPATH="src;." python -X utf8 -m unittest discover -s tests` from the worktree root.
  - Expected: `Ran 829 tests` and `OK (skipped=3)`, measured on 2026-11-27.
  - Without `PYTHONPATH` the same command gives `Ran 823 tests` and `FAILED (errors=2,
    skipped=3)`. The two errors are `test_bm25_retrieval` and `test_bm25_store`
    (`ModuleNotFoundError: No module named 'retrieval'` / `'indexing'`). This was reproduced the
    same day.
  - If the count differs, record the new count before continuing.

**Completion:** the branch exists, the tree is clean, and the baseline is recorded in the task
report.

---

## Task 1: Move `EntityRegistry` into `src/semantic/` (F13, T7 1–5)

**Objective:** The entity dimension lives in the semantic package, with no planner import. The old
import path keeps working and returns the identical objects.

**Files:**
- Create: `src/semantic/__init__.py` (docstring only in this task)
- Create: `src/semantic/entities.py`, the content of `src/query_paraphrase/entities.py` plus
  `definition()`
- Modify: `src/query_paraphrase/entities.py`, which becomes the re-export
- Test: `tests/test_semantic_boundary.py` (new), `tests/test_semantic_entities.py` (new)

**Interfaces:**
- Produces:
  - `src.semantic.entities.EntityRegistry`, unchanged behaviour, plus
    `definition(self) -> dict[str, list]`. It returns
    `{"companies": [[ticker, name], …] sorted by ticker, "keys": [[folded_key, sorted(tickers)], …]
    sorted by key}`, read from `self._names` and `self._keys`.
  - `FINANCE_ACRONYMS` and `CSV_HEADER`, unchanged.
  - `src/query_paraphrase/entities.py`:
    `from src.semantic.entities import CSV_HEADER, FINANCE_ACRONYMS, EntityRegistry` and
    `__all__ = ["CSV_HEADER", "EntityRegistry", "FINANCE_ACRONYMS"]`.

- [ ] **Step 1: Write the failing tests.**
  - `tests/test_semantic_boundary.py` holds a helper
    `run_fresh(code: str) -> subprocess.CompletedProcess`. It calls
    `subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=REPO_ROOT, capture_output=True,
    text=True, timeout=120)`, where `REPO_ROOT = Path(__file__).resolve().parents[1]`.
  - The tests:
    - `test_import_semantic_loads_no_planner_or_agent`. The code imports `src.semantic` and
      `src.semantic.entities`, then prints the sorted `sys.modules` names that start with
      `src.query_paraphrase`, `src.agent`, `src.retrieval`, `src.main` or `config.settings`.
      Assert `returncode == 0` and that the printed list is `[]`.
    - `test_import_query_paraphrase_first_loads_semantic`. Assert that
      `import src.query_paraphrase; import sys; assert "src.semantic.entities" in sys.modules`
      exits 0, and that stderr has no `ImportError`.
    - `test_old_entities_path_first`. `import src.query_paraphrase.entities` exits 0.
    - `test_both_orders`. Both `import src.semantic; import src.query_paraphrase` and the reverse
      order exit 0.
    - `test_old_path_reexports_identical_objects`. For each of `EntityRegistry`,
      `FINANCE_ACRONYMS` and `CSV_HEADER`, the old-path object `is` the `src.semantic.entities`
      one. Run this one in a fresh process too.
  - In `tests/test_semantic_entities.py`:
    - `test_definition_is_sorted_and_includes_injected_aliases`. Use
      `EntityRegistry({"VNM": "CTCP Sữa Việt Nam", "HPG": "CTCP Tập đoàn Hòa Phát"},
      aliases={"vinamilk": "VNM"})`. Assert that `definition()["companies"] == [["HPG", …],
      ["VNM", …]]`, and that `["vinamilk", ["VNM"]]` is in `definition()["keys"]`. Check the
      `aliases` argument shape against `EntityRegistry.__init__` and use the real one.
    - `test_definition_does_not_depend_on_insertion_order`. Two registries built from the same
      dict in reversed key order give equal `definition()`.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_boundary tests.test_semantic_entities -v`
  - Expected: they fail with `ModuleNotFoundError: No module named 'src.semantic'`.
- [ ] **Step 3: Implement.**
  - `git mv src/query_paraphrase/entities.py src/semantic/entities.py`, so history follows the
    file.
  - Add `definition()`.
  - Recreate `src/query_paraphrase/entities.py` as the re-export.
  - Create `src/semantic/__init__.py`, whose docstring states the import boundary.
- [ ] **Step 4: Run the new tests and the existing importers' tests.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_boundary tests.test_semantic_entities tests.test_query_validation tests.test_query_contracts tests.test_multi_query tests.test_agent_factory -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.**
  - Files: `src/semantic/`, `src/query_paraphrase/entities.py` and the two new test files.
  - Message: `refactor(semantic): move EntityRegistry into src.semantic with a re-export`

**Completion:** T7 cases 1–5 pass. No importer was edited.

---

## Task 2: Optional `description` and `scope_aliases` in `MetricTree` (§5.2, T3 part)

**Objective:** The tree parses and validates the two optional keys. Behaviour is unchanged when
they are absent.

**Files:**
- Modify: `src/calculation/metric_tree.py`. Touch `_LEAF_OPTIONAL`, `_DERIVED_OPTIONAL`,
  `LeafDef`, `DerivedDef`, `_parse_leaf`, `_parse_derived` and `_validate` (the `owners` alias
  loop).
- Test: `tests/test_calculation_metric_tree.py`

**Interfaces:**
- Produces:
  - `LeafDef.description: str | None = None` and
    `LeafDef.scope_aliases: tuple[tuple[str, tuple[str, ...]], ...] = ()`, appended after `parent`.
  - The same two fields appended at the end of `DerivedDef`. Defaults are required, because tests
    construct `DerivedDef` positionally at `test_calculation_metric_tree.py:158,164`.
  - `scope_aliases` keeps YAML order: `(scope_id, aliases)` pairs, with aliases as written.
  - Scope ids are **not** checked here. The tree has no dimension file; Task 4 checks them.

- [ ] **Step 1: Write the failing tests** in a new `class OptionalKeysTest` in
  `tests/test_calculation_metric_tree.py`. Build trees with the existing `MetricTree.from_entries`
  helper, using entry dicts:
  - `test_description_is_parsed`: `leaf(...)["description"] = "Mô tả"` gives
    `tree.leaf(id, "corporate").description == "Mô tả"`.
  - `test_empty_description_is_rejected`: for `""` and for `"   "`, assert that the load raises
    the tree's existing load error. The message contains the id and `description`.
  - `test_non_string_description_is_rejected`: `description: 5` raises.
  - `test_scope_aliases_are_parsed_in_order`:
    `{"consolidated": ["lnst hợp nhất", "lợi nhuận sau thuế hợp nhất"]}` gives `(("consolidated",
    ("lnst hợp nhất", "lợi nhuận sau thuế hợp nhất")),)`.
  - `test_scope_alias_duplicating_another_nodes_alias_is_rejected`: a scoped alias equal (after
    `fold_text`) to another node's plain alias, in the same template, raises the existing
    duplicate-alias error.
  - `test_scope_aliases_bad_shape_is_rejected`: a list instead of a mapping, an empty list, or a
    non-string alias each raise.
  - `test_omitted_optional_keys_default`. A leaf entry and a derived entry built with
    `from_entries`, **without** `description` or `scope_aliases`, give `description is None` and
    `scope_aliases == ()`.
    - This uses isolated fixture entries. It never asserts on the production YAML, which Task 6
      changes on purpose.
  - `test_production_yaml_still_loads`. `MetricTree.load()` loads without error. That is the
    only assertion on production YAML in this task.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_calculation_metric_tree -v`
  - Expected: the new tests fail. `_check_keys` rejects the unknown key `description`, or the
    attribute is missing.
- [ ] **Step 3: Implement.**
  - Add `description` and `scope_aliases` to both optional-key sets.
  - Parse and validate them in `_parse_leaf` and `_parse_derived`.
  - In `_validate`, feed the folded scoped aliases into the same `owners` uniqueness check as plain
    aliases.
  - `_alias_index` and `find_by_alias` stay plain-alias only (plan call).
- [ ] **Step 4: Run the tree tests and the calculation suites.**
  - Run: `python -X utf8 -m unittest tests.test_calculation_metric_tree tests.test_calculation_metric_data tests.test_calculation_helpers tests.test_calculation_golden tests.test_calculation_proposals -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(calculation): optional description and scope_aliases on metric nodes`

**Completion:** both keys round-trip. Existing YAML and formulas load identically.

---

## Task 3: Dimensions: YAML, date parser and period support (§5.3, F6, F10, T4 annual, R3 half-year)

**Objective:** The annual terms move to YAML, together with verified fiscal year-ends and the one
date parser. `period_support` reproduces `_annual` and adds the fiscal-year-end rule.

**Files:**
- Create: `config/semantic/dimensions.yaml`. Its content is exactly the spec §5.3 block: `scopes`,
  then `periods.annual.{words, phrases, explicit}`, then `fiscal_year_end_dates: true`.
- Create: `config/semantic/fiscal_year_ends.yaml` with the content `{}` and a header comment that
  says who fills it and how (Task 15).
- Create: `src/semantic/dimensions.py`
- Test: `tests/test_semantic_dimensions.py` (new)

**Interfaces:**
- Produces, in `src/semantic/dimensions.py`:
  - `PeriodSupport = Literal["supported", "unverified", "unsupported"]`.
  - `@dataclass(frozen=True) class Scope: id: str; label_vi: str; aliases: tuple[str, ...]`.
  - `@dataclass(frozen=True) class AnnualTerms: words: tuple[str, ...]; phrases: tuple[str, ...];
    explicit: tuple[str, ...]`. It has these methods:
    - `mask_explicit(folded: str) -> str`;
    - `is_annual_wording(period: str) -> bool`, today's `_annual` minus the `None` case: fold,
      blank `phrases`, split on `[a-z]+|\d+`, then every token is a word or a 4-digit year.

    All terms are folded at load.
  - `@dataclass(frozen=True) class Dimensions: scopes: tuple[Scope, ...]; annual: AnnualTerms;
    fiscal_year_end_dates: bool`.
  - `load_dimensions(path: Path) -> Dimensions`.
  - `load_fiscal_year_ends(path: Path) -> dict[str, dict[int, tuple[int, int]]]`, mapping ticker →
    {year → (month, day)}.
  - `find_dates(text: str) -> frozenset[tuple[int, int, int]]`, returning (year, month, day). It
    takes **raw** text, never folded text.
  - `mask_dates(text: str) -> str`. It takes **raw** text and returns
    `unicodedata.normalize("NFC", text)` with every date span replaced by `" "`. Callers fold the
    result afterwards when they need folded text.
  - `date_labels(text: str) -> set[str]`, giving `{"date:YYYY-MM-DD", …}`, from raw text.
  - `period_support(period: str | None, ticker: str | None, year: int | None, *, annual:
    AnnualTerms, fiscal_year_ends: Mapping[str, Mapping[int, tuple[int, int]]]) -> PeriodSupport`.
  - `DimensionError(ValueError)`. Every load error names the file, the key and the reason.
- **Dates are recognized before any folding.** `fold_text` turns `/`, `-` and `.` into spaces:
  "30/09/2017" becomes "30 09 2017", verified on 2026-11-27. So the date regexes run on
  `unicodedata.normalize("NFC", text)`, compiled with `re.IGNORECASE`, accepting the accented and
  the unaccented spelling of each word. Spans index that NFC string.
  - `(?<!\d)(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})(?!\d)`. The separator is captured, so the two
    separators must match.
  - `(?<!\w)(?:(?:ngày|ngay)\s+)?(\d{1,2})\s+(?:tháng|thang)\s+(\d{1,2})\s+(?:năm|nam)\s+(\d{4})(?!\d)`.
  - `src.preprocess.cleaner.fold_text` is **not** modified. Its behaviour is pinned by
    `test_fold_text_unchanged`.
- Date-only period connectors (folded): `{"vao", "den", "tai", "ngay"}`.
- `period_support` algorithm (spec §5.3 table plus the plan call):

  ```
  None                                   -> supported
  dates = find_dates(period)
  no dates: annual.is_annual_wording     -> supported, else unsupported
  len(dates) != 1, or fold_text(mask_dates(period)).split() not all connectors -> unsupported
  (y, m, d) not a real calendar date (datetime.date raises) -> unsupported
  entry = fiscal_year_ends.get(ticker, {}).get(year)
  entry is None                          -> unverified
  y == year and (m, d) == entry          -> supported
  otherwise                              -> unsupported
  ```

- [ ] **Step 1: Write the failing tests** in `tests/test_semantic_dimensions.py`:
  - `test_annual_equivalence_with_today` (T4). Copy the two phrase lists from
    `tests/test_agent_agent.py::test_annual_periods_supported`:
    - true: `None, "năm", "cả năm 2023", "Năm tài chính 2023", "FY2023", "12 tháng", "2023", "cuối
      năm", "Cuối năm 2022", "tại cuối năm"`;
    - false: `"quý 2", "Q2/2023", "6 tháng đầu năm", "H1", "nửa đầu năm", "9 tháng", "tháng 12",
      "bán niên", "lũy kế", "cuối quý 2", "cuối kỳ", "cuối", "cuối tháng 6 năm 2023"`.

    Assert `period_support(p, "VNM", 2023, …)` is `"supported"` for every true phrase and
    `"unsupported"` for every false one. Load the real `config/semantic/dimensions.yaml` and an
    empty FYE mapping.
  - `test_yaml_terms_equal_agent_constants`. `words` equals today's `_ANNUAL_WORDS` set, and
    `phrases` folds to `["12 thang", "cuoi nam"]`.
  - `test_half_year_is_unsupported`. `"nửa cuối năm"`, `"nửa đầu năm"`, `"nửa năm đầu"` and
    `"nửa năm cuối"` all give `"unsupported"`.
  - `test_fiscal_year_end_rule` (F6). With `{"FIT": {2015: (12, 31)}, "HSG": {2017: (9, 30)}}`:
    - "31/12/2015", FIT 2015 → supported;
    - "30/09/2017", HSG 2017 → supported;
    - "31/12/2017", HSG 2017 → unsupported;
    - "31/12/2016", FIT 2016 → unverified;
    - "vào ngày 31/12/2015" and "đến ngày 31/12/2015", FIT 2015 → supported;
    - "31/12/2015", FIT 2016 → unverified, because FIT has no 2016 entry.
  - `test_date_with_other_text_or_two_dates_is_unsupported`. Each of "năm 2017 (30/06/2017)", "từ
    01/01/2017 đến 31/12/2017" and "quý 3 30/09/2017", for HSG 2017, gives unsupported.
  - `test_impossible_date_is_unsupported`. "31/02/2017" gives unsupported for HSG 2017 and for VNM
    2017, which has no entry. `find_dates("31/02/2017") == {(2017, 2, 31)}`.
  - `test_find_dates_notations`. Each of "30/09/2017", "30-09-2017", "30.09.2017", "ngày 30 tháng 9
    năm 2017" and "30 tháng 09 năm 2017" gives `{(2017, 9, 30)}`.
  - `test_find_dates_ignores_surrounding_punctuation` (Review Focus 2). "ngày 30/09/2017?",
    "(31/12/2015)" and "31/12/2015," are each one date. `period_support("30/09/2017.", "HSG",
    2017, …) == "supported"`.
  - `test_non_dates_are_not_dates`. "Q2/2023", "2019-2020", "6/2023", "12 tháng" and "năm 2023"
    give an empty set.
  - `test_mask_dates_and_labels`.
    - `date_labels("tại ngày 30/09/2017") == {"date:2017-09-30"}`.
    - `fold_text(mask_dates("tại ngày 30/09/2017")).split() == ["tai", "ngay"]`.
    - `fold_text(mask_dates("Ngày 30 Tháng 9 Năm 2017 là")).split() == ["la"]`.
  - `test_dates_need_raw_text`. `find_dates(fold_text("30/09/2017")) == frozenset()`. This pins
    the contract that callers pass raw text: folding destroys the separators.
  - `test_fold_text_unchanged`. `fold_text("30/09/2017") == "30 09 2017"` and
    `fold_text("Q2/2023") == "q2 2023"`. These are today's values; the shared cleaner is untouched.
  - `test_nfd_input`. `find_dates(unicodedata.normalize("NFD", "ngày 30 tháng 9 năm 2017")) ==
    {(2017, 9, 30)}`.
  - `test_explicit_mask_boundaries`. On folded text, `mask_explicit` removes "cả năm" from "ca nam
    2023" and "fy" from "fy2023", and does not touch "annually".
  - `test_load_validations` (T3 part). Each failing fixture raises `DimensionError` whose message
    names the file:
    - an unknown top-level key;
    - an unknown key under `periods.annual`;
    - a scope without `label_vi`;
    - a bad FYE date `"9-30"`;
    - a non-calendar FYE date `"02-30"`.
  - `test_fiscal_year_ends_rejects_string_year_and_duplicate_keys` (Review Focus 3).
    - `HSG: {"2017": "09-30"}` raises.
    - A duplicate ticker key raises. So does a duplicate year under one ticker. Write both as raw
      YAML text to a temp file.
  - `test_empty_fiscal_year_ends_loads`. The shipped file loads to `{}`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_dimensions -v`
  - Expected: `ModuleNotFoundError: No module named 'src.semantic.dimensions'`.
- [ ] **Step 3: Implement** `src/semantic/dimensions.py` and the two YAML files.
  - Detect duplicate keys with a `yaml.SafeLoader` subclass whose `construct_mapping` raises on a
    repeated key.
  - Ticker validation against the registry is **not** done here; Task 4 does it.
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_dimensions -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(semantic): dimensions YAML, one date parser and period support`

**Completion:** T4's annual equivalence passes. The F6 and F10 `period_support` cases pass. Half-year
wording is unsupported.

---

## Task 4: `SemanticLayer` core, load checks and `python -m src.semantic.check` (§5.4, F3, F9, T3, T4 scopes, T7-6)

**Objective:** One stateless facade gives:
- the recognition-term index across templates;
- metric resolution with three statuses;
- scope terms;
- period support;
- load checks 1–4 and the check CLI.

**Files:**
- Create: `src/semantic/layer.py`, `src/semantic/check.py`
- Modify: `src/semantic/__init__.py`, which exports `SemanticLayer`, `default_layer`,
  `MetricMatch`, `MetricMention`, `MetricTerm`, `PeriodSupport` and `SemanticError`
- Test: `tests/test_semantic_layer.py` (new); `tests/test_semantic_boundary.py` (add T7-6)

**Interfaces:**
- Consumes:
  - from Task 1, `EntityRegistry` and `definition()`;
  - from Task 2, `LeafDef` and `DerivedDef` with `scope_aliases`;
  - from Task 3, `load_dimensions`, `load_fiscal_year_ends`, `period_support`, `AnnualTerms` and
    `Dimensions`.
- Produces, in `src/semantic/layer.py`:
  - `DEFAULT_SEMANTIC_DIR = Path(__file__).resolve().parents[2] / "config" / "semantic"` and
    `DEFAULT_COMPANIES_CSV = … / "data" / "code_stock.csv"`. These must not use
    `config.settings`.
  - `class SemanticError(ValueError)`.
  - `@dataclass(frozen=True) class MetricMatch: status: Literal["matched", "inapplicable",
    "unrecognized"]; node_id: str | None; implied_scope: str | None`. `node_id` is set for
    `matched` and for `inapplicable`; the recognized node is reported but not used.
  - `@dataclass(frozen=True) class MetricMention: node_id: str; implied_scope: str | None; start:
    int; end: int`. Spans index `fold_text(text)`.
  - `@dataclass(frozen=True) class MetricTerm: id: str; templates: tuple[str, ...]; labels:
    tuple[str, ...]; aliases: tuple[str, ...]; scoped_aliases: tuple[tuple[str, str], ...];
    descriptions: tuple[str, ...]`. A `scoped_aliases` entry is (alias, scope).
  - `class SemanticLayer` with the attributes `tree`, `entities`, `templates`, `dimensions` and
    `fiscal_year_ends`. `fingerprint` is added in Task 5.
  - Its methods, exactly the spec §5.4 signatures plus `mask_annual`:
    - `load(cls, metrics_dir=DEFAULT_METRICS_DIR, semantic_dir=DEFAULT_SEMANTIC_DIR, registry=None,
      templates=None)`. Defaults: `EntityRegistry.from_csv(DEFAULT_COMPANIES_CSV)` and
      `load_ticker_templates()`.
    - `metric_ids() -> frozenset[str]`;
    - `metric_vocabulary() -> list[MetricTerm]`, sorted by id;
    - `resolve_metric(text, template) -> MetricMatch`;
    - `resolve_id(metric_id, template) -> MetricMatch`;
    - `metric_mentions(text) -> tuple[MetricMention, ...]`, in text order and longest first,
      non-overlapping, over whole words;
    - `find_metrics(text) -> set[str]`;
    - `metric_phrase_pattern() -> re.Pattern`, over folded text, longest first;
    - `is_metric_term(token) -> bool`, true when the folded token is a complete recognition
      term, not merely a word of one (F4 amendment (user-approved 2026-11-28));
    - `scope_terms() -> dict[str, tuple[str, ...]]`, mapping scope id to its folded aliases;
    - `find_scopes(text) -> set[str]`;
    - `period_support(period, ticker, year) -> PeriodSupport`;
    - `states_annual(text) -> bool`;
    - `mask_annual(folded) -> str`.
  - `default_layer() -> SemanticLayer` is `functools.lru_cache(maxsize=1)` over
    `SemanticLayer.load()`.
  - In `src/semantic/check.py`, `check(metrics_dir=…, semantic_dir=…) -> str` loads the layer and
    returns a summary: the counts of nodes per template, recognition terms, scopes and FYE entries.
    `main() -> int` prints the summary and returns 0, or prints the error and returns 1. The module
    ends with `if __name__ == "__main__": raise SystemExit(main())`.
- Term index, built once in `__init__`:
  - It is a `dict[str, tuple[str, str | None]]` from folded term to (id, implied scope), built over
    both templates.
  - Load check 1 raises `SemanticError` when one folded term maps to two different (id, scope)
    values. It also raises when a term is both a plain and a scoped alias of one node.
  - A label repeated among its own node's aliases is one term, not a conflict.
- Load check 2: no word of any recognition term equals a registry ticker, compared casefolded.
- Load check 3: every `scope_aliases` key is a scope id in `dimensions.yaml`.
- Load check 4: every FYE ticker is known to the registry (`company_name(t) is not None`).
- `resolve_metric(text, template)` takes the first, longest mention:
  - no mention → `unrecognized`;
  - the node's id does not apply to the template (`tree.applies`) → `inapplicable`;
  - else → `matched`, with the implied scope.

  It never retries a shorter term (F3).
- `resolve_id`:
  - an unknown id → `unrecognized`;
  - an id that does not apply → `inapplicable`;
  - else → `matched`, with `implied_scope=None`.
- `find_scopes(text)`: fold the text, blank `metric_phrase_pattern()` matches, then match the
  scope aliases whole-word. This reproduces today's `_SCOPES`.

- [ ] **Step 1: Write the failing tests** in `tests/test_semantic_layer.py`. Load the module-level
  `LAYER = SemanticLayer.load()` once.
  - `test_f3_bank_parent_share_is_inapplicable`.
    `LAYER.resolve_metric("lợi nhuận sau thuế thuộc cổ đông công ty mẹ", "bank")` gives
    `MetricMatch("inapplicable", "profit_after_tax_parent_share", None)`. It is never
    `profit_after_tax`.
  - `test_f9_labels_are_recognized`. For every node in both templates, `LAYER.find_metrics(label)`
    contains that node's id. This covers the 9 nodes whose label was not an alias, among them
    `days_inventory`, `roe`, `roa` and `loan_to_deposit`.
  - `test_inapplicable_for_corporate_only_term`. `resolve_metric("hàng tồn kho", "bank").status ==
    "inapplicable"`.
  - `test_unrecognized`. `resolve_metric("chỉ tiêu lạ", "corporate").status == "unrecognized"`,
    and `resolve_id("no_such_id", "corporate").status == "unrecognized"`.
  - `test_resolve_id_inapplicable`. `resolve_id("inventories", "bank").status == "inapplicable"`.
    `inventories` is the corporate-only "Hàng tồn kho" leaf, verified on 2026-11-27.
  - `test_canonical_id_not_recognized_in_text`. `find_metrics("net_revenue của VNM") == set()`.
    `find_metrics("roe của VNM")` contains `roe`, because `roe` is also an alias.
  - `test_longest_first_and_spans`. `metric_mentions("Doanh thu thuần và LNST")` gives two mentions
    in text order. The first id is `net_revenue`, and `start`/`end` index the folded text.
  - `test_terms_are_folded_from_nfd_and_case` (Review Focus 1).
    - A temp metrics copy whose new alias is written as `unicodedata.normalize("NFD", "Tỷ Lệ Thử")`
      loads, and `find_metrics("tỷ lệ thử")` finds it.
    - A second copy with an alias `"LNST"` on another node raises `SemanticError`, through load
      check 1 or the tree's duplicate check.
  - `test_is_metric_term`. `is_metric_term("CFO")` and `is_metric_term("cfo")` are true.
    `is_metric_term("VNM")` is false.
  - `test_scope_equivalence_with_today` (T4). For each test phrase that `tests/test_query_validation.py`
    uses for scope, `find_scopes(p)` equals the labels of today's regex
    `_labels(_METRIC_PHRASES.sub(" ", fold_text(p)), _SCOPES)`.
    - Freeze today's expected labels in the test as literals. Compute them once with the current
      validator before Task 8 changes it.
    - Include "LNST thuộc cổ đông công ty mẹ" → `set()`, "báo cáo riêng" → `{"separate"}` and "hợp
      nhất" → `{"consolidated"}`.
  - `test_period_support_delegates` and `test_states_annual`.
    - `period_support(None, "VNM", 2023) == "supported"`.
    - `states_annual("Còn cả năm 2023 thì sao?")` is true. `states_annual("Còn năm 2023 thì sao?")`
      is false.
  - `test_layer_holds_no_history` (R2-13). Run `inspect.signature` over every public method of
    `SemanticLayer`. No parameter is named `history`, `qa_history`, `turns` or `plan`. After load,
    `vars(LAYER)` has no key containing `history`.
  - `test_load_checks` (T3 rest). Each case is a temp copy of `config/metrics` and
    `config/semantic`, with one edit, and raises `SemanticError`, or the tree's load error where
    noted:
    - the same alias mapping to different ids across templates;
    - a `label_vi` equal to another node's alias;
    - a term that is both a plain and a scoped alias of one node;
    - an alias token equal to a ticker: add alias `vnm` to a leaf;
    - an unknown scope in `scope_aliases`;
    - an FYE entry for an unknown ticker;
    - unknown key, unknown reference, cycle, unit mismatch and duplicate alias within a template,
      each through the tree's existing error. These pin that `SemanticLayer.load` surfaces them.
  - `test_load_error_names_file_id_and_reason`. For the cross-template conflict case, the
    `SemanticError` message contains the YAML file name, the node id and the conflicting term.
  - In `tests/test_semantic_boundary.py`, `test_check_cli_exits_zero` (T7-6).
    `[sys.executable, "-X", "utf8", "-m", "src.semantic.check"]` gives returncode 0, and stdout
    contains `corporate`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_layer tests.test_semantic_boundary -v`
  - Expected: `ImportError: cannot import name 'SemanticLayer'`.
- [ ] **Step 3: Implement** `layer.py`, `check.py` and the `__init__` exports.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_layer tests.test_semantic_boundary tests.test_semantic_dimensions -v`
  - Expected: all OK.
  - Then run: `python -X utf8 -m src.semantic.check`. Expected: a summary and exit 0.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(semantic): SemanticLayer facade with terminal metric statuses and load checks`

**Completion:** F3, F9, T3 and T4 (scopes) pass. T7-6 passes. No consumer uses the layer yet.

---

## Task 5: Semantic fingerprint (§5.8, T8 layer part)

**Objective:** A deterministic hash of the effective definitions, injected objects included.

**Files:**
- Modify: `src/semantic/layer.py`. Add `SEMANTIC_FINGERPRINT_VERSION = 1`,
  `fingerprint_document(layer) -> dict` and the attribute `fingerprint: str`, computed in `load`.
- Modify: `src/extraction/templates.py`. Add `TickerTemplates.items(self) ->
  tuple[tuple[str, str], ...]`, sorted by ticker, over `_mapping`.
- Test: `tests/test_semantic_fingerprint.py` (new); `tests/test_extraction_templates.py` (one test
  for `items()`)

**Interfaces:**
- Consumes: `EntityRegistry.definition()` (Task 1), and the `LeafDef` and `DerivedDef` fields
  (Task 2).
- Produces:
  - `SemanticLayer.fingerprint`, 64 lowercase hex characters.
  - `fingerprint_document(layer)`, with the keys `version`, `leaves`, `derived`, `dimensions`,
    `fiscal_year_ends`, `entities` (`companies`, `keys`) and `templates`. It is encoded exactly as
    the spec §5.8 table and its "Value encoding" list say:
    - formulas as `Formula.text`;
    - `Decimal` as `str`;
    - enums and Literals as `str`;
    - tuples as lists in definition order;
    - sets as sorted lists.
  - `fiscal_year_ends` entries are `[ticker, year, "MM-DD"]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_same_inputs_same_fingerprint`. Two loads give equal fingerprints.
  - `test_hash_seed_independent`. Two fresh subprocesses with `PYTHONHASHSEED=1` and `=2`, each
    printing `SemanticLayer.load().fingerprint`, print equal strings.
  - `test_formatting_does_not_change_fingerprint`. A temp copy rewritten with CRLF line endings, an
    added comment and changed indentation (re-dumped with `yaml.safe_dump(indent=4)`) gives the
    same fingerprint.
  - `test_equal_injected_objects_same_fingerprint`. An injected `EntityRegistry` and an injected
    `TickerTemplates`, built from the same data as the files but with keys inserted in reverse
    order, give the file-loaded fingerprint.
  - `test_each_definition_change_changes_fingerprint`. In a temp copy, change one item, and assert
    each changed fingerprint is unequal to the base and to all the others:
    - an alias;
    - a label;
    - a description;
    - a scope term;
    - an FYE entry;
    - a `code_stock.csv` row;
    - a template assignment.
  - `test_injected_aliases_change_fingerprint` (R3). Use two registries with identical companies,
    `aliases={"sữa": "VNM"}` versus none.
    - First assert that they resolve "sữa" differently (`resolve("sữa")`).
    - Then assert that their fingerprints differ.
  - `test_non_calculation_template_changes_fingerprint` (R3). `TickerTemplates` that differ only in
    one `securities` assignment give different fingerprints.
  - `test_golden_fingerprint`. Build a small fixed layer in a temp dir:
    - leaves `a` and `b` (corporate);
    - derived `c = a / b`;
    - company `AAA`;
    - template `AAA: corporate`;
    - the shipped dimensions and an empty FYE file.

    Pin `self.assertEqual(layer.fingerprint, "<value>")`. To fill the value: run the test once and
    paste the printed value. A comment says that changing it requires bumping
    `SEMANTIC_FINGERPRINT_VERSION`. Also assert `fingerprint_document(layer)["version"] == 1`.
  - In `tests/test_extraction_templates.py`, `test_items_sorted_all_templates`.
    `TickerTemplates({"VJC": "corporate", "ACB": "bank", "FTS": "securities"}).items() ==
    (("ACB", "bank"), ("FTS", "securities"), ("VJC", "corporate"))`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_fingerprint tests.test_extraction_templates -v`
  - Expected: `AttributeError: 'SemanticLayer' object has no attribute 'fingerprint'`.
- [ ] **Step 3: Implement.** Pin the golden value only after the other fingerprint tests pass.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_fingerprint tests.test_extraction_templates tests.test_semantic_layer -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(semantic): fingerprint of the effective semantic definitions`

**Completion:** the T8 layer cases pass, including both R3 injection cases and the golden value.

---

## Task 6: YAML content F1/F2 and the formula guard (§5.2, T2 F1/F2 resolver, T5 formulas)

**Objective:** Make the only allowed YAML content changes, and pin the formulas against the
branch base.

**Files:**
- Modify: `config/metrics/corporate_leaves.yaml`:
  - `net_revenue.aliases` gains `doanh thu`;
  - `profit_after_tax` gains `scope_aliases: {consolidated: [lnst hợp nhất, lợi nhuận sau thuế hợp
    nhất]}`.
- Modify: `config/metrics/bank_leaves.yaml`. `profit_after_tax` gains the same `scope_aliases`.
- Modify: the header comment of `config/metrics/derived.yaml`, documenting the cost-sign
  convention (F5). Comment text only; no formula changes.
- Create: `tests/fixtures/derived_formulas_snapshot.json`, a sorted `{id: [formula texts]}` taken
  from the branch base.
- Test: `tests/test_semantic_layer.py` (add), `tests/test_semantic_guards.py` (new)

**Interfaces:**
- Consumes: `SemanticLayer.resolve_metric` and `metric_mentions` (Task 4).

- [ ] **Step 1: Write the failing tests:**
  - `test_f1_bare_doanh_thu_maps_to_net_revenue`.
    `LAYER.resolve_metric("doanh thu", "corporate") == MetricMatch("matched", "net_revenue",
    None)`.
  - `test_f2_scoped_alias_implies_scope`. In both templates,
    `resolve_metric("LNST hợp nhất", t) == MetricMatch("matched", "profit_after_tax",
    "consolidated")`.
  - `test_plain_lnst_implies_no_scope`. `resolve_metric("LNST", "corporate").implied_scope is None`.
  - In `tests/test_semantic_guards.py`, `test_derived_formulas_unchanged` (T5). The
    `{d.id: [f.text for f in d.formulas]}` of `MetricTree.load()` derived nodes equals the snapshot
    JSON. Create the snapshot in Step 3 from the **base** commit: `git show
    <base>:config/metrics/derived.yaml`, parsed by `MetricTree`, not from the working tree.
  - `test_leaf_codes_and_dimensions_unchanged`. Each leaf's `(id, template, codes, statement_kind,
    period_kind, source, dimension, parent)` equals a second snapshot taken from the base the same
    way. File: `tests/fixtures/leaf_definitions_snapshot.json`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_layer tests.test_semantic_guards -v`
  - Expected: the F1 and F2 tests fail, giving `unrecognized` and `implied_scope None`. The guard
    tests fail because the fixture is missing.
- [ ] **Step 3: Implement.**
  - Generate both snapshots with a one-off command from the base commit, recorded in the commit
    message. The `<base>` placeholder is the Task 0 `feat/advanced-rag` HEAD.
  - Make the three YAML edits.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_layer tests.test_semantic_guards tests.test_calculation_metric_tree tests.test_calculation_metric_data tests.test_agent_metrics tests.test_agent_agent -v`
    The two agent suites are guards: the F1 alias also reaches today's `find_by_alias` path in
    `map_metrics`.
  - Then run: `python -X utf8 -m src.semantic.check`
  - Expected: all OK, and exit 0.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(metrics): bare "doanh thu" alias and consolidated scoped aliases (F1, F2)`

**Completion:** F1 and F2 resolve. The formula and leaf snapshots match the base.

---

## Task 7: Generated planner vocabulary (§5.5 planner, T1-1/T1-5 shape, T5 prompt guard)

**Objective:** The `{catalog}` block is generated from `metric_vocabulary()`. Rules 5, 6 and 10 get
the R2/R3 sentences. No literal metric id remains in the template.

**Files:**
- Modify: `src/query_paraphrase/prompts.py`:
  - `_catalog_lines()` is replaced by `vocabulary_block(semantic) -> str`;
  - rule 5, rule 6 and rule 10 of `_INSTRUCTIONS` change;
  - `build_paraphrase_prompt(question, history, *, settings, feedback=None, semantic=None)`.
- Test: `tests/test_query_paraphrasing.py` (prompt tests), `tests/test_semantic_guards.py`

**Interfaces:**
- Consumes: `SemanticLayer.metric_vocabulary()`, `scope_terms()` and `default_layer()`.
- Produces:
  - `vocabulary_block(semantic: SemanticLayer) -> str`. It has one line per `MetricTerm`:
    `- {id} [{', '.join(templates)}]: {' / '.join(labels)}; {', '.join(aliases)}`. Then, if there
    are scoped aliases, `; {alias} (scope: {scope})` for each. Then, for each description,
    ` — {description}`.
  - Terms are shown **as written** (NFC, lowercase), with diacritics, so the planner reads real
    Vietnamese. Folded text would strip the diacritics.
  - Within one line, a term whose folded form was already shown is skipped.
  - The contract "shown = recognized" holds on folded forms. The set of `fold_text(shown term)` is
    exactly the layer's term-index keys.
  - Task 13 uses `len(vocabulary_block(layer))` as `vocabulary_chars`.
- Rule text (Vietnamese, matching the existing rules' language):
  - **Rule 5**, fixed and generic: `metric` takes the id shown before ":" in the vocabulary.
  - **Rule 6**, two parts:
    - one generated line listing `scope_terms()`;
    - one instruction with one exception: a scope word inside a metric phrase does not set `scope`,
      unless the vocabulary lists that phrase with `(scope: …)`; then `scope` is that scope.

    The existing "cổ đông công ty mẹ" example sentence stays. No other scope sentence remains.
  - **Rule 10** gains one sentence. If the referenced turn states a period and the current question
    states none, inherit it through `context_refs["period"]`; never drop it and never replace it
    with a full year.

- [ ] **Step 1: Write the failing tests:**
  - `test_prompt_lists_generated_vocabulary`. `build_paraphrase_prompt("q", [],
    settings=SETTINGS, semantic=LAYER)` contains `vocabulary_block(LAYER)`, and contains
    `"- net_revenue [corporate]:"`.
  - `test_prompt_shows_exactly_recognized_terms` (T1-5, full vocabulary).
    - Parse every term from `vocabulary_block(LAYER)`: labels and aliases split on `" / "`, `", "`
      and `"; "`, and scoped aliases from the `(scope: x)` items.
    - Assert that each term has `LAYER.find_metrics(term) == {that line's id}`.
    - Assert that `{fold_text(t) for t in shown}` equals the layer's term-index keys.
  - `test_scoped_alias_shown_with_scope`. The block contains `"lnst hợp nhất (scope:
    consolidated)"`, as written.
  - `test_rule_6_has_single_exception_sentence`. The prompt contains the exception sentence once,
    and the "cổ đông công ty mẹ" example.
  - `test_rule_10_period_inheritance_sentence`. The sentence is present.
  - In `tests/test_semantic_guards.py`, `test_prompt_template_has_no_metric_id` (T5). No id in
    `LAYER.metric_ids()` occurs as a whole word in `prompts._INSTRUCTIONS`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_query_paraphrasing tests.test_semantic_guards -v`
  - Expected: `ImportError` for `vocabulary_block`, or an assertion failure.
- [ ] **Step 3: Implement.** Remove the `METRIC_CATALOG` import from `prompts.py`. When `semantic`
  is `None`, use `default_layer()`.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_query_paraphrasing tests.test_semantic_guards tests.test_multi_query -v`
  - Expected: all OK. Existing prompt tests that iterate `METRIC_CATALOG` (line 76) are migrated to
    `LAYER.metric_vocabulary()` in this task. That is a T6 rename only.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(prompts): planner vocabulary generated from the semantic layer`

**Completion:** the prompt's vocabulary is generated, and shown terms equal recognized terms over
the whole vocabulary.

---

## Task 8: Validator metrics and scopes on the layer; paraphraser `semantic` (§5.5 validator, F2, F4, F9, scope conflicts, T6)

**Objective:** The validator uses the layer for metric ids, recognition, masking, scopes and
metric-term-not-ticker. The paraphraser wires one layer through. Existing tests move to tree ids.

**Files:**
- Modify: `src/query_paraphrase/validator.py`:
  - delete the module-level `_METRIC_PHRASES` and `_SCOPES`;
  - `_facts`, `_bare_follow_up`, `_unknown_entities` and `_subquery_issues` (the metric checks)
    take `semantic`;
  - add `_scope_conflict_issues`;
  - `validate_plan(..., semantic=None)`.
- Modify: `src/query_paraphrase/paraphraser.py`. `QueryParaphraser.__init__(..., semantic=None)`,
  passed to `build_paraphrase_prompt` and `validate_plan`.
- Test, new tests and migration: `tests/test_query_validation.py`.
- Test, migration only (R/N kinds, Global Constraints): `tests/test_multi_query.py`,
  `tests/test_query_paraphrasing.py`, `tests/test_agent_agent.py`, `tests/test_agent_experiment.py`.
  - The agent and experiment fixtures pass through `QueryParaphraser`, and so through the
    validator.
  - The simulation in "Intentional behaviour changes" shows them failing with
    `metric_not_normalized`, `missing_metric` and `search_text_conflict` until they are
    normalized.
- Modify (F4 amendment (user-approved 2026-11-28)): `src/semantic/layer.py`, `is_metric_term` only: whole-term membership;
  the word set it used is removed. Test: `tests/test_semantic_layer.py` (add).
- No other file is edited in this task. `src/agent/metrics.py` still holds `CATALOG_TO_TREE`, and
  N fixtures keep their `metric_text`, so mapping stays on the alias path until Task 10.

**Interfaces:**
- Consumes: `metric_ids`, `find_metrics`, `metric_mentions`, `metric_phrase_pattern`,
  `find_scopes`, `is_metric_term`, `resolve_metric` and `default_layer` (Task 4).
- Produces:
  - `validate_plan(raw, question, qa_history=None, *, registry, settings, semantic=None)`.
  - `QueryParaphraser(llm, *, registry=None, settings=None, semantic_reviewer=None,
    provider_errors=..., semantic=None)`. The layer rule:
    - `semantic` given → its `entities` is the registry;
    - `registry` only → `SemanticLayer.load(registry=registry)`;
    - neither → `default_layer()`;
    - both, with `semantic.entities is not registry` → `ValueError`.
- Question scope facts: `find_scopes(question) | {m.implied_scope for m in
  metric_mentions(question) if m.implied_scope}`.
- Subquery checks, in `_subquery_issues`, next to the metric checks:
  - `sq.metric not in semantic.metric_ids()` → `unknown_metric`, with the message's "catalog"
    replaced by "semantic layer";
  - `metric_mismatch` and `metric_not_normalized` use `semantic.find_metrics`.
- `_scope_conflict_issues(plan, question, semantic)`:
  - **Binding.** The implied scope S of a subquery comes from the first source in this list that
    gives one:
    1. the first mention in `sq.metric_text`, when `metric_text` has a mention. Its implied scope,
       possibly `None`, is S.
    2. the mentions of `sq.metric` in the subquery's own `sq.question`, if there is at least one and
       all of them carry the same implied scope.
    3. the mentions of `sq.metric` in the original `question`, under the same rule: at least one,
       and all with the same implied scope.
    4. otherwise S is unbound, and no `scope_alias_conflict` is raised for this subquery.

    A metric id that occurs several times with different implied scopes never binds by id alone.
    Coverage, `invented_scope` and `search_text_conflict` still apply to that subquery.
  - `sq.scope` set, S bound and not `None`, and `sq.scope` ≠ S → INVALID `scope_alias_conflict`,
    with the subquery id.
  - The question has exactly one mention, it implies S, and `find_scopes(question)` contains some
    T ≠ S → CLARIFY `conflicting_scope`, with no subquery id.
  - `scope=None` gives `missing_scope` through the existing coverage rule. Add no new code for it.
- `_unknown_entities` additionally drops candidates where `semantic.is_metric_term(candidate)`
  (F4): only a candidate that is a whole recognition term. A word of a longer term stays a
  candidate (F4 amendment (user-approved 2026-11-28)).

- [ ] **Step 1: Migrate the fixtures (T6), then write the new failing tests.**
  - **R renames**, in the five test files listed:
    - `revenue` → `net_revenue`;
    - `consolidated_profit_after_tax` → `profit_after_tax` plus `scope="consolidated"`;
    - `net_revenue`, `profit_before_tax`, `profit_after_tax` and `profit_after_tax_parent_share`
      stay as they are;
    - `LABELS` comes from `{t.id: t.labels[0] for t in default_layer().metric_vocabulary()}`.
  - **N normalizations.** Set `metric=` and keep `metric_text`. Every answer, refusal, event-order
    and LLM-call-count assertion stays unchanged.
    - `tests/test_agent_agent.py`:
      - every `metric_text="chi phí lãi vay"` fixture gains `metric="interest_expense"`. That is
        lines 17, 105, 117 and 201, and `LOOKUP_PLAN`.
      - the `metric="revenue"` fixtures at lines 81, 96, 132, 142 and 153 become `net_revenue`
        (R).
    - `tests/test_agent_experiment.py`:
      - every `metric_text="chi phí lãi vay"` fixture gains `metric="interest_expense"`: lines 58,
        60, 70, 71 and 250.
      - `ROE_PLAN` (line 79) gains `metric="roe"`.
    - `tests/test_query_validation.py`: the fixtures whose question names a now-recognized line
      item, with the plan holding only `metric_text`. These are:
      - `EntityTests.test_finance_acronyms_and_period_tokens_are_not_entities`;
      - `PreservationTests.test_operation_intent_must_match_question`;
      - `ReviewFixRoundOneTests.test_line_items_are_not_operation_cues_and_aggregate_needs_operands`
        (the "Tổng lợi nhuận kế toán trước thuế" case);
      - `test_total_and_ratio_line_items_are_lookups_for_one_company_year` (the "hàng tồn kho" and
        "vốn chủ sở hữu" cases);
      - the `own_metric` half of `test_metric_inheritance_needs_metric_reference_or_bare_follow_up`.

      Each gains the id that `default_layer().find_metrics(question)` returns. Their asserted
      statuses do not change.
  - **I changes**, exactly as tabled in "Intentional behaviour changes": I1, I2, I3 and I5. I4
    belongs to Task 10.
  - **Inventory check.** Before Step 3, list every fixture changed in Step 1 with its kind (R, N or
    I) in the task report. The list must match the simulation's 43 post-rename failures, plus the
    rename-only ones. A fixture outside it is a stop-and-report finding.
  - New tests in `tests/test_query_validation.py`, using the existing `sq()` and `plan()` helpers
    and `REGISTRY`/`SETTINGS`:
    - `test_f2_scoped_alias_with_scope_is_valid`. "LNST hợp nhất của VJC năm 2023 là bao nhiêu?",
      `metric="profit_after_tax", scope="consolidated"` → `valid`.
    - `test_scoped_alias_with_other_scope_conflicts`. `scope="separate"` → `invalid`, and
      `scope_alias_conflict` is in the codes.
    - `test_scoped_alias_without_scope_is_missing_scope`. `scope=None` → `invalid`, and
      `missing_scope` is in the codes.
    - `test_contradictory_question_needs_clarification`. "LNST hợp nhất trên báo cáo riêng của VJC
      năm 2023?" → `needs_clarification`, and `conflicting_scope` is in the codes.
    - `test_two_metric_scope_comparison_is_valid`. The question is "So sánh LNST hợp nhất với lợi
      nhuận sau thuế trên báo cáo riêng của VJC năm 2023". The plan has two subqueries,
      `profit_after_tax` with `consolidated` and `profit_after_tax` with `separate`, plus
      `operation="compare"` and a compare relationship. Run it under three `subTest` variants:
      - (a) `metric_text` set on both subqueries ("LNST hợp nhất" and "lợi nhuận sau thuế");
      - (b) **`metric_text=None` on both**, with each `sq.question` naming its own phrase ("LNST hợp
        nhất của VJC năm 2023" and "Lợi nhuận sau thuế trên báo cáo riêng của VJC năm 2023");
      - (c) `metric_text=None` on both, with each `sq.question` naming only the plain phrase "lợi
        nhuận sau thuế".

      All three give `valid`, with no `scope_alias_conflict`.
      - In (b), binding rule 2 gives `consolidated` and `None` respectively.
      - In (c), rule 2 gives S = `None` for both subqueries, and a `None` scope never conflicts.
    - `test_repeated_metric_does_not_bind_by_id`. The same question, with the `separate` subquery's
      `metric_text=None` and a generic `sq.question` ("Lợi nhuận VJC 2023"), has no
      `scope_alias_conflict` for that subquery.
    - `test_single_mention_binds_by_id`. "LNST hợp nhất của VJC năm 2023?" with `metric_text=None`,
      a generic `sq.question` and `scope="separate"` gives `scope_alias_conflict`, through binding
      rule 3.
    - `test_f4_cfo_is_not_unknown_entity`. A question with "CFO của VJC năm 2023" and
      `metric="cfo"` has no `unknown_entity` issue.
    - `test_f4_alias_word_is_still_unknown_entity` (F4 amendment (user-approved 2026-11-28)). "Doanh thu {code} năm 2023?"
      for unregistered codes that are words of longer terms (SAN, TIN, VON, CAP), with
      `metric="net_revenue"`, gives `needs_clarification` with `unknown_entity`, for a null
      ticker and for a plan ticker VJC. In `tests/test_semantic_layer.py`,
      `test_is_metric_term_is_whole_term_only`: false for "SAN", "TIN", "VON", "thu" and "EPS"
      (only "eps cơ bản" is a term); true for "LNST", "ROE", "EBIT".
    - `test_f9_label_only_question_is_valid`. For each of the 9 label-not-alias nodes, a question
      that uses only its label, with `metric=<id>`, is `valid`. Pick a ticker of the node's
      template: VJC for corporate, ACB for bank. The 9 ids come from the F9 computation in the
      spec: `fold_text(label_vi)` is not among the node's own folded aliases. Compute them in the
      test from `MetricTree.load()` and assert that there are exactly 9 (node, template) cases.
      F1 and F2 add no label, so the count is unchanged.
    - `test_f7_scope_labels_unchanged`. The existing validator scope phrases produce the same scope
      facts (`_facts(...)["scope"]`) as the frozen literals from Task 4.
  - In `tests/test_query_paraphrasing.py`:
    - `test_paraphraser_with_registry_only_builds_layer_on_that_registry` (Review Focus 4). With an
      injected `REGISTRY`, `paraphraser._semantic.entities is REGISTRY`, and its fingerprint
      differs from `default_layer().fingerprint` when `REGISTRY` differs from the CSV.
    - `test_paraphraser_rejects_mismatched_registry_and_semantic`. A `ValueError` is raised.
    - `test_paraphraser_passes_layer_to_prompt_and_validator`. A fake LLM captures the prompt,
      which contains `vocabulary_block(layer)`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_query_validation tests.test_multi_query tests.test_query_paraphrasing -v`
  - Expected: the migrated tests fail with `unknown_metric` (for example `'net_revenue' is not a
    catalog metric ID` where the catalog lacks it), and the new tests fail.
- [ ] **Step 3: Implement.** Remove the `METRIC_CATALOG` and `find_metrics` imports from
  `validator.py`. Thread `semantic` through the helpers as a parameter, not as module state.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_query_validation tests.test_multi_query tests.test_query_paraphrasing tests.test_query_contracts tests.test_agent_agent tests.test_agent_experiment tests.test_agent_metrics -v`
  - Expected: all OK.
  - The task report lists every migrated fixture by kind. Only I1, I2, I3 and I5 change an
    expectation.
- [ ] **Step 5: Commit, once authorized.** The message names I1, I2, I3 and I5 and the spec section
  for each. Message: `feat(validator): metric and scope checks from the semantic layer (F2, F4,
  F9)`

**Completion:**
- The validator and the paraphraser import no catalog.
- F2, F4, F9 and the scope conflicts pass, including the `metric_text=None` comparison.
- The agent and experiment suites are green, with their answer, refusal and orchestration
  assertions unchanged.

---

## Task 9: Validator periods: dates, half-year and follow-up preservation (§5.5 R2/R3, F10, T2 R2 cases 1–12, R3 half-year, P1–P11)

**Objective:** Dates and half-year wording become period facts. Referenced periods cannot be
silently dropped. The context-check migration table is implemented exactly.

**Files:**
- Modify: `src/query_paraphrase/validator.py`:
  - `_PERIODS` gains h1 `\bnua (?:dau nam|nam dau)\b` and h2 `\bnua (?:cuoi nam|nam cuoi)\b`, as
    alternatives in the existing `h1`/`h2` entries;
  - `_facts` and `_values` add `date_labels`, computed on the **raw** text or `period`, never on
    the folded one;
  - add `_mask_periods(text) -> str`. It takes **raw** text and returns
    `fold_text(mask_dates(text))` with the `_PERIODS` matches blanked. Dates are masked before
    folding, because folding removes their separators (review R4, finding 1);
  - `_bare_follow_up` and the `context_overrides_question` branch change;
  - add `_period_context_issues`;
  - `validate_plan` calls it.
- Test: `tests/test_query_period_context.py` (new); the F10 cases go in
  `tests/test_query_validation.py`

**Interfaces:**
- Consumes: `dimensions.date_labels`, `dimensions.mask_dates`, `SemanticLayer.states_annual` and
  `SemanticLayer.mask_annual`.
- Produces:
  - `_states_period(question, facts, semantic) -> bool`, which is
    `bool(facts["period"]) or semantic.states_annual(_mask_periods(question))`. It is
    computed once per `validate_plan`.
  - `_period_context_issues(plan, question, facts, history, registry, semantic) -> list`, appended
    after `_subquery_issues`. Its algorithm:

    ```
    if no follow-up marker, or _states_period(...): return []
    P(t) = _facts(history[t].question)["period"]  for retained t
    refs(sq) = set(sq.context_refs.values()) & history.keys()
    R(sq) = {t in refs(sq) : P(t) non-empty}      # referenced through ANY context field
    P(u) = {} for a turn u outside the retained history
    if no subquery has refs and any P(t) non-empty:  CLARIFY unresolved_period_context (no sid)
    for sq with R(sq) non-empty:
        p = sq.context_refs.get("period")
        if p is None:                                  # whatever sq.period holds, null or not
            CLARIFY unresolved_period_context (sid)
        elif sq.period is not None and any(P(t) != P(p) for t in R(sq)):
            CLARIFY unresolved_period_context (sid)    # the inherited turn's period is not
                                                       # every referenced turn's period
    for each t with P(t) that some sq references (any field):
        carriers = sqs with t in R(sq), p = sq.context_refs.get("period") not None,
                   P(p) == P(t) and sq.period not None
        if carriers and P(t) - union(_values(sq)["period"] for sq in carriers):
            CLARIFY unresolved_period_context (no sid)
    ```

  - **Correction (user-authorized 2026-11-28, CP2 review finding 1).** The pseudocode above
    replaces the first version, which checked only turns referenced through
    `context_refs["period"]`. With it, a period reference to one turn silently satisfied another
    referenced turn: `context_refs={"metric": 0, "period": 1}` with a quarter in turn 0, no
    period in turn 1 and `period="năm 2023"` was `valid`, so the referenced quarter became an
    annual plan. Spec §5.5 counts a turn as referenced "for any field" and requires "the subquery
    must inherit it", so every referenced turn with period facts is checked. A period reference to
    another turn satisfies it only when that turn states the same period facts. A subquery with
    `context_refs["period"]` set and a null `period` is still left to `context_ref_unused`
    (INVALID), so no `unresolved_period_context` is added on top of it.

  - **A non-null period does not exempt a subquery** (review R4, finding 2). In both loops, a
    `period` with no recognized label counts as keeping nothing. Examples are "năm 2023" or "cả
    năm". This holds whether or not the subquery references the turn's period.
    - **Why.** Today, `supported()` accepts such a value through `_contains(text, raw)`, because
      "năm 2023" occurs in "…quý 2 năm 2023…" and in "Còn HPG năm 2023 thì sao?".
    - **Evidence.** Both variants were reproduced as `valid` on 2026-11-27.
    - **Result.** Without this rule, a referenced quarter could become an annual answer. This
      implements the spec's "the subquery must inherit it… every label of P(t) must be kept"
      (§5.5). It adds no new rule.
  - Carriers with `period=None` are left to `context_ref_unused` (INVALID), so P8 keeps its exact
    set.
  - `context_value_not_in_history` (a changed, recognized period) stays with the existing code in
    `_subquery_issues`. If it fires together with `unresolved_period_context`, the status is still
    `invalid`.
- Migration, exactly the spec §5.5 table:
  - **`_bare_follow_up`.** It applies `mask_dates` to its NFC-normalized text **before** the
    existing `fold_text` call. After the existing `_PERIODS` substitution, it applies
    `semantic.mask_annual`.
    - The masked span is a single space, so the registry spans computed afterwards still index the
      folded string.
  - **`context_overrides_question`.** The branch `elif facts[key]` becomes
    `elif facts[key] or (key == "period" and states_period)`.
  - `context_ref_unused`, `context_value_not_in_history`, `ambiguous_context`,
    `unverified_metric_inheritance`, `unsupported_context`, `context_ref_out_of_window`,
    `unresolved_follow_up`, `stated_before` and coverage are not edited. They see the new labels
    automatically, through `_facts` and `_values`.

- [ ] **Step 1: Write the failing tests.**
  - Shared fixtures, in `tests/test_query_period_context.py`:
    - The helper is `full_plan(question, subqueries, operation="lookup")`. It builds a complete
      `QueryPlan` dict: every field set, a realistic `question` and `search_query` per subquery,
      `relationships=[]` and `document_types=[]`.
    - It uses the `sq()` field names from `tests/test_query_validation.py`, and `QATurn(question,
      answer)` for history.
    - The metric in every fixture is "doanh thu thuần" (`net_revenue`).
    - Each test asserts the exact status and the exact set of codes:
      `self.assertEqual((r.status, {i.code for i in r.issues}), (status, codes))`.
  - `P1`–`P11`, one test each, named `test_p1_half_year_dropped_needs_clarification` and so on,
    with the spec T2 table rows verbatim:
    - P1 → `("needs_clarification", {"unresolved_period_context"})`;
    - P2 → `("valid", set())`, and also `default_layer().period_support("nửa đầu năm", "HPG", 2023)
      == "unsupported"`;
    - P3 → `("invalid", {"missing_period"})`;
    - P4 → `("valid", set())`, plus `period_support == "unsupported"`;
    - P5 → `("valid", set())`;
    - P6 → `("invalid", {"context_overrides_question"})`;
    - P7 → `("needs_clarification", {"ambiguous_context"})`, plus exactly one issue, whose message
      contains `period`;
    - P8 → `("invalid", {"context_ref_unused"})`;
    - P9 → `("needs_clarification", {"unresolved_period_context"})`;
    - P10 → `("valid", set())`;
    - P11 → `("valid", set())`.
  - Plan-level regression fixtures for review finding 2. They are not spec rows; the spec's
    preservation rule implies them. They use the same complete-plan helper and the same
    exact-set assertion:
    - `test_p12_annual_phrase_without_period_ref`.
      - History: turn 0 "Doanh thu thuần của VNM quý 2 năm 2023 là bao nhiêu?".
      - Current question: "Còn HPG năm 2023 thì sao?".
      - Plan: HPG, year 2023, `metric="net_revenue"`, `period="năm 2023"`,
        `context_refs={"metric": 0}`.
      - Expected: `("needs_clarification", {"unresolved_period_context"})`. Today this is `valid`
        (reproduced).
    - `test_p13_annual_phrase_with_period_ref`.
      - Same history; the current question is "Còn HPG thì sao?".
      - Plan: `period="năm 2023"`, `context_refs={"metric": 0, "year": 0, "period": 0}`.
      - Expected: `("needs_clarification", {"unresolved_period_context"})`. Today this is `valid`
        (reproduced).
    - `test_p14_annual_phrase_after_unreferenced_period_turn_is_valid`.
      - The P10 history: turn 0 has quý 2; turn 1 is "Doanh thu thuần của HPG năm 2023?".
      - Current question: "Còn FPT thì sao?".
      - Plan: `period="năm 2023"`, `context_refs={"metric": 1, "year": 1, "period": 1}`.
      - Expected: `("valid", set())`. The referenced turn 1 has no period fact, and the unreferenced
        turn 0 requires nothing.
      - The period reference is needed. Without it, "năm 2023" is not in the current question, and
        today's `invented_period` would fire.
  - `R2CaseTests`. Use `subTest` over the referenced-turn period variants: "quý 2/2023", "6 tháng
    đầu năm 2023", "lũy kế 2023", "nửa đầu năm 2023", "nửa cuối năm 2023" and "ngày 30/06/2023".
    Turn 0 is "Doanh thu thuần của VNM {variant}?". The cases are spec T2 R2 1–12:
    - 1 → valid. The agent-side refusal is covered in Task 11.
    - 2 → `unresolved_period_context`.
    - 3, the period changed to "quý 3" → `context_value_not_in_history`.
    - 4, "Còn quý 3 thì sao?" with the old period inherited → `context_overrides_question`; with
      `period="quý 3"` → valid.
    - 5, "Còn cả năm 2023 thì sao?" with `period=None` → valid; with the period inherited →
      `context_overrides_question`.
    - 6, "Còn năm 2023 thì sao?" with `period=None` → `unresolved_period_context`.
    - 7, turn 0 "Doanh thu thuần của VNM quý 1 và quý 2 năm 2023?" with one quarter kept →
      `unresolved_period_context`.
    - 8, a subquery referencing turn 0 (quý 2) and turn 1 (quý 3) and inheriting neither →
      `unresolved_period_context`.
    - 9, a follow-up with no `context_refs` → `unresolved_period_context`.
    - 10 is P10.
    - 11 is P11.
    - 12, the referenced turn "Doanh thu thuần của VNM cả năm 2022?" with `period=None` → valid.

    Assert that the code is in the set, and that the status matches, for each case.
  - `test_half_year_labels`. `validator._labels(fold_text(p), validator._PERIODS)` gives `{"h1"}`
    for "nửa đầu năm" and "nửa năm đầu", and `{"h2"}` for "nửa cuối năm" and "nửa năm cuối". "Nửa
    năm sau" gives `set()`.
  - `test_states_period_masks_half_year`. `_states_period("Còn nửa cuối năm 2023 thì sao?", …)`
    is true only through the `h2` fact. `semantic.states_annual(_mask_periods(…))` is false.
  - `test_dates_are_masked_before_folding`. `_mask_periods("Còn ngày 30/09/2017 thì sao?")` contains
    neither `30` nor `2017`.
  - In `tests/test_query_validation.py`, the `F10DateTests`:
    - "Tổng tài sản của HSG tại ngày 30/09/2017 là bao nhiêu?" with `period=None` → `invalid`, and
      `missing_period` is in the codes;
    - with `period="năm 2017"` → `missing_period` is in the codes;
    - with `period="30/09/2017"` and a `search_query` without the date → `valid`;
    - a plan date absent from the question → `invented_period`;
    - an inherited date period that differs from the history turn → `context_value_not_in_history`;
    - the date in `search_query` but not in `period` → `search_text_conflict`;
    - each notation `/`, `-`, `.` and `ngày D tháng M năm YYYY` gives `missing_period` when
      dropped.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_query_period_context tests.test_query_validation -v`
  - Expected:
    - P1 gives `valid` today;
    - P5 gives `needs_clarification {unverified_metric_inheritance}`;
    - the date tests give `valid`;
    - the half-year label tests give `set()`.
- [ ] **Step 3: Implement** as specified in Interfaces.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_query_period_context tests.test_query_validation tests.test_multi_query tests.test_query_paraphrasing -v`
  - Expected: all OK. If a P fixture's exact set differs, stop and report the actual set. Do not
    adjust the fixture: these sets are the approved contract.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(validator): date and half-year facts, follow-up period preservation (F10, R2, R3)`

**Completion:** P1–P11, R2 cases 1–12, F10 and the R3 half-year tests pass. No existing context
check is removed.

---

## Task 10: `map_metrics` with terminal statuses; no proposals (§5.5 mapping, F8, F11)

**Objective:** Plan ids are tree ids. `inapplicable` is terminal. Only `unrecognized` reaches the
LLM. Runtime proposals are gone.

**Files:**
- Modify: `src/agent/metrics.py`:
  - delete `CATALOG_TO_TREE`, the `validate_proposal` import, `MetricChoice.proposal` and the
    proposal sentences in `_prompt`;
  - `MetricMapping.how` becomes `Literal["catalog", "alias", "llm", "inapplicable", "unmapped"]`;
  - `map_metrics` changes signature.
- Modify: `src/agent/agent.py`, only these three parts:
  - the `ReasoningAgent.__init__` keyword `semantic`;
  - `self._semantic`;
  - the `map_metrics` call at line 107.
- Test: `tests/test_agent_metrics.py`:
  - the `CATALOG_TO_TREE` loop at line 31 becomes a `resolve_id` check over the six former catalog
    targets;
  - the call sites are migrated;
  - the proposal tests are deleted, because F8 removes the feature.
- Test: `tests/test_agent_agent.py`, I4 only, at line 67: `"how": "alias"` becomes `"catalog"`.
- Not edited:
  - `src/agent/present.py`, which emits `how` verbatim (`present.py:71`);
  - `tests/test_agent_present.py`;
  - `tests/test_calculation_metric_data.py`. Its `METRIC_CATALOG` assertion (line 85) still holds
    while the catalog exists, so it moves to Task 12.

**Interfaces:**
- Consumes: `SemanticLayer.resolve_id`, `resolve_metric`, `tree` and `templates`.
- Produces: `map_metrics(plan: QueryPlan, semantic: SemanticLayer, llm) ->
  tuple[tuple[MetricMapping, ...], MetricTree]`. That is today's return shape; it returns
  `semantic.tree`, unchanged. The order of steps per subquery:

  ```
  template = _template_for(semantic.templates, sq.ticker)      # existing helper, existing order
  if sq.metric:  m = semantic.resolve_id(sq.metric, template)
      matched -> how="catalog"; inapplicable -> how="inapplicable" (terminal, metric_text NOT tried)
      unrecognized -> fall through to metric_text
  if not decided and sq.metric_text: m = semantic.resolve_metric(sq.metric_text, template)
      matched -> how="alias"; inapplicable -> how="inapplicable"
  remaining (unrecognized) -> existing LLM choice among nodes applying to template -> "llm" | "unmapped"
  ```

  `inapplicable` mappings have `node_id=None`.

- [ ] **Step 1: Write the failing tests** in `tests/test_agent_metrics.py`. A stub LLM
  `FailLlm.__call__` raises `AssertionError("LLM must not be called")`:
  - `test_plan_id_maps_by_catalog`. `metric="net_revenue"` for VJC gives `how="catalog",
    node_id="net_revenue"`.
  - `test_metric_text_maps_by_alias`. `metric=None, metric_text="doanh thu"` for VJC gives
    `how="alias"`, `net_revenue`.
  - `test_f11_bank_inventory_is_inapplicable`. `metric_text="hàng tồn kho"` for ACB gives
    `how="inapplicable"`, `node_id=None`, with `FailLlm`.
  - `test_f11_bank_parent_share_is_inapplicable`. `metric_text="lợi nhuận sau thuế thuộc cổ đông
    công ty mẹ"` for ACB gives `inapplicable`, with `FailLlm`.
  - `test_f11_inapplicable_id_not_rescued_by_text`. `metric="inventories"` and
    `metric_text="lợi nhuận sau thuế"` for ACB give `inapplicable`, with `FailLlm`.
  - `test_unrecognized_reaches_llm`. `metric_text="chỉ tiêu lạ"` makes a stub LLM return a
    `MetricChoices` with an applicable node, giving `how="llm"`. A stub choice outside the list
    gives `unmapped`.
  - `test_f8_no_proposal_and_tree_unchanged`. `"proposal" not in typing.get_args(MetricMapping.__annotations__["how"])`
    holds, or check through `MetricMapping.__dataclass_fields__`. `MetricChoice` has no `proposal`
    field. The returned tree `is semantic.tree`.
  - Migrate the existing tests' `map_metrics(plan, tree, TEMPLATES, llm)` calls to
    `map_metrics(plan, layer, llm)`, where `layer = SemanticLayer.load(templates=TEMPLATES)`.
    Delete the proposal tests and list them in the commit message.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_agent_metrics -v`
  - Expected: a `TypeError` from the signature, and the inapplicable cases call the LLM.
- [ ] **Step 3: Implement.**
  - Add `ReasoningAgent.__init__(paraphraser, tree, templates, extractor_factory, llm,
    config=AgentConfig(), *, semantic=None)`:
    - `semantic` given → `tree is semantic.tree` and `templates is semantic.templates`, else
      `ValueError`;
    - `None` → `SemanticLayer.load(templates=templates)`. The `tree` argument must then be the
      default-YAML tree, which is what every current caller passes (`tests/agent_fixtures`,
      `factory.py`).
  - Store it as `self._semantic`.
  - Update the single caller `agent.py:107` to `map_metrics(plan, self._semantic, self._llm)`.
  - Period refusals and the factory change in Task 11.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_agent_metrics tests.test_agent_present tests.test_calculation_metric_data tests.test_agent_agent tests.test_agent_experiment tests.test_agent_solver tests.test_agent_factory -v`
  - Expected: all OK.
  - The only changed expectation outside `test_agent_metrics` is I4. The answer, refusal, event
    and LLM-call-count assertions of the agent and experiment suites are unchanged.
  - This holds because, since Task 8, their N fixtures carry tree ids, which now map by id
    without an LLM call, as the alias path did before.
- [ ] **Step 5: Commit, once authorized.** The message names I4 and the deleted proposal tests.
  Message: `feat(agent): metric mapping with terminal inapplicable, no runtime proposals (F8,
  F11)`

**Completion:** F8 and F11 (mapping) pass. `CATALOG_TO_TREE` is gone. `proposals.py` is untouched,
and unused at runtime.

---

## Task 11: Agent and factory share one layer; `period_support` replaces `_annual` (§5.5 agent/factory, F6, fairness)

**Objective:**
- The agent refuses through `period_support`.
- The refusal detail distinguishes `inapplicable`.
- `build_agent` loads or accepts one layer and gives the same instance to every consumer, for both
  systems.

**Files:**
- Modify: `src/agent/agent.py`. `ReasoningAgent` already takes `semantic` (Task 10). The changes:
  - `_missing_fields(sq, semantic)`;
  - delete `_annual`, `_ANNUAL_WORDS`, `_TWELVE_MONTHS` and `_END_OF_YEAR`;
  - the refusal detail for `inapplicable`.
- Modify: `src/agent/factory.py`. `build_agent(config, *, llm, db, bm25_dir, chroma_dir,
  retriever_wrapper=None, semantic=None)`.
- Test: `tests/test_agent_agent.py`, `tests/test_agent_factory.py`

**Interfaces:**
- Consumes: `SemanticLayer.period_support`, `scope_terms` and `load`; `map_metrics(plan, semantic,
  llm)` from Task 10.
- Produces:
  - `build_agent(..., semantic=None)`:
    - `semantic = semantic or SemanticLayer.load()`;
    - `QueryParaphraser(..., semantic=semantic)`;
    - `ReasoningAgent(..., tree=semantic.tree, templates=semantic.templates, semantic=semantic)`.
  - `build_agent` raises `ValueError` if `config.default_scope not in semantic.scope_terms()`.
  - `_missing_fields` refusal lines:
    - `unsupported` → today's text, `f"{sq.id}: kỳ {sq.period} không được hỗ trợ (chỉ có số liệu
      năm)"`;
    - `unverified` → `f"{sq.id}: kỳ {sq.period}: ngày kết thúc năm tài chính chưa được xác minh"`.
  - `metric_unmapped` detail for an `inapplicable` mapping: `f"{sq.id}: {text} — chỉ tiêu không
    áp dụng cho mẫu báo cáo {template}"`. Other unmapped entries keep today's line.

- [ ] **Step 1: Write the failing tests.**
  - In `tests/test_agent_agent.py`:
    - Replace `test_annual_periods_supported`, which tested `_annual`, with
      `test_period_refusals_follow_period_support`. Over the same phrase lists, a plan with that
      period is refused `plan_invalid` exactly when the phrase is in the false list.
    - `test_verified_fiscal_year_end_date_is_answered_path`. Use a layer with FYE `{"HSG": {2017:
      (9, 30)}}` (temp `semantic_dir`) and a plan period "30/09/2017" for HSG 2017. The agent
      passes `_plan`, with no `plan_invalid`.
    - `test_unverified_date_refused_with_message`. The same, for VNM 2017, gives `plan_invalid`,
      and the text contains `ngày kết thúc năm tài chính chưa được xác minh`.
    - `test_inherited_quarter_refused_not_annual` (R2 case 1, agent side). A valid plan whose
      subquery period is "quý 2" gives `plan_invalid` with the unsupported text. It is never
      `answered`.
    - `test_inapplicable_refusal_names_template` (F11). A bank plan with `metric_text="hàng tồn
      kho"` gives the reason `metric_unmapped`, a detail containing `bank`, and no LLM call for
      mapping.
  - In `tests/test_agent_factory.py`:
    - `test_build_agent_shares_one_layer` (fairness). Call `build_agent` for
      `experiment_config("advanced_rag")` and for `experiment_config("agentic_rag")` with the same
      `semantic=layer`. Stub the stores and retrievers the way the existing factory tests do. Each
      agent's paraphraser `_semantic is layer`, and the agent's `_semantic is layer`.
    - `test_build_agent_rejects_unknown_default_scope`. `dataclasses.replace(config,
      default_scope="quarterly")` raises `ValueError`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_agent_agent tests.test_agent_factory -v`
  - Expected: `TypeError` on `semantic=`, `_annual` still in use, and the unverified date is
    refused with the unsupported text.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_agent_agent tests.test_agent_factory tests.test_agent_metrics tests.test_agent_experiment -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(agent): period support from the semantic layer, one layer per build_agent`

**Completion:**
- F6 holds on the agent side.
- `_annual` is gone.
- Both systems share the layer instance.
- `AgentConfig` is unchanged.

---

## Task 12: Remove `metric_catalog.py` and add the guards (Goal 2, T5)

**Objective:** The second vocabulary no longer exists.

**Files:**
- Delete: `src/query_paraphrase/metric_catalog.py`
- Modify: `tests/test_query_contracts.py`. `MetricCatalogTests` become `SemanticFindMetricsTests`
  on `default_layer().find_metrics`, with ids migrated.
  - `normalize_metric` has no consumer outside this test, so its cases become `find_metrics`
    cardinality assertions.
  - `find_metrics("doanh thu thuần và doanh thu") == {"net_revenue"}`. This is I6: both terms
    now map to one id, an F1 consequence.
  - The other `find_metrics` cases are R renames. For example `consolidated_profit_after_tax`
    becomes `profit_after_tax`, and its scope is now asserted through `metric_mentions(…)[i].implied_scope ==
    "consolidated"`.
- Modify: `tests/test_calculation_metric_data.py`.
  - Remove the `METRIC_CATALOG` import (line 7) and the `assertIn(node_id, METRIC_CATALOG)` line
    (line 85), because the module no longer exists.
  - The leaf-kind and `applies` assertions on `CATALOG_STATEMENT_IDS` stay.
  - Add `self.assertIn(node_id, default_layer().metric_ids())`, so the test still pins that those
    ids are vocabulary ids.
- Test: `tests/test_semantic_guards.py`

- [ ] **Step 1: Write the failing tests** in `tests/test_semantic_guards.py`:
  - `test_no_module_imports_metric_catalog`. Grep `src/`, `scripts/`, `app/` and `tests/` for
    `metric_catalog`. The only allowed hit is this test file.
  - `test_catalog_to_tree_is_gone`. `hasattr(src.agent.metrics, "CATALOG_TO_TREE")` is false.
  - `test_metric_catalog_module_absent`. `importlib.util.find_spec("src.query_paraphrase.metric_catalog") is None`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_guards -v`
  - Expected: the module still exists.
- [ ] **Step 3: Implement.** `git rm src/query_paraphrase/metric_catalog.py` and migrate
  `tests/test_query_contracts.py`.
- [ ] **Step 4: Run the whole suite.**
  - Run: `python -X utf8 -m unittest discover -s tests`
  - Expected: `OK`. Report the test count.
- [ ] **Step 5: Commit, once authorized.** Message:
  `refactor(query): remove METRIC_CATALOG; the semantic layer is the only vocabulary`

**Completion:** T5 passes in full, and T6 is complete across all six files.

---

## Task 13: Runner: fingerprint, per-stage tokens and `--official` (§5.8 manifest/records, §5.9, T8/T9 runner part)

**Objective:**
- Manifests and records carry the semantic identity.
- Official runs require a clean tree.
- Tokens are attributed per reply schema, as per-record sums.

**Files:**
- Modify: `src/agent/experiment.py`:
  - `MANIFEST_VERSION = 2`;
  - `_git_state(repo_root) -> {commit, dirty, untracked}`. `untracked` is
    `bool(git("ls-files", "--others", "--exclude-standard"))`. All three values are `None` when
    git is unavailable;
  - `run_manifest(..., semantic, official: bool = False)` adds `"semantic": {"fingerprint",
    "version", "vocabulary_chars"}` and `"code": {..., "official": official}`;
  - `StageCounter(inner, usage: TokenUsage | None = None)`;
  - `ExperimentRunner`;
  - `open_runner(..., semantic=None)`.
- Modify: `scripts/run_experiment.py`:
  - `--official`;
  - the clean-tree gate, at start and on resume;
  - it loads the layer once and passes it to both `run_manifest` and `open_runner`.
- Test: `tests/test_agent_experiment.py`

**Interfaces:**
- Consumes: `SemanticLayer.load` and `fingerprint`; `SEMANTIC_FINGERPRINT_VERSION`;
  `prompts.vocabulary_block`.
- Produces:
  - `clean_tree_problems(repo_root: Path) -> list[str]`. It returns `[]` when git works, `HEAD`
    resolves and `git status --porcelain --untracked-files=all` is empty. Otherwise each problem
    is one line: `"git unavailable"`, `"tracked changes"` or `"untracked files"`.
  - `StageCounter.tokens: dict[str, list[int]]`, mapping schema to `[calls, in, out, reported,
    unreported, errors]`. It is filled from `usage.snapshot()` deltas taken around each `inner`
    call, including calls that raise.
  - The record's `telemetry.tokens_by_stage`: `{schema: {"calls", "input_tokens",
    "output_tokens", "complete"}}`, the per-record delta. `complete` is false when `unreported` or
    `errors` > 0. It is `None` when `usage` is `None`.
  - `record["semantic_fingerprint"] = layer.fingerprint` on every record, error records included.
  - `open_runner` calls `build(config, …, semantic=semantic)`. The fake `build` callables in
    `tests/test_agent_experiment.py`, for example in `RunExperimentScriptTest`, gain a `semantic=None`
    keyword. That is a signature migration only, and their assertions are unchanged.
  - `ExperimentRunner.__init__` gains `semantic_fingerprint: str | None`.
  - `_git_state` keeps the keys `commit` and `dirty`, so the existing
    `test_git_state_is_none_outside_a_repository` is updated to expect `{"commit": None, "dirty":
    None, "untracked": None}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_agent_experiment.py`:
  - `test_manifest_has_semantic_identity`. `run_manifest(..., semantic=layer)["semantic"] ==
    {"fingerprint": layer.fingerprint, "version": 1, "vocabulary_chars":
    len(vocabulary_block(layer))}`. `manifest_version == 2`.
  - `test_changed_fingerprint_changes_manifest_id`. Two layers from temp copies with one alias
    changed give different `manifest_id`s. `_manifest_differences` names `"semantic"`.
  - `test_every_record_carries_fingerprint`. Use a `FakeRunner` agent run and an agent that raises
    (error record). Both records have `semantic_fingerprint == layer.fingerprint`.
  - `test_tokens_by_stage_sums_to_total` (T9). A stub LLM drives a fake `TokenUsage`: each call of
    schema `QueryPlan` adds (100, 10), and `MetricChoices` adds (50, 5). Over one record, the
    per-schema sums equal `telemetry.tokens.input` and `output`, and every `complete` is true.
  - `test_tokens_without_usage_are_incomplete` (T9). A usage-less stub gives `complete: false`, and
    `input_tokens` equals only the reported part. Nothing is estimated.
  - `test_record_has_no_per_call_list` (R3). Each `tokens_by_stage` value has exactly the keys
    `{"calls", "input_tokens", "output_tokens", "complete"}`.
  - `OfficialRunTest`. Use a temporary git repo created with `git init`, one committed file and a
    `.gitignore` with `outputs/`. Skip if `git` is missing.
    - `clean_tree_problems` gives `["tracked changes"]` after editing the committed file;
    - it gives `["untracked files"]` after adding a new file;
    - it gives `[]` with only `outputs/x.jsonl` (ignored);
    - it gives `["git unavailable"]` for a non-repository temp dir.
  - In `RunExperimentScriptTest`, which mocks `_git_state`, `open_runner` and the new
    `clean_tree_problems`:
    - `test_official_refuses_dirty_tree`. `main([... "--official"])` exits with
      `parser.error`-style code 2, and the message names the problem.
    - `test_non_official_dirty_tree_runs`. The manifest has `code.official is False`, and records
      are written.
    - `test_official_resume_refuses_once_dirty`. The first official run is clean; on resume the
      mock returns `["tracked changes"]`, and the resume is refused.
    - `test_resume_refuses_when_official_flag_changes` (Review Focus 5). An exploratory run
      resumed with `--official` on a clean tree is refused, and the differences include `"code"`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_agent_experiment -v`
  - Expected: a `KeyError` on `semantic`, `run_manifest` rejecting the unknown keyword, and no
    `--official` argument.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_agent_experiment tests.test_agent_factory -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(experiment): semantic fingerprint, per-stage tokens and official clean-tree runs`

**Completion:** T8 (manifest, resume, records) and T9 (runner, tokens, `vocabulary_chars`) pass.

---

## Task 14: Scorer: fingerprint enforcement, official label and planner tokens (§5.8 scorer, §5.9 scorer, T8/T9 scorer part)

**Objective:**
- The scorer never mixes fingerprints.
- It labels results official or exploratory.
- It reports planner tokens per question and per-stage aggregates.

**Files:**
- Modify: `scripts/score_experiment.py`:
  - `load_run` also returns the run's fingerprint and its manifest `code` entry;
  - add `check_fingerprints(runs) -> str | None`;
  - add `run_label(runs) -> Literal["official", "exploratory"]`;
  - `summarize` gains planner and stage token fields;
  - the markdown header changes;
  - `main` calls the new checks.
- Test: `tests/test_score_experiment.py`

**Interfaces:**
- Produces:
  - `load_run(path, gold) -> tuple[str, dict[str, dict], RunIdentity]`, with `@dataclass(frozen=True)
    class RunIdentity: path: Path; fingerprint: str | None; official: bool; commit: str | None`.
    - `fingerprint` is the single `semantic_fingerprint` of the records. Mixed values within a file
      raise `SystemExit` with a message naming the file.
    - `official` and `commit` come from the sidecar `path.with_name(path.name + ".manifest.json")`.
      A missing sidecar gives `official=False, commit=None`.
  - `check_fingerprints(identities: list[RunIdentity]) -> str | None`:
    - it raises `SystemExit` naming both fingerprints and files when two non-None values differ, or
      when some are None and some are not;
    - it returns the note `"semantic identity not recorded"` when all are None;
    - otherwise it returns None.
  - `run_label(identities)` is `"official"` iff every identity is `official`, all `commit`s are
    equal and not None, and all fingerprints are equal and not None.
  - `summarize(rows)` gains these keys:
    - `planner_input_tokens_mean`, `planner_input_tokens_p50` and `planner_input_tokens_p95`, over
      rows whose `tokens_by_stage["QueryPlan"]["complete"]`;
    - `stages: {schema: {"calls", "input_tokens", "output_tokens", "input_tokens_per_question"}}`.

    There is no per-call percentile key. A row without `tokens_by_stage`, a legacy record,
    contributes nothing to these keys.
  - The report header lists `official`, commit and fingerprint (the first 12 characters) per run.
    The consistency section and the paired section each print `(official)` or `(exploratory)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_score_experiment.py`. Use temp JSONL files
  and sidecars, and the existing gold fixture helpers:
  - `test_refuses_mismatched_fingerprints_across_systems`. Two systems with fingerprints `"a…"` and
    `"b…"` give `SystemExit`, and the message contains both values and both file names.
  - `test_refuses_mismatched_fingerprints_across_repeats`. The same holds for repeated runs of one
    system (the consistency path).
  - `test_refuses_mixed_legacy_and_fingerprinted`.
  - `test_accepts_two_legacy_runs_with_note`. The report contains `semantic identity not
    recorded`.
  - `test_single_file_scores_alone`. One file with any fingerprint scores.
  - `test_mixed_fingerprint_within_file_refused`.
  - `test_official_label`. Both official, one commit and one fingerprint give `official`. One
    exploratory gives `exploratory`. Two official runs at different commits give `exploratory`,
    and are still scored.
  - `test_planner_tokens_and_stage_aggregates`. Three records whose `QueryPlan` input tokens are 10,
    20 and 30 give `planner_input_tokens_mean == 20`, with `p50` and `p95` computed by the
    existing `percentile`. `stages["QueryPlan"]["calls"]` is the sum of calls, and
    `input_tokens_per_question == 20`.
  - `test_no_per_call_percentile_keys`. No key of `summarize(...)` or of `stages[*]` contains
    `per_call`.
  - `test_legacy_rows_have_no_stage_tokens`. Rows without `tokens_by_stage` give
    `planner_input_tokens_mean is None` and `stages == {}`.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_score_experiment -v`
- [ ] **Step 3: Implement.** The scorer stays stdlib-only. It must not import the semantic layer.
- [ ] **Step 4: Run.**
  - Run: `python -X utf8 -m unittest tests.test_score_experiment tests.test_agent_experiment -v`
  - Expected: all OK.
- [ ] **Step 5: Commit, once authorized.** Message:
  `feat(scorer): enforce semantic fingerprints, official label, planner tokens`

**Completion:** the T8 and T9 scorer cases pass. Existing pilot outputs, which have no fingerprint,
still score with the note.

---

## Task 15: `scripts/extract_fiscal_year_ends.py` (§5.3; human checkpoint)

**Objective:** A read-only script proposes verified fiscal year-ends from the corpus. It writes
only unanimous entries, and reports everything else.

**Files:**
- Create: `scripts/extract_fiscal_year_ends.py`, in the style of `scripts/verify_metric_codes.py`
  (argparse, stdlib + yaml).
- Test: `tests/test_extract_fiscal_year_ends.py`

**Interfaces:**
- Produces:
  - `END_DATE_RE` matches "kết thúc ngày D tháng M năm Y" on folded text:
    `ket thuc ngay (\d{1,2}) thang (\d{1,2}) nam (\d{4})`.
  - `extract(db: Path) -> tuple[dict[str, dict[int, str]], list[str]]` returns the entries and the
    report lines. It reads `SELECT ticker, report_year, source_text FROM documents` through
    `sqlite3` opened read-only (`file:…?mode=ro`, `uri=True`).
    - It keys by (ticker, the fiscal year Y of the matched date). The fiscal year is the date's
      year, not `report_year`. A mismatch with `report_year` goes to the report.
    - It writes an entry only when every document of that ticker and year that states an end date
      agrees on `MM-DD`.
    - Conflicts, and documents with no parseable date, go to the report.
  - `main(argv) -> int` has the options `--db` (required), `--out` (default: stdout) and
    `--report` (a path). It never writes `config/semantic/fiscal_year_ends.yaml` unless `--out`
    names it explicitly.

- [ ] **Step 1: Write the failing tests.** Use a temp SQLite file with a `documents` table holding
  the columns used, and four documents. Every dated fixture states the **full marker** "kết thúc
  ngày D tháng M năm Y", which is the approved extraction contract (§5.3); the parser is not
  widened (review R4, finding 7):
  - two HSG 2017 documents with "Báo cáo tài chính cho năm tài chính kết thúc ngày 30 tháng 9 năm
    2017";
  - one FIT 2015 document with "cho năm tài chính kết thúc ngày 31 tháng 12 năm 2015";
  - one AAA 2016 document with no date.

  Tests:
  - `test_unanimous_entries`. `extract(db)[0] == {"FIT": {2015: "12-31"}, "HSG": {2017:
    "09-30"}}`.
  - `test_conflict_goes_to_report`. A third HSG 2017 document with "kết thúc ngày 31 tháng 12 năm
    2017" removes HSG 2017 from the entries, and a report line names HSG 2017 and both dates.
  - `test_date_without_marker_is_not_a_fiscal_end`. A BBB 2015 document that contains only "ngày 31
    tháng 12 năm 2015", with no "kết thúc", gives no BBB entry. BBB appears in the report as having
    no parseable end date. This pins the marker restriction.
  - `test_unparseable_goes_to_report`. AAA appears in the report, not in the entries.
  - `test_output_loads_with_layer_loader`. YAML written with `--out tmp.yaml` loads with
    `dimensions.load_fiscal_year_ends`.
  - `test_database_opened_read_only`. After `extract`, the file's mtime is unchanged.
- [ ] **Step 2: Run and see them fail.**
  - Run: `python -X utf8 -m unittest tests.test_extract_fiscal_year_ends -v`
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Run the same command; expected: all OK.
- [ ] **Step 5: Commit the script and its tests only, once authorized.** Message:
  `feat(scripts): read-only extraction of verified fiscal year-ends`
- [ ] **Step 6: Human checkpoint (not automatic).**
  - With the user's go-ahead, run it against `D:/finance_project/data/databases/corpus.sqlite3`,
    with `--out` set to a scratchpad file and with `--report`.
  - Show the user the counts: entries, conflicts and unparseable documents. The spec expects 21
    documents ending on 30/09, 1 on 30/06, 1 on 31/10, and 261 with no parseable date.
  - Copy the file to `config/semantic/fiscal_year_ends.yaml` only after the user or Data team
    approves it, then run `python -X utf8 -m src.semantic.check`.
  - This changes the fingerprint, by design.

**Completion:** the script is tested on synthetic data. The real YAML stays `{}` until it is
approved.

---

## Task 16: T1 end-to-end acceptance, docs and final verification

**Objective:** Prove the main acceptance criterion: a metric added through YAML only reaches the
planner, the validator, the mapping and the calculation. Document the Data-team workflow, and run
every check.

**Files:**
- Create: `tests/test_semantic_acceptance.py`
- Create: `docs/semantic-layer.md`, the Data-team guide. It covers:
  - how to add a metric (fields, `description`, `scope_aliases`);
  - the recognition contract;
  - running `python -m src.semantic.check`;
  - how fiscal year-ends are produced and reviewed;
  - the fact that a definition change changes the fingerprint.
- Modify: `docs/advanced-rag.md`. A short section covers:
  - the fingerprint in manifests and records;
  - `--official`;
  - the per-stage tokens;
  - the fact that pre-change pilot results are not comparable (spec §9).

**Interfaces:**
- Consumes everything above. It uses **no new Python helper**, and edits no Python file or
  prompt template in the test body.

- [ ] **Step 1: Write the T1 test** (`class AddMetricThroughYamlTest`). In `setUp`,
  `shutil.copytree` `config/metrics` and `config/semantic` to a temp dir. Append to `derived.yaml`:

  ```yaml
  - id: equity_to_assets
    label_vi: Hệ số vốn chủ sở hữu trên tổng tài sản
    aliases: [tỷ lệ vốn chủ sở hữu trên tổng tài sản]
    templates: [corporate]
    dimension: ratio
    formulas:
      - owners_equity / total_assets
  ```

  Then `layer = SemanticLayer.load(metrics_dir=tmp/"metrics", semantic_dir=tmp/"semantic",
  templates=TickerTemplates({"VJC": "corporate", "ACB": "bank"}))`. The cases:
  1. `test_prompt_lists_new_metric`. `build_paraphrase_prompt("q", [], settings=SETTINGS,
     semantic=layer)` contains `"- equity_to_assets [corporate]:"`, the label and the alias as
     written, lowercased.
  2. `test_validator_accepts_alias_and_label_rejects_neither`. These questions are asked of VJC for
     2023:
     - the alias question, "Tỷ lệ vốn chủ sở hữu trên tổng tài sản của VJC năm 2023 là bao
       nhiêu?". The alias contains the existing `_OPERATIONS` cue "tỷ lệ", so the plan uses
       `operation="calculate"`; changing cues is a non-goal. → `valid`.
     - the label question, "Hệ số vốn chủ sở hữu trên tổng tài sản của VJC năm 2023?", with
       `operation="lookup"` → `valid`.
     - "Doanh thu thuần của VJC năm 2023?" with `metric="equity_to_assets"` → not `valid`, giving
       `missing_metric` or `metric_mismatch`. The test asserts `status != "valid"` and that a
       metric issue code is present.
  3. `test_map_metrics_by_id_alias_label_without_llm`. With `FailLlm`, `map_metrics` maps
     `metric="equity_to_assets"` as `catalog`, `metric_text=<alias>` as `alias` and
     `metric_text=<label>` as `alias`.
  4. `test_calculation_from_synthetic_facts`.
     - `layer.tree.required_leaves("equity_to_assets", "corporate", 2023)` names `owners_equity`
       and `total_assets`.
     - The program respects the existing sandbox return contract. `solution()` must return an
       `Answer`, otherwise `_execute` gives `InvalidReturn` (`sandbox.py:392`, reproduced in
       review R4):

       ```python
       CODE = "def solution():\n    return answer(metric('equity_to_assets', 'VJC', 2023), 'times')"
       ```

     - Run `sandbox.run(CODE, layer.tree, FactSet([fact("owners_equity", 40, period="closing"),
       fact("total_assets", 100, period="closing")]), context())`.
       - `fact`, `context` and `FactSet` are those used by `tests/test_calculation_helpers.py` and
         `tests/test_calculation_sandbox.py`.
       - Both leaves have `period_kind` `closing` (verified on 2026-11-27).
     - Assert:
       - the result is an `ExecutionResult`;
       - `result.answer.kind == "quantity"` and `result.answer.unit == "times"`;
       - `result.answer.value.value == Decimal("0.4")`;
       - `result.answer.value.dimension == Dimension.RATIO`.
     - The sandbox and helpers are not modified.
  5. `test_shown_terms_equal_recognized_terms`. Task 7's full-vocabulary check, run on `layer`.
  6. `test_fingerprint_differs_from_unmodified_copy`.
  - **Second case.** Also give the new metric `scope_aliases: {consolidated: [tỷ lệ vốn chủ sở
    hữu trên tổng tài sản hợp nhất]}`:
    - the prompt shows `(scope: consolidated)`;
    - the validator gives `missing_scope` for `scope=None` and `valid` for
      `scope="consolidated"`.
  - `test_no_python_or_prompt_file_changed`. `git status --porcelain -- src config/metrics
    config/semantic` is empty while the test runs. The edits live only in the temp dir. Skip when
    git is unavailable.
- [ ] **Step 2: Run it.**
  - Run: `python -X utf8 -m unittest tests.test_semantic_acceptance -v`
  - Expected: PASS, because Tasks 1–12 built everything it needs. If a case fails, that is a defect
    in the task that owns the failing piece. Fix it there; do not fix it in this test.
- [ ] **Step 3: Write the two docs.**
- [ ] **Step 4: Final verification.** Run each command, read its output and report it verbatim:
  - `python -X utf8 -m unittest discover -s tests`. Expected: `OK`, with a count above 829 and the
    same 3 skips unless a new skip is explained.
  - `python -X utf8 -m compileall -q src config scripts app`. Expected: no output, exit 0.
  - `python -X utf8 -m src.semantic.check`. Expected: a summary, exit 0.
  - `git diff --stat <feat/advanced-rag HEAD>..HEAD -- src/retrieval src/indexing src/extraction/extractor.py src/calculation/sandbox.py src/calculation/gates.py`.
    Expected: empty. Retrieval, extraction, the sandbox and the gates are untouched; only
    `TickerTemplates.items()` changes under `src/extraction/`.
  - `git diff <base>..HEAD -- config/metrics/derived.yaml`. Expected: comment lines only.
- [ ] **Step 5: Commit, once authorized.** Message:
  `test(semantic): YAML-only metric acceptance; Data-team guide`
- [ ] **Step 6: Report** in the CLAUDE.md completion format:
  - the files changed;
  - the checks actually run, with their output;
  - skipped checks;
  - the remaining risks from spec §9;
  - the live-LLM benchmark, which is **not** run. It needs the user's go-ahead, and it is reported
    separately.

**Completion:** T1 passes. The full suite, compileall and the check pass, and all three were
executed. The docs are written.

---

## Spec coverage map

| Spec item | Task |
|---|---|
| T1 (1–6, scoped case) | 16; shape in 7 and 8 |
| T2 F1, F2 | 6, 8 |
| T2 F3 | 4, 10 |
| T2 F4 | 8 |
| T2 F6 | 3, 11 |
| T2 F7 | 4, 8 |
| T2 F8 | 10 |
| T2 F9 | 4, 8 |
| T2 F10 | 3, 9 |
| T2 F11 | 10, 11 |
| T2 scope conflicts | 8 |
| T2 R2 cases 1–12 | 9, 11 (case 1, agent side) |
| T2 R2-13 | 4 |
| T2 R3 half-year | 3, 9 |
| P1–P11 | 9 |
| T3 | 2, 3, 4 |
| T4 | 3 (annual), 4 (scopes) |
| T5 | 6 (formulas), 7 (prompt), 12 (imports) |
| T6 | 7, 8, 10, 12 |
| T7 1–5 | 1 |
| T7 6 | 4 |
| T8 | 5 (layer), 13 (manifest, records), 14 (scorer) |
| T9 | 13, 14 |
| §5.3 extraction script | 15 |
| Docs (§7) | 16 |
| Review R4 #1: dates recognized and masked on raw text, `fold_text` unchanged | 3, 9 |
| Review R4 #2: an annual phrase does not exempt preservation (P12–P14) | 9 |
| Review R4 #3: scope binding without id-only fallback | 8 |
| Review R4 #4: fixture migration R/N/I, closed allowlists, I1–I6 | 8, 10, 12 |
| Review R4 #5: optional-key defaults on isolated fixtures | 2 |
| Review R4 #6: T1 program returns an `Answer` | 16 |
| Review R4 #7: full-marker extraction fixtures | 15 |
| Review R4 #8: environment E | 0, Global Constraints |

**Dependency order (rechecked after R4).**

| Task | Needs | Why |
|---|---|---|
| 4 | 1, 2, 3 | The layer composes the entities, the tree keys and the dimensions. |
| 5 | 4 | — |
| 6 | 2, 4 | The scoped-alias parsing, and the resolver for the F1/F2 tests. |
| 7 | 4, 6 | The scoped-alias display needs F2. |
| 8 | 4, 6, 7 | Its paraphraser test uses `vocabulary_block`; its N fixtures need the F1 alias. |
| 9 | 3, 8 | — |
| 10 | 4, 8 | The N fixtures carry tree ids before the mapper drops `CATALOG_TO_TREE`. |
| 11 | 10 | — |
| 12 | 7, 8, 10 | No importer of the catalog remains. |
| 13 | 5, 7, 11 | `build_agent(semantic=)`. |
| 14 | 13 | — |
| 15 | 3 | — |
| 16 | all | — |

No task depends on a later one.
