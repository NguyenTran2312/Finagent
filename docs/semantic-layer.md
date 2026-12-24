# Semantic layer: Data-team guide

The semantic layer holds the business vocabulary of the QA system: metrics, scopes, annual-period
wording, fiscal year-ends and company entities. The planner prompt, the plan validator, the metric
mapping and the calculation all read it. A metric added in YAML reaches all four without a Python
or prompt change (acceptance test `tests/test_semantic_acceptance.py`).

## Where things live

| What | File |
|---|---|
| Metric leaves (statement line items) | `config/metrics/corporate_leaves.yaml`, `config/metrics/bank_leaves.yaml` |
| Derived metrics (formulas over other metrics) | `config/metrics/derived.yaml` |
| Scopes, annual-period wording | `config/semantic/dimensions.yaml` |
| Verified fiscal year-ends | `config/semantic/fiscal_year_ends.yaml` |
| Companies | `data/code_stock.csv`; template per ticker: `config/ticker_templates.yaml` |

## Add a metric

Append a node to `config/metrics/derived.yaml` (or a leaf to a leaves file). Example:

```yaml
- id: equity_to_assets
  label_vi: Hệ số vốn chủ sở hữu trên tổng tài sản
  description: Vốn chủ sở hữu chia cho tổng tài sản cuối kỳ.   # optional
  aliases: [tỷ lệ vốn chủ sở hữu trên tổng tài sản]
  templates: [corporate]
  dimension: ratio
  formulas:
    - owners_equity / total_assets
```

Fields:

- `id`: the canonical id. It is a plan value, not question text.
- `label_vi`: the Vietnamese name.
- `aliases`: other ways to write the metric in a question.
- `templates`: `corporate`, `bank` or both.
- `dimension`, `formulas`: as for the existing derived metrics. Formulas use existing leaves and
  helpers only. Do not change an existing formula as part of adding a metric.
- `description` (optional): a non-empty string with the business meaning. The Data team owns it.
- `scope_aliases` (optional): aliases that also state a report scope, for example

  ```yaml
  scope_aliases:
    consolidated: [lnst hợp nhất, lợi nhuận sau thuế hợp nhất]
  ```

  The scope id must exist in `config/semantic/dimensions.yaml`. When a question uses such an alias,
  the plan must set that scope; otherwise the validator answers `missing_scope`.

## Recognition contract

A node's recognition terms are its `label_vi`, its `aliases` and its `scope_aliases`, compared after
`fold_text` (case, diacritics and spacing folded).

- A question names a metric only through a recognition term, matched longest first over whole words.
- A canonical id is recognized in a question only if it is also listed as an alias (as `roe` and `cfo`
  are).
- The planner vocabulary shows exactly the recognition terms. A term is shown and recognized, or
  neither.
- A folded term maps to one id per template, and to the same id across templates. A clash, an
  unknown scope, or a term that is a company ticker makes the load fail with a message naming the
  file and the node.
- A scoped alias is shown as `alias (scope: consolidated)`.

Keep an alias specific. A short alias such as `doanh thu` also matches inside longer phrases when no
longer alias exists, so review such aliases.

## Check before committing

```powershell
python -X utf8 -m src.semantic.check
```

It loads the layer and prints the node counts per template, the number of recognition terms, the
scopes and the number of fiscal year-end entries (exit 0), or prints the load error (exit 1). Then run
the test suite.

## Fiscal year-ends

`config/semantic/fiscal_year_ends.yaml` maps ticker, then fiscal year, to `"MM-DD"`. A date in a
question equal to the verified year-end counts as the annual closing. A missing entry means "not
verified": date questions for that ticker stay refused. Nothing is inferred from other years or
companies.

The entries are proposed by a manual, read-only script:

```powershell
python -I -X utf8 scripts/extract_fiscal_year_ends.py --db <corpus.sqlite3> --out <proposal.yaml> --report <report.txt>
```

It reads "kết thúc ngày D tháng M năm Y" from the documents and writes an entry only when every
document of that ticker and year that states an end date agrees. Conflicts and documents with no
parseable end date go to the report. The script never writes the config file unless `--out` names it.
The Data team reviews the proposal and the report, then copies the verified entries into the config
file by hand.

## A definition change changes the fingerprint

`SemanticLayer.fingerprint` is a SHA-256 of the effective definitions the layer holds: every leaf and
derived node (including `description` and `scope_aliases`), scopes and annual wording, fiscal
year-ends, companies, entity mention keys and template assignments. Comments, indentation and line
endings do not change it. Any change to a label, alias, formula, description, scope term, fiscal
year-end, company or template assignment does.

The fingerprint is recorded in every experiment manifest and record, and the scorer refuses to
compare runs with different fingerprints. So a definition change starts a new comparable series:
re-run the baseline for both systems before comparing. See `docs/advanced-rag.md`.
