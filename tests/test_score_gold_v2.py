"""Scoring semantics 2 for gold schema v2 (spec §10.5 R8-A2, plan Task 17). Synthetic gold only.

Semantics 1 (every gold file without the v2 tag) is checked against the scorer at a18294b: the same
inputs must give the same raw ``summary.json``, ``scores.jsonl`` and Markdown bytes, and the same
refusals."""

import ast
import dataclasses
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal as D
from pathlib import Path

from src.agent.experiment import experiment_config, manifest_id
from tests.golden_harness import SCORER_RUNS, _scorer_corpus, _scorer_gold, _scorer_records, _scorer_run
from tests.test_score_experiment import ISCLOSE, PLANNER, money, ratio, record, score
from tests.test_score_experiment import gold as v1_gold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "a18294b14a95e9bdec8920451fc395bf0ef37897"
V2 = "vifinqa_gold_evidence_v2"
FP = "f" * 64
EXACT = {"mode": "exact_decimal", "rounding": "none"}
ISCLOSE2 = {**ISCLOSE, "rounding": "none"}


# --- gold rows (v2) ---------------------------------------------------------------------------
def q(gid, value="208253.201298", unit="million VND", comparison=EXACT, answer_type="quantity", **extra):
    row = v1_gold(gid, value=value, unit=unit, comparison=dict(comparison))
    row.update(schema_version=V2, answerable=True, evaluation="scored", answer_type=answer_type, **extra)
    return row


def c(gid, value="4"):
    return q(gid, value=value, unit="count", answer_type="count")


def y(gid, value=2021, **extra):
    row = v1_gold(gid)
    for name in ("gold_answer_numeric", "answer_unit", "comparison"):
        row.pop(name)
    row.update(schema_version=V2, answerable=True, evaluation="scored", answer_type="year",
               gold_answer={"kind": "year", "value": value}, **extra)
    return row


def n(gid, reason="ticker"):
    row = v1_gold(gid)
    for name in ("gold_answer_numeric", "answer_unit", "comparison"):
        row.pop(name)
    row.update(schema_version=V2, answerable=True, evaluation="unsupported", unsupported_reason=reason,
               answer_text="VJC")
    return row


def u(gid):
    return {"id": gid, "question": f"Câu {gid}?", "schema_version": V2, "answerable": False, "evaluation": "scored"}


# --- record answers ---------------------------------------------------------------------------
def year_answer(value):
    return {"kind": "year", "value": value, "unit": "year"}


def count_answer(value):
    return {"kind": "count", "value": value, "unit": "count"}


def quantity(value, dimension, unit):
    return {"kind": "quantity", "value": {"value": str(value), "dimension": dimension}, "unit": unit}


TICKER = {"kind": "ticker", "value": "VJC", "unit": "ticker"}
BOOLEAN = {"kind": "boolean", "value": True, "unit": "boolean"}


def rec(gid, answer=None, status="answered"):
    return record(gid, answer=answer, status=status, reason=None if status == "answered" else "facts_missing",
                  sources=[])


def mixed_gold():
    """2 quantity, 1 count, 2 year, 1 unsupported, 2 unanswerable (plan Task 17 Step 1)."""
    return [q(1), q(2, value="21.34", unit="%", comparison=ISCLOSE2), c(3), y(4, 2021), y(5, 2020), n(6), u(7), u(8)]


def mixed_records(second_correct=False):
    return [rec(1, money(208253201298)), rec(2, ratio("0.2134" if second_correct else "0.3")),
            rec(3, count_answer(4)), rec(4, year_answer(2021)), rec(5, money(1)), rec(6, TICKER),
            rec(7, status="refused"), rec(8, money(1))]


# --- files ------------------------------------------------------------------------------------
def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
                    newline="\n")
    return path


def write_run(path, records, *, system="advanced_rag", version=4, official=True):
    """A run of ``system``; ``version`` None writes no manifest sidecar."""
    config = dataclasses.asdict(experiment_config(system))
    rows = [dict(r, system=system, config=config, semantic_fingerprint=FP) for r in records]
    if version is None:
        return write_jsonl(path, [dict(r, manifest_id="m1") for r in rows])
    manifest = {"manifest_version": version, "system": system, "config": config,
                "llm": {"provider": "openai", "model": "test-model"},
                "code": {"commit": "c" * 40, "dirty": False, "untracked": False, "official": official},
                "semantic": {"fingerprint": FP, "version": 1, "vocabulary_chars": 1}}
    if version >= 3:
        manifest["paraphrase"] = PLANNER
    if version >= 4:
        manifest["orchestrator"] = None
    path.with_name(path.name + ".manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    return write_jsonl(path, [dict(r, manifest_id=manifest_id(manifest)) for r in rows])


def run_main(module, argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = module.main([str(a) for a in argv])
        except SystemExit as exit_:
            code = exit_.code
    return code, out.getvalue(), err.getvalue()


def population_sha(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def score_v2(self, gold_rows, *runs, extra=(), out="out"):
        """``runs``: (name, records, system[, kwargs]) tuples. Returns (code, stdout, stderr, summary or None)."""
        gold_path = write_jsonl(self.tmp / "gold.jsonl", gold_rows)
        argv = ["--gold", gold_path]
        for spec in runs:
            name, records, system, *kwargs = spec
            argv += ["--run", write_run(self.tmp / name, records, system=system, **(kwargs[0] if kwargs else {}))]
        out_dir = self.tmp / out
        out_dir.mkdir(exist_ok=True)
        code, stdout, stderr = run_main(score, [*argv, "--out-dir", out_dir, *extra])
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8")) if code == 0 else None
        return code, stdout, stderr, summary

    def assert_gold_refused(self, rows, *texts):
        path = write_jsonl(self.tmp / "refused.jsonl", rows)
        with self.assertRaises(ValueError) as caught:
            score.load_gold(path)
        for text in texts:
            self.assertIn(text, str(caught.exception))
        return str(caught.exception)


# --- compatibility (semantics 1) ---------------------------------------------------------------
class SemanticsOneCompatibilityTest(_Tmp):
    @classmethod
    def setUpClass(cls):
        source = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:scripts/score_experiment.py"], cwd=PROJECT_ROOT,
                                capture_output=True, check=True).stdout  # no git or commit: the tests fail
        cls._baseline_dir = Path(tempfile.mkdtemp()).resolve()
        path = cls._baseline_dir / "scripts" / "score_experiment.py"
        path.parent.mkdir()
        path.write_bytes(source)
        saved = list(sys.path)
        try:
            spec = importlib.util.spec_from_file_location("score_experiment_a18294b", path)
            cls.baseline = importlib.util.module_from_spec(spec)
            sys.modules["score_experiment_a18294b"] = cls.baseline  # @dataclass resolves its module by name
            spec.loader.exec_module(cls.baseline)
        finally:
            sys.path[:] = saved

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("score_experiment_a18294b", None)
        shutil.rmtree(cls._baseline_dir, ignore_errors=True)

    def both(self, root, argv):
        """Run the baseline and the current scorer on the same inputs; separate output directories."""
        results = []
        for name, module in (("baseline", self.baseline), ("current", score)):
            out_dir = root / f"out_{name}"
            out_dir.mkdir()
            code, stdout, stderr = run_main(module, [*argv, "--out-dir", out_dir])
            files = {f: (out_dir / f).read_bytes() for f in ("summary.json", "scores.jsonl") if (out_dir / f).exists()}
            results.append((code, stdout, stderr, files))
        return results

    def assert_identical(self, root, argv, code=0):
        (b_code, b_out, b_err, b_files), (c_code, c_out, c_err, c_files) = self.both(root, argv)
        self.assertEqual(b_code, code, b_err)
        self.assertEqual((c_code, c_out, c_err), (b_code, b_out, b_err))
        self.assertEqual(c_files, b_files)
        if code == 0:
            self.assertEqual(set(c_files), {"summary.json", "scores.jsonl"})
            self.assertNotIn(b"scoring_semantics", c_files["summary.json"])
        return c_out, c_err

    def case_dir(self, name):
        root = self.tmp / name
        root.mkdir()
        return root

    def test_semantics_1_raw_outputs_equal_the_a18294b_scorer(self):
        for run in SCORER_RUNS:  # the golden-harness inputs: unmanifested, version 2, version 3
            for db in (True, False):
                with self.subTest(run=run, db=db):
                    root = self.case_dir(f"{run}_{db}")
                    argv = ["--gold", write_jsonl(root / "gold.jsonl", _scorer_gold()), "--run", _scorer_run(root, run)]
                    if db:
                        argv += ["--db", _scorer_corpus(root / "corpus.sqlite3")]
                    self.assert_identical(root, argv)
        records = _scorer_records(FP)
        with self.subTest(case="version-4 single run"):
            root = self.case_dir("v4_single")
            self.assert_identical(root, ["--gold", write_jsonl(root / "gold.jsonl", _scorer_gold()),
                                         "--run", write_run(root / "adv.jsonl", records),
                                         "--db", _scorer_corpus(root / "corpus.sqlite3")])
        with self.subTest(case="version-4 paired with bootstrap and consistency"):
            root = self.case_dir("v4_paired")
            other = [dict(r, answer=ratio("0.3")) if r["id"] == 2 else r for r in records]
            self.assert_identical(root, ["--gold", write_jsonl(root / "gold.jsonl", _scorer_gold()),
                                         "--run", write_run(root / "adv.jsonl", records),
                                         "--run", write_run(root / "adv2.jsonl", other),
                                         "--run", write_run(root / "leg.jsonl", other, system="agentic_rag"),
                                         "--db", _scorer_corpus(root / "corpus.sqlite3"),
                                         "--bootstrap-seed", 7, "--bootstrap-resamples", 50])
        with self.subTest(case="v1-tagged gold"):
            root = self.case_dir("v1_tag")
            rows = [dict(r, schema_version="vifinqa_gold_evidence_v1") for r in _scorer_gold()]
            self.assert_identical(root, ["--gold", write_jsonl(root / "gold.jsonl", rows),
                                         "--run", write_run(root / "adv.jsonl", records)])

    def test_semantics_1_legacy_acceptance_and_refusal_are_unchanged(self):
        records = _scorer_records(FP)
        base = _scorer_gold()
        accepted = {
            "extra gold_answer ignored": [dict(base[0], gold_answer={"kind": "year", "value": 2021}), *base[1:]],
            "unanswerable row with days": [*base[:4], dict(base[4], answer_unit="days")],
            "unknown schema_version tag": [dict(r, schema_version="vifinqa_gold_evidence_v3") for r in base],
        }
        for name, rows in accepted.items():
            with self.subTest(name):
                root = self.case_dir(name.replace(" ", "_"))
                self.assert_identical(root, ["--gold", write_jsonl(root / "gold.jsonl", rows),
                                             "--run", write_run(root / "adv.jsonl", records)])
        refused = {
            "VND per share": ([dict(base[0], answer_unit="VND per share"), *base[1:]], "unknown gold answer_unit"),
            "days": ([dict(base[0], answer_unit="days"), *base[1:]], "unknown gold answer_unit"),
            "year": ([dict(base[0], answer_unit="year"), *base[1:]], "unknown gold answer_unit"),
            "missing number": ([{k: v for k, v in base[0].items() if k != "gold_answer_numeric"}, *base[1:]],
                               "has no 'gold_answer_numeric'"),
        }
        for name, (rows, text) in refused.items():
            with self.subTest(name):
                root = self.case_dir(name.replace(" ", "_"))
                _, err = self.assert_identical(root, ["--gold", write_jsonl(root / "gold.jsonl", rows),
                                                      "--run", write_run(root / "adv.jsonl", records)], code=2)
                self.assertIn(text, err)

    def test_semantics_1_paired_and_bootstrap_unchanged_without_population(self):
        gold_rows = {str(r["id"]): r for r in _scorer_gold()}
        records = _scorer_records(FP)
        other = [dict(r, answer=ratio("0.3")) if r["id"] == 2 else r for r in records]
        rows_a = [score.score_record(gold_rows[str(r["id"])], r, version=4) for r in records]
        rows_b = [score.score_record(gold_rows[str(r["id"])], r, version=4) for r in other]
        base_a = [self.baseline.score_record(gold_rows[str(r["id"])], r, version=4) for r in records]
        base_b = [self.baseline.score_record(gold_rows[str(r["id"])], r, version=4) for r in other]
        self.assertEqual((rows_a, rows_b), (base_a, base_b))
        self.assertEqual(score.paired(rows_a, rows_b), self.baseline.paired(base_a, base_b))
        self.assertEqual(score.paired_by_type(rows_a, rows_b), self.baseline.paired_by_type(base_a, base_b))
        self.assertEqual(score.paired_bootstrap(rows_a, rows_b, seed=3, resamples=40),
                         self.baseline.paired_bootstrap(base_a, base_b, seed=3, resamples=40))
        self.assertEqual(score.consistency([rows_a, rows_b]), self.baseline.consistency([base_a, base_b]))
        self.assertEqual(score.summarize(rows_a, version=4), self.baseline.summarize(base_a, version=4))

    def test_v2_numeric_only_file_matches_v1_metrics(self):
        v1_rows = [v1_gold(1), v1_gold(2, value="21.34", unit="%", comparison=ISCLOSE2),
                   v1_gold(3, value="4", unit="count")]
        v2_rows = [dict(r, schema_version=V2, answerable=True, evaluation="scored",
                        answer_type="count" if r["answer_unit"] == "count" else "quantity") for r in v1_rows]
        records = [rec(1, money(208253201298)), rec(2, ratio("0.3")), rec(3, status="refused")]
        summaries = []
        for name, rows in (("v1", v1_rows), ("v2", v2_rows)):
            root = self.case_dir(name)
            out_dir = root / "out"
            out_dir.mkdir()
            code, _, err = run_main(score, ["--gold", write_jsonl(root / "gold.jsonl", rows),
                                            "--run", write_run(root / "adv.jsonl", records), "--out-dir", out_dir])
            self.assertEqual(code, 0, err)
            summaries.append(json.loads((out_dir / "summary.json").read_text(encoding="utf-8")))
        v1_system, v2_system = (s["systems"]["advanced_rag"] for s in summaries)
        for section in ("quality", "engineering"):
            for key, value in v1_system[section].items():
                self.assertEqual(v2_system[section][key], value, key)
        for verdict, count in v1_system["verdicts"].items():
            self.assertEqual(v2_system["verdicts"][verdict], count, verdict)
        self.assertEqual(v2_system["verdicts"]["not_evaluable"], 0)


# --- selection and v2 validation ------------------------------------------------------------------
class GoldValidationTest(_Tmp):
    def test_partly_tagged_file_is_refused_as_mixed(self):
        untagged = v1_gold(2)
        self.assert_gold_refused([q(1), untagged], "2", "mixed")
        self.assert_gold_refused([q(1), dict(q(2), schema_version="vifinqa_gold_evidence_v1")], "mixed")

    def test_v2_answerable_must_be_strict_bool(self):
        missing = q(1)
        missing.pop("answerable")
        for row in (missing, dict(q(1), answerable=1), dict(q(1), answerable="true"), dict(q(1), answerable=None)):
            with self.subTest(row.get("answerable", "missing")):
                self.assert_gold_refused([row], "answerable")

    def test_v2_evaluation_required_and_closed(self):
        missing = q(1)
        missing.pop("evaluation")
        for row in (missing, dict(q(1), evaluation="skipped"), dict(q(1), evaluation=None)):
            with self.subTest(row.get("evaluation", "missing")):
                self.assert_gold_refused([row], "evaluation")

    def test_unsupported_requires_known_reason_answer_text_and_answerable(self):
        score.load_gold(write_jsonl(self.tmp / "ok.jsonl", [n(1, r) for r in ("ticker",)] + [n(2, "boolean"),
                                                                                           n(3, "compound")]))
        no_reason = n(1)
        no_reason.pop("unsupported_reason")
        no_text = n(1)
        no_text.pop("answer_text")
        cases = {"no reason": (no_reason, "unsupported_reason"),
                 "unknown reason": (n(1, "entity"), "unsupported_reason"),
                 "no answer_text": (no_text, "answer_text"),
                 "blank answer_text": (dict(n(1), answer_text="  "), "answer_text"),
                 "unanswerable": (dict(n(1), answerable=False), "answerable")}
        for name, (row, text) in cases.items():
            with self.subTest(name):
                self.assert_gold_refused([row], text)

    def test_unsupported_and_unanswerable_rows_carry_no_answer_fields(self):
        fields = {"answer_type": "quantity", "gold_answer_numeric": "1", "answer_unit": "million VND",
                  "comparison": EXACT, "gold_answer": {"kind": "year", "value": 2021}}
        for field, value in fields.items():
            for name, row in (("unsupported", n(1)), ("unanswerable", u(1))):
                with self.subTest(field=field, row=name):
                    self.assert_gold_refused([dict(row, **{field: value})], field)
        for field in fields:  # present but null is still present
            with self.subTest(field=field, value=None):
                self.assert_gold_refused([dict(u(1), **{field: None})], field)

    def test_scored_row_answer_type_must_match_its_fields(self):
        no_type = q(1)
        no_type.pop("answer_type")
        cases = {"missing": (no_type, "answer_type"),
                 "unknown": (dict(q(1), answer_type="ticker"), "answer_type"),
                 "count with a money unit": (dict(q(1), answer_type="count"), "count"),
                 "quantity with count": (q(1, value="4", unit="count"), "quantity"),
                 "year with a number": (dict(y(1), gold_answer_numeric="2021"), "gold_answer_numeric"),
                 "quantity without unit": ({k: v for k, v in q(1).items() if k != "answer_unit"}, "answer_unit"),
                 "quantity without comparison": ({k: v for k, v in q(1).items() if k != "comparison"}, "comparison")}
        for name, (row, text) in cases.items():
            with self.subTest(name):
                self.assert_gold_refused([row], text)

    def test_v2_gold_number_must_be_finite_decimal(self):
        for value in ("NaN", "Infinity", "", "1,5", True, None, [1], "abc"):
            with self.subTest(value=value):
                self.assert_gold_refused([q(1, value=value)], "gold_answer_numeric")
        score.load_gold(write_jsonl(self.tmp / "ok.jsonl", [q(1, value=12.5), q(2, value="-3.25")]))

    def test_v2_count_gold_must_be_non_negative_integer(self):
        for value in ("2.5", "-1", -1):
            with self.subTest(value=value):
                self.assert_gold_refused([c(1, value=value)], "count")
        score.load_gold(write_jsonl(self.tmp / "ok.jsonl", [c(1, value="0"), c(2, value=7), c(3, value="4.0")]))

    def test_v2_comparison_mode_keys_tolerances_and_rounding(self):
        good = [q(1, comparison=EXACT), q(2, comparison={"mode": "absolute_tolerance", "tolerance": "0.5",
                                                          "rounding": "none"}), q(3, comparison=ISCLOSE2)]
        score.load_gold(write_jsonl(self.tmp / "ok.jsonl", good))
        bad = {"unknown mode": {"mode": "relative", "rounding": "none"},
               "not an object": "exact_decimal",
               "missing rounding": {"mode": "exact_decimal"},
               "rounding half_up": {"mode": "exact_decimal", "rounding": "half_up"},
               "extra key": {"mode": "exact_decimal", "rounding": "none", "tolerance": "1"},
               "missing tolerance": {"mode": "absolute_tolerance", "rounding": "none"},
               "negative tolerance": {"mode": "absolute_tolerance", "tolerance": "-0.1", "rounding": "none"},
               "non-finite tolerance": {"mode": "absolute_tolerance", "tolerance": "NaN", "rounding": "none"},
               "bool tolerance": {"mode": "absolute_tolerance", "tolerance": True, "rounding": "none"},
               "missing absolute": {"mode": "math_isclose", "relative_tolerance": "1e-9", "rounding": "none"}}
        for name, rule in bad.items():
            with self.subTest(name):
                row = q(1)
                row["comparison"] = rule
                self.assert_gold_refused([row], "comparison", "1")

    def test_v2_invalid_gold_fails_before_any_run_is_read(self):
        row = q(1)
        row["comparison"] = {"mode": "relative", "rounding": "none"}
        gold_path = write_jsonl(self.tmp / "gold.jsonl", [row])
        broken_run = self.tmp / "run.jsonl"
        broken_run.write_text("not json\n", encoding="utf-8")
        code, _, err = run_main(score, ["--gold", gold_path, "--run", broken_run])
        self.assertEqual(code, 2)
        self.assertIn("comparison", err)
        self.assertNotIn("not JSON", err)
        # a refused record never reaches ``matches``: semantics 1 would not notice the bad mode
        code, _, err = run_main(score, ["--gold", gold_path, "--run", write_run(self.tmp / "ok.jsonl",
                                                                                [rec(1, status="refused")])])
        self.assertEqual(code, 2)
        self.assertIn("comparison", err)

    def test_year_gold_must_be_json_integer_in_range_without_comparison(self):
        score.load_gold(write_jsonl(self.tmp / "ok.jsonl", [y(1, 1900), y(2, 2100)]))
        for value in (2023.0, "2023", True, 1899, 2101, None):
            with self.subTest(value=value):
                self.assert_gold_refused([y(1, value)], "gold_answer")
        cases = {"extra key": dict(y(1), gold_answer={"kind": "year", "value": 2021, "label": "FY2021"}),
                 "other kind": dict(y(1), gold_answer={"kind": "ticker", "value": 2021}),
                 "not an object": dict(y(1), gold_answer=2021),
                 "with comparison": dict(y(1), comparison=EXACT),
                 "with unit": dict(y(1), answer_unit="year")}
        for name, row in cases.items():
            with self.subTest(name):
                self.assert_gold_refused([row], "1")

    def test_unit_aliases_are_refused(self):
        score.load_gold(write_jsonl(self.tmp / "ok.jsonl", [q(1, value="1500", unit="VND per share"),
                                                            q(2, value="45", unit="days")]))
        for unit in ("VND/share", "đồng/cổ phiếu", "VND_per_share", "day", " days", "year"):
            with self.subTest(unit=unit):
                self.assert_gold_refused([q(1, value="1", unit=unit)], "answer_unit")

    def test_v2_gold_refuses_non_v4_and_unmanifested_runs(self):
        for name, version in (("v3", 3), ("unmanifested", None), ("v2", 2)):
            with self.subTest(name):
                code, _, err, _ = self.score_v2([q(1)], (f"{name}.jsonl", [rec(1, money(1))], "advanced_rag",
                                                         {"version": version}))
                self.assertEqual(code, 2)
                self.assertIn("manifest version 4", err)

    def test_v2_gold_refuses_allow_partial_and_missing_records(self):
        code, _, err, _ = self.score_v2([q(1), q(2)], ("a.jsonl", [rec(1, money(1)), rec(2, money(1))], "advanced_rag"),
                                        extra=["--allow-partial"])
        self.assertEqual(code, 2)
        self.assertIn("--allow-partial", err)
        code, _, err, _ = self.score_v2([q(1), q(2)], ("b.jsonl", [rec(1, money(1))], "advanced_rag"))
        self.assertEqual(code, 2)
        self.assertIn("misses 1 of 2 gold ids", err)


# --- scope ------------------------------------------------------------------------------------
class ScopeTest(_Tmp):
    def test_full_scope_requires_equal_id_sets(self):
        code, stdout, err, summary = self.score_v2(mixed_gold(), ("a.jsonl", mixed_records(), "advanced_rag"),
                                                   ("b.jsonl", mixed_records(True), "agentic_rag"))
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["scoring_scope"], "full")
        self.assertEqual(summary["paired_label"], "official")
        self.assertEqual(summary["extra_record_ids"], {"advanced_rag": 0, "agentic_rag": 0})
        code, _, err, summary = self.score_v2(mixed_gold()[:3], ("a.jsonl", mixed_records(), "advanced_rag"))
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["scoring_scope"], "subset")

    def test_official_runs_against_subset_gold_are_labelled_exploratory(self):
        code, stdout, err, summary = self.score_v2(
            mixed_gold()[:5], ("a.jsonl", mixed_records(), "advanced_rag"), ("a2.jsonl", mixed_records(), "advanced_rag"),
            ("b.jsonl", mixed_records(True), "agentic_rag"))
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["scoring_scope"], "subset")
        self.assertEqual(summary["paired_label"], "exploratory")
        self.assertEqual(summary["consistency_label"], {"advanced_rag": "exploratory", "agentic_rag": "exploratory"})
        self.assertTrue(all(i["official"] for i in summary["identity"].values()))  # run identities unchanged
        first = stdout.splitlines()[0]
        self.assertIn("subset", first)
        self.assertIn("exploratory", first)

    def test_extra_record_ids_are_counted_not_scored(self):
        code, _, err, summary = self.score_v2(mixed_gold()[:4], ("a.jsonl", mixed_records(), "advanced_rag"))
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["extra_record_ids"], {"advanced_rag": 4})
        scored = [json.loads(line)["id"] for line in (self.tmp / "out" / "scores.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual(scored, [1, 2, 3, 4])


# --- verdicts ---------------------------------------------------------------------------------
class VerdictTest(_Tmp):
    def score(self, gold_row, answer=None, status="answered"):
        return score.score_record(gold_row, rec(gold_row["id"], answer, status), version=4, semantics=2)

    def test_status_by_gold_category_matrix(self):
        answers = {"AE": money(208253201298), "U": money(1), "N": TICKER}
        rows = {"AE": q(1), "U": u(1), "N": n(1)}
        expected = {("AE", "answered"): ("correct", True), ("U", "answered"): ("answered_unanswerable", False),
                    ("N", "answered"): ("not_evaluable", None)}
        for status in ("error", "refused", "clarify"):
            expected |= {("AE", status): ("not_answered", False), ("U", status): ("abstained", True),
                         ("N", status): ("not_evaluable", None)}
        for (category, status), (verdict, correct) in expected.items():
            with self.subTest(category=category, status=status):
                row = self.score(rows[category], answers[category] if status == "answered" else None, status)
                self.assertEqual((row["verdict"], row["correct"]), (verdict, correct))
                self.assertEqual(row["status"], status)
                self.assertEqual(row["evaluation"], "unsupported" if category == "N" else "scored")

    def test_year_exact_match_is_correct(self):
        row = self.score(y(1, 2021), year_answer(2021))
        self.assertEqual((row["verdict"], row["correct"], row["answer_in_gold_unit"], row["gold_answer"]),
                         ("correct", True, "2021", "2021"))
        self.assertEqual(row["answer_type"], "year")

    def test_year_off_by_one_is_wrong_value(self):
        self.assertEqual(self.score(y(1, 2021), year_answer(2020))["verdict"], "wrong_value")

    def test_year_answered_as_quantity_is_unit_mismatch(self):
        for answer in (money(2021), count_answer(2021), quantity(2021, "days", "days")):
            with self.subTest(answer=answer["kind"]):
                row = self.score(y(1, 2021), answer)
                self.assertEqual((row["verdict"], row["answer_in_gold_unit"]), ("unit_mismatch", None))

    def test_year_bool_value_is_unit_mismatch(self):
        for value in (True, "2021", 2021.0):
            with self.subTest(value=value):
                self.assertEqual(self.score(y(1, 2021), year_answer(value))["verdict"], "unit_mismatch")

    def test_year_has_no_relative_error_and_leaves_numerical_accuracy(self):
        rows = [self.score(y(1, 2021), year_answer(2020)), self.score(y(2, 2021), year_answer(2021)),
                self.score(q(3), money(208253201298))]
        self.assertIsNone(rows[0]["relative_error"])
        self.assertIsNone(rows[1]["relative_error"])
        quality = score.summarize(rows, version=4, semantics=2)["quality"]
        self.assertEqual(quality["numerical_accuracy_1pct"], 1.0)  # 1 of 1 numeric row, years left out
        self.assertEqual(quality["median_relative_error"], 0.0)
        self.assertAlmostEqual(quality["answer_accuracy"], 2 / 3)

    def test_vnd_per_share_scored_in_money_per_share_at_scale_one(self):
        gold_row = q(1, value="1500", unit="VND per share", comparison=ISCLOSE2)
        row = self.score(gold_row, quantity(1500, "money_per_share", "money_per_share"))
        self.assertEqual((row["verdict"], row["answer_in_gold_unit"]), ("correct", "1500"))
        self.assertEqual(self.score(gold_row, quantity(1500000, "money_per_share", "nghin"))["verdict"], "wrong_value")

    def test_vnd_per_share_answered_as_money_is_unit_mismatch(self):
        gold_row = q(1, value="1500", unit="VND per share")
        self.assertEqual(self.score(gold_row, quantity(1500, "money", "dong"))["verdict"], "unit_mismatch")

    def test_days_scored_with_the_gold_comparison_rule(self):
        gold_row = q(1, value="45.5", unit="days",
                     comparison={"mode": "absolute_tolerance", "tolerance": "0.05", "rounding": "none"})
        self.assertEqual(self.score(gold_row, quantity("45.52", "days", "days"))["verdict"], "correct")
        self.assertEqual(self.score(gold_row, quantity("45.6", "days", "days"))["verdict"], "wrong_value")
        self.assertEqual(D(self.score(gold_row, quantity("45.52", "days", "days"))["answer_in_gold_unit"]), D("45.52"))

    def test_days_answered_as_ratio_is_unit_mismatch(self):
        gold_row = q(1, value="45.5", unit="days")
        self.assertEqual(self.score(gold_row, quantity("45.5", "ratio", "times"))["verdict"], "unit_mismatch")

    def test_scored_row_answered_with_ticker_or_boolean_is_unit_mismatch(self):
        for gold_row in (q(1), c(1), y(1), q(1, value="1500", unit="VND per share")):
            for answer in (TICKER, BOOLEAN):
                with self.subTest(gold=gold_row["answer_type"], answer=answer["kind"]):
                    row = self.score(gold_row, answer)
                    self.assertEqual((row["verdict"], row["evaluation"]), ("unit_mismatch", "scored"))

    def test_system_answers_never_change_populations(self):
        variants = [mixed_records(), mixed_records(True),
                    [rec(r["id"], TICKER) for r in mixed_records()],
                    [rec(r["id"], status="error") for r in mixed_records()]]
        gold_rows = {str(r["id"]): r for r in mixed_gold()}
        populations = []
        for records in variants:
            rows = [score.score_record(gold_rows[str(r["id"])], r, version=4, semantics=2) for r in records]
            summary = score.summarize(rows, version=4, semantics=2)
            populations.append((summary["population"], [r["evaluation"] for r in rows]))
        self.assertTrue(all(p == populations[0] for p in populations))


# --- populations and denominators ---------------------------------------------------------------
class PopulationTest(_Tmp):
    def rows(self, records=None):
        gold_rows = {str(r["id"]): r for r in mixed_gold()}
        return [score.score_record(gold_rows[str(r["id"])], r, version=4, semantics=2)
                for r in (records or mixed_records())]

    def test_every_quality_metric_uses_its_r8a2_population(self):
        summary = score.summarize(self.rows(), version=4, semantics=2)
        quality = summary["quality"]
        self.assertEqual(summary["verdicts"], {"correct": 3, "wrong_value": 1, "unit_mismatch": 1, "not_answered": 0,
                                               "abstained": 1, "answered_unanswerable": 1, "not_evaluable": 1})
        self.assertAlmostEqual(quality["answer_accuracy"], 3 / 5)
        self.assertAlmostEqual(quality["wrong_answer_rate"], 2 / 5)
        self.assertEqual(quality["false_abstention_rate"], 0.0)
        self.assertAlmostEqual(quality["selective_accuracy"], 3 / 5)
        self.assertAlmostEqual(quality["answer_relevance"], 4 / 5)
        self.assertAlmostEqual(quality["numerical_accuracy_1pct"], 2 / 3)
        self.assertAlmostEqual(quality["numerical_accuracy_0.1pct"], 2 / 3)
        self.assertEqual(quality["median_relative_error"], 0.0)
        self.assertEqual(quality["abstention_accuracy"], 0.5)
        self.assertAlmostEqual(summary["engineering"]["task_completion_rate"], 7 / 8)
        refused = [rec(r["id"], status="refused") if r["id"] in (1, 4) else r for r in mixed_records()]
        quality = score.summarize(self.rows(refused), version=4, semantics=2)["quality"]
        self.assertAlmostEqual(quality["false_abstention_rate"], 2 / 5)
        self.assertAlmostEqual(quality["selective_accuracy"], 1 / 3)

    def test_population_counts_hash_and_denominators_are_reported(self):
        summary = score.summarize(self.rows(), version=4, semantics=2)
        self.assertEqual(summary["population"], {
            "gold": 8, "answerable": 6, "unanswerable": 2, "not_evaluable": 1,
            "not_evaluable_by_reason": {"ticker": 1},
            "answerable_evaluable": 5, "answerable_evaluable_numeric": 3, "answerable_evaluable_year": 2,
            "answerable_evaluable_sha256": population_sha(["1", "2", "3", "4", "5"])})
        self.assertEqual(summary["not_evaluable_status"], {"answered": 1})  # per run, descriptive only
        denominators = summary["denominators"]
        self.assertEqual(set(denominators), set(summary["quality"]))
        for metric, count in {"answer_accuracy": 5, "wrong_answer_rate": 5, "false_abstention_rate": 5,
                              "selective_accuracy": 5, "answer_relevance": 5, "numerical_accuracy_1pct": 3,
                              "numerical_accuracy_0.1pct": 3, "median_relative_error": 3, "abstention_accuracy": 2,
                              "recall@5": 0, "faithfulness": 0}.items():
            self.assertEqual(denominators[metric], count, metric)
        self.assertEqual(score.confirmatory_ids({str(r["id"]): r for r in mixed_gold()}), ["1", "2", "3", "4", "5"])
        self.assertEqual(score.population_sha256(["1", "2"]), population_sha(["1", "2"]))

    def test_by_question_type_and_review_status_use_semantics_2(self):
        rows = self.rows()
        types = score.by_question_type(rows, semantics=2)
        self.assertAlmostEqual(types["single_hop"]["answer_accuracy"], 3 / 5)  # the unsupported row stays out
        self.assertEqual(types["unanswerable"]["abstention_accuracy"], 0.5)
        self.assertAlmostEqual(score.by_review_status(rows, semantics=2)["unknown"]["answer_accuracy"], 3 / 5)
        code, _, err, summary = self.score_v2(mixed_gold(), ("a.jsonl", mixed_records(), "advanced_rag"))
        self.assertEqual(code, 0, err)
        self.assertAlmostEqual(summary["by_question_type"]["advanced_rag"]["single_hop"]["answer_accuracy"], 3 / 5)
        self.assertAlmostEqual(summary["by_gold_review_status"]["advanced_rag"]["unknown"]["answer_accuracy"], 3 / 5)
        # every subgroup quality metric reports its denominator (R10), distinct from the subgroup's row count:
        # single_hop holds rows 1-6 (6 answered, AE 1-5, no unanswerable); without --db nothing enters
        # faithfulness, hallucination or recall
        self.assertEqual((types["single_hop"]["n"], types["single_hop"]["denominators"]),
                         (6, {"answer_accuracy": 5, "abstention_accuracy": 0, "faithfulness": 0,
                              "hallucination_rate": 0, "recall@5": 0}))
        self.assertEqual((types["unanswerable"]["n"], types["unanswerable"]["denominators"]),
                         (2, {"answer_accuracy": 0, "abstention_accuracy": 2, "faithfulness": 0,
                              "hallucination_rate": 0, "recall@5": 0}))
        self.assertEqual(types["multi_hop"], {"n": 0})  # an empty subgroup has no metric to count
        statuses = score.by_review_status(rows, semantics=2)
        self.assertEqual((statuses["unknown"]["n"], statuses["unknown"]["denominators"]), (8, {"answer_accuracy": 5}))
        single_hop = summary["by_question_type"]["advanced_rag"]["single_hop"]
        self.assertEqual(single_hop["denominators"]["answer_accuracy"], 5)
        self.assertEqual(summary["by_gold_review_status"]["advanced_rag"]["unknown"]["denominators"],
                         {"answer_accuracy": 5})
        # semantics 1 keeps its entries (byte equality: test_semantics_1_raw_outputs_equal_the_a18294b_scorer)
        v1_rows = [score.score_record(v1_gold(1), rec(1, money(208253201298)), version=4)]
        self.assertNotIn("denominators", score.by_question_type(v1_rows)["single_hop"])
        self.assertNotIn("denominators", score.by_review_status(v1_rows)["unknown"])


# --- paired statistics ------------------------------------------------------------------------
class PairedTest(_Tmp):
    def test_mcnemar_bootstrap_and_consistency_share_the_frozen_population(self):
        code, _, err, summary = self.score_v2(
            mixed_gold(), ("a.jsonl", mixed_records(), "advanced_rag"), ("a2.jsonl", mixed_records(), "advanced_rag"),
            ("b.jsonl", mixed_records(True), "agentic_rag"), extra=["--bootstrap-seed", 5, "--bootstrap-resamples", 30])
        self.assertEqual(code, 0, err)
        ids_sha = population_sha(["1", "2", "3", "4", "5"])
        paired = summary["paired"]
        self.assertEqual((paired["n"], paired["both_correct"], paired["only_a_correct"], paired["only_b_correct"],
                          paired["neither_correct"]), (5, 3, 0, 1, 1))
        self.assertEqual((paired["population"], paired["population_sha256"]), ("answerable_evaluable", ids_sha))
        bootstrap = summary["paired_bootstrap"]
        self.assertEqual((bootstrap["questions"], bootstrap["population_sha256"], bootstrap["difference"]),
                         (5, ids_sha, 0.2))
        consistency = summary["consistency"]["advanced_rag"]
        self.assertEqual((consistency["n"], consistency["population_sha256"]), (5, ids_sha))
        self.assertEqual(summary["systems"]["advanced_rag"]["population"]["answerable_evaluable_sha256"], ids_sha)
        by_type = summary["paired_by_question_type"]
        self.assertEqual((by_type["single_hop"]["n"], by_type["single_hop"]["population_sha256"]), (5, ids_sha))
        self.assertEqual(by_type["unanswerable"]["n"], 0)

    def test_paired_refuses_a_population_id_missing_from_a_run(self):
        gold_rows = {str(r["id"]): r for r in mixed_gold()}
        rows = [score.score_record(gold_rows[str(r["id"])], r, version=4, semantics=2) for r in mixed_records()]
        population = score.confirmatory_ids(gold_rows)
        short = [r for r in rows if r["id"] != 3]
        with self.assertRaisesRegex(ValueError, "'3'"):
            score.paired(rows, short, population=population)
        with self.assertRaisesRegex(ValueError, "'3'"):
            score.paired_bootstrap(rows, short, seed=1, resamples=5, population=population)
        with self.assertRaisesRegex(ValueError, "'3'"):
            score.consistency([rows, short], population=population)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score.paired(rows, [*rows, rows[0]], population=population)

    def test_paired_abstention_counts_over_unanswerable_ids(self):
        gold_rows = {str(r["id"]): r for r in mixed_gold()}
        a = [score.score_record(gold_rows[str(r["id"])], r, version=4, semantics=2) for r in mixed_records()]
        other = [rec(8, status="refused") if r["id"] == 8 else rec(7, money(1)) if r["id"] == 7 else r
                 for r in mixed_records()]
        b = [score.score_record(gold_rows[str(r["id"])], r, version=4, semantics=2) for r in other]
        self.assertEqual(score.paired_abstention(a, b, ids=["7", "8"]),
                         {"n": 2, "both_abstained": 0, "only_a_abstained": 1, "only_b_abstained": 1,
                          "neither_abstained": 0})
        code, _, err, summary = self.score_v2(mixed_gold(), ("a.jsonl", mixed_records(), "advanced_rag"),
                                              ("b.jsonl", other, "agentic_rag"))
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["paired_abstention"]["only_a_abstained"], 1)

    def test_unsupported_rows_never_reach_int_or_mcnemar(self):
        gold_rows = {str(r["id"]): r for r in mixed_gold()}
        rows = [score.score_record(gold_rows[str(r["id"])], r, version=4, semantics=2) for r in mixed_records()]
        self.assertIsNone(next(r for r in rows if r["id"] == 6)["correct"])
        population = score.confirmatory_ids(gold_rows)
        self.assertNotIn("6", population)
        self.assertEqual(score.paired(rows, rows, population=population)["n"], 5)
        self.assertEqual(score.paired_bootstrap(rows, rows, seed=1, resamples=5, population=population)["questions"], 5)


# --- outputs and environment ------------------------------------------------------------------
class OutputTest(_Tmp):
    def test_semantics_2_summary_keys_and_gold_sha256(self):
        code, _, err, summary = self.score_v2(mixed_gold(), ("a.jsonl", mixed_records(), "advanced_rag"))
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["scoring_semantics"], 2)
        self.assertEqual(summary["gold"]["schema_version"], V2)
        self.assertEqual(summary["gold"]["sha256"], hashlib.sha256((self.tmp / "gold.jsonl").read_bytes()).hexdigest())
        system = summary["systems"]["advanced_rag"]
        for key in ("population", "denominators"):
            self.assertIn(key, system)
        self.assertEqual(system["verdicts"]["not_evaluable"], 1)
        row = json.loads((self.tmp / "out" / "scores.jsonl").read_text(encoding="utf-8").splitlines()[5])
        self.assertEqual((row["evaluation"], row["unsupported_reason"], row["answer_type"], row["verdict"]),
                         ("unsupported", "ticker", None, "not_evaluable"))

    def test_markdown_adds_scope_and_columns_under_semantics_2_only(self):
        code, stdout, err, _ = self.score_v2(mixed_gold(), ("a.jsonl", mixed_records(), "advanced_rag"),
                                             ("b.jsonl", mixed_records(True), "agentic_rag"))
        self.assertEqual(code, 0, err)
        lines = stdout.splitlines()
        self.assertTrue(lines[0].startswith("Scoring semantics 2"), lines[0])
        self.assertIn("full", lines[0])
        for text in ("Not evaluable", "answerable and evaluable", "Paired abstention"):
            self.assertIn(text, stdout)
        # the by-type table separates the accuracy denominator from the subgroup's row count
        self.assertIn("| single_hop (n=6, denominator 5) |", stdout)
        self.assertIn("| unanswerable (n=2, denominator 2) |", stdout)
        root = self.tmp / "v1"
        root.mkdir()
        code, stdout, err = run_main(score, ["--gold", write_jsonl(root / "gold.jsonl", _scorer_gold()),
                                             "--run", write_run(root / "a.jsonl", _scorer_records(FP))])
        self.assertEqual(code, 0, err)
        for text in ("Scoring semantics", "Not evaluable", "Paired abstention", "denominator"):
            self.assertNotIn(text, stdout)

    def test_scorer_imports_only_stdlib_and_config_settings(self):
        tree = ast.parse((PROJECT_ROOT / "scripts" / "score_experiment.py").read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module)
        outside = {m for m in modules if m.split(".")[0] not in sys.stdlib_module_names and m != "__future__"}
        self.assertEqual(outside, {"config.settings"})


if __name__ == "__main__":
    unittest.main()
