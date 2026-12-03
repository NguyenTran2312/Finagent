"""Scoring of run_experiment.py records against ViFinQA gold rows (synthetic gold only)."""

import dataclasses
import importlib.util
import io
import json
import sys
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal as D
from pathlib import Path

from config.settings import ParaphraseSettings
from src.agent.experiment import MANIFEST_VERSION, experiment_config, manifest_id, run_record
from src.agent.types import AgentRun
from src.calculation import Answer, Dimension, FactSource, Quantity
from tests.agent_fixtures import planner_cases

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("score_experiment", PROJECT_ROOT / "scripts" / "score_experiment.py")
score = importlib.util.module_from_spec(_spec)
sys.modules["score_experiment"] = score  # @dataclass resolves its module by name
_spec.loader.exec_module(score)

ISCLOSE = {"mode": "math_isclose", "relative_tolerance": "1e-9", "absolute_tolerance": "1e-8"}
PLANNER = ParaphraseSettings().model_dump()  # the planner settings a version-3 manifest records
RECORD_CONFIG = dataclasses.asdict(experiment_config("advanced_rag"))  # a record's config (fixtures)


def gold(gid=1, value="208253.201298", unit="million VND", comparison=None, docs=("VJC_2018_separate",),
         scope="single_document", reasoning=("direct_extraction",), question=None, evidence=None):
    """``evidence``: one list of ``(page index, modality)`` alternatives per required evidence group."""
    evidence = evidence if evidence is not None else [[(43, "table")]]
    items, groups = [], []
    for g, alternatives in enumerate(evidence):
        ids = []
        for a, (page, modality) in enumerate(alternatives):
            ids.append(f"ev{g}_{a}")
            items.append({"evidence_id": f"ev{g}_{a}", "document_id": docs[0], "modality": modality,
                          "page_ids": [f"{docs[0]}:extracted:{page + 1}:{page}"]})
        groups.append({"id": f"g{g}", "alternative_evidence_ids": ids})
    return {"id": gid, "question": question or f"Câu {gid}?", "gold_answer_numeric": value, "answer_unit": unit,
            "comparison": comparison or {"mode": "exact_decimal", "rounding": "none"},
            "gold_documents": [{"document_id": d} for d in docs], "retrieval_scope": scope,
            "reasoning_type": list(reasoning), "gold_evidence": items, "required_evidence_groups": groups}


def unanswerable(gid=9):
    return {"id": gid, "question": f"Câu {gid}?", "answerable": False}


def money(dong, unit="trieu"):
    return {"kind": "quantity", "value": {"value": str(dong), "dimension": "money"}, "unit": unit}


def ratio(value, unit="percent"):
    return {"kind": "quantity", "value": {"value": str(value), "dimension": "ratio"}, "unit": unit}


def record(gid=1, answer=None, status="answered", reason=None, docs=("VJC_2018_separate",),
           system="advanced_rag", manifest="m1", question=None, llm_calls=2, sources=None, retrieval=(),
           seconds=1.5, fingerprint=None, tokens_by_stage=None, model="test-model", config=None):
    rec = {"id": gid, "system": system, "manifest_id": manifest, "question": question or f"Câu {gid}?",
            "model": model, "config": config if config is not None else RECORD_CONFIG,
            "status": status, "reason": reason, "answer": answer,
            "sources": sources if sources is not None else [{"doc_id": d} for d in docs],
            "retrieval": [{"ranked": list(r)} for r in retrieval],
            "telemetry": {"seconds": seconds, "llm_calls": llm_calls, "retrieval_calls": 3,
                          "tokens": {"total": 100, "complete": True, "estimated_cost_usd": "0.01"}}}
    if fingerprint is not None:
        rec["semantic_fingerprint"] = fingerprint
    if tokens_by_stage is not None:
        rec["telemetry"]["tokens_by_stage"] = tokens_by_stage
    return rec


class UnitAndComparisonTest(unittest.TestCase):
    def test_gold_units_normalise_spellings(self):
        self.assertEqual(score.gold_unit("million_VND"), score.gold_unit("million VND"))
        self.assertEqual(score.gold_unit("thousand_billion_VND"), score.gold_unit("trillion VND"))
        self.assertEqual(score.gold_unit("percentage_points"), ("quantity", "ratio", D("0.01")))
        with self.assertRaises(ValueError):
            score.gold_unit("USD")

    def test_comparison_modes(self):
        self.assertTrue(score.matches(D("1.0"), D("1"), {"mode": "exact_decimal", "rounding": "none"}))
        self.assertFalse(score.matches(D("1.0000001"), D("1"), {"mode": "exact_decimal"}))
        self.assertTrue(score.matches(D("1.5"), D("1.4"), {"mode": "absolute_tolerance", "tolerance": "0.1"}))
        self.assertFalse(score.matches(D("1.6"), D("1.4"), {"mode": "absolute_tolerance", "tolerance": "0.1"}))
        self.assertTrue(score.matches(D("100.00000001"), D("100"), ISCLOSE))
        self.assertFalse(score.matches(D("100.001"), D("100"), ISCLOSE))
        for rule in ({"mode": "exact_decimal", "rounding": "half_up"}, {"mode": "fuzzy"}):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                score.matches(D(1), D(1), rule)

    def test_answer_conversion_to_the_gold_unit(self):
        self.assertEqual(score.answer_in_gold_unit(money(208253201298), "million VND"), D("208253.201298"))
        self.assertEqual(score.answer_in_gold_unit(ratio("0.2134"), "%"), D("21.34"))
        self.assertEqual(score.answer_in_gold_unit(ratio("0.032", "percentage_points"), "percentage points"),
                         D("3.2"))
        self.assertEqual(score.answer_in_gold_unit(ratio("1.5", "times"), "times"), D("1.5"))
        self.assertEqual(score.answer_in_gold_unit({"kind": "count", "value": 2, "unit": "count"}, "count"), D(2))

    def test_answers_that_cannot_be_the_gold_unit(self):
        for answer, unit in ((money(5), "%"), (ratio("0.1"), "billion VND"),
                             ({"kind": "ticker", "value": "VJC", "unit": "ticker"}, "count"),
                             ({"kind": "count", "value": True, "unit": "count"}, "count"),
                             (None, "%")):
            with self.subTest(answer=answer, unit=unit):
                self.assertIsNone(score.answer_in_gold_unit(answer, unit))


class ScoreRecordTest(unittest.TestCase):
    def test_verdicts(self):
        g = gold()
        cases = ((record(answer=money(208253201298)), "correct"),
                 (record(answer=money(208253201299)), "wrong_value"),
                 (record(answer=ratio("0.5")), "unit_mismatch"),
                 (record(status="refused", reason="facts_missing"), "not_answered"))
        for rec, verdict in cases:
            with self.subTest(verdict=verdict):
                row = score.score_record(g, rec)
                self.assertEqual((row["verdict"], row["correct"]), (verdict, verdict == "correct"))

    def test_citations_and_telemetry(self):
        g = gold(docs=("A", "B"))
        row = score.score_record(g, record(answer=money(208253201298), docs=("A", "C")))
        self.assertEqual((row["doc_hit"], row["doc_recall"], row["faithful"]), (True, 0.5, None))
        self.assertEqual((row["llm_calls"], row["retrieval_calls"], row["total_tokens"]), (2, 3, 100))
        self.assertIsNone(score.score_record(g, record(status="refused", docs=()))["doc_hit"])

    def test_records_written_by_run_record_are_scored(self):
        source = FactSource("c1", "VJC_2018_separate", 44, "Lãi tiền gửi", "208.253.201.298", "VND", D(1))
        run = AgentRun("answered", "", None, Answer("quantity", Quantity(D("208253201298"), Dimension.MONEY), "trieu"),
                       (source,), (), 2, 0.1)
        rec = run_record(run, question_id=1, question="Câu 1?", system="advanced_rag",
                         config=experiment_config("advanced_rag"), model="m", retrieval_calls=1,
                         llm_calls_by_stage={}, tokens=None)
        row = score.score_record(gold(), rec)
        self.assertEqual((row["verdict"], row["doc_hit"]), ("correct", True))

    def test_percent_answer_against_isclose_gold(self):
        g = gold(value="21.34", unit="%", comparison=ISCLOSE)
        self.assertEqual(score.score_record(g, record(answer=ratio("0.2134")))["verdict"], "correct")
        self.assertEqual(score.score_record(g, record(answer=ratio("0.2135")))["verdict"], "wrong_value")


class SummaryTest(unittest.TestCase):
    def test_summary_rates(self):
        golds = [gold(1), gold(2, scope="multi_document", reasoning=("simple_calculation",)),
                 gold(3, scope="multi_document", reasoning=("simple_calculation",))]
        records = [record(1, answer=money(208253201298), seconds=1),
                   record(2, answer=money(209294467304), seconds=2),  # 0.5% above the gold value
                   record(3, status="refused", reason="gates_failed", seconds=10)]
        summary = score.summarize([score.score_record(g, r) for g, r in zip(golds, records)])
        quality, engineering = summary["quality"], summary["engineering"]
        self.assertEqual((summary["n"], summary["answerable"], summary["unanswerable"]), (3, 3, 0))
        # A number 0.5% off is a wrong answer; only the relaxed numerical metric accepts it.
        self.assertEqual((quality["answer_accuracy"], quality["numerical_accuracy_1pct"],
                          quality["numerical_accuracy_0.1pct"]), (1 / 3, 2 / 3, 1 / 3))
        self.assertEqual((quality["selective_accuracy"], quality["wrong_answer_rate"],
                          quality["false_abstention_rate"], quality["abstention_accuracy"]),
                         (1 / 2, 1 / 3, 1 / 3, None))
        self.assertEqual(summary["verdicts"]["wrong_value"], 1)
        self.assertEqual(summary["not_answered_reasons"], {"gates_failed": 1})
        self.assertEqual(engineering["latency_p50_s"], 2.0)
        self.assertAlmostEqual(engineering["latency_p95_s"], 9.2)
        self.assertEqual((engineering["task_completion_rate"], engineering["refusal_rate"],
                          engineering["execution_failure_rate"]), (2 / 3, 1 / 3, 0.0))
        self.assertEqual(engineering["total_cost_usd"], "0.03")
        self.assertIsNone(quality["faithfulness"])  # needs the corpus

    def test_cost_total_needs_every_row(self):
        rows = [score.score_record(gold(), record(answer=money(1)))]
        rows[0]["cost_usd"] = None
        self.assertIsNone(score.summarize(rows)["engineering"]["total_cost_usd"])

    def test_unanswerable_questions(self):
        rows = [score.score_record(unanswerable(1), record(1, status="refused", reason="facts_missing")),
                score.score_record(unanswerable(2), record(2, answer=money(1)))]
        self.assertEqual([r["verdict"] for r in rows], ["abstained", "answered_unanswerable"])
        quality = score.summarize(rows)["quality"]
        self.assertEqual((quality["abstention_accuracy"], quality["answer_accuracy"]), (0.5, None))

    def test_percentile(self):
        self.assertEqual(score.percentile([3, 1, 2, None], 50), 2.0)
        self.assertAlmostEqual(score.percentile([1, 2], 95), 1.95)
        self.assertIsNone(score.percentile([None], 50))

    def test_consistency(self):
        first = [{"id": 1, "verdict": "correct", "answer_in_gold_unit": "1", "correct": True},
                 {"id": 2, "verdict": "wrong_value", "answer_in_gold_unit": "2", "correct": False}]
        second = [{"id": 1, "verdict": "correct", "answer_in_gold_unit": "1", "correct": True},
                  {"id": 2, "verdict": "wrong_value", "answer_in_gold_unit": "3", "correct": False}]
        self.assertIsNone(score.consistency([first]))
        self.assertEqual(score.consistency([first, second]), {"runs": 2, "n": 2, "answer_consistency": 0.5,
                                                              "correctness_consistency": 1.0})

    def test_mcnemar_exact(self):
        self.assertEqual(score.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(score.mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(score.mcnemar_exact(3, 1), 0.625)
        self.assertAlmostEqual(score.mcnemar_exact(1, 3), 0.625)

    def test_paired_counts(self):
        a = [{"id": 1, "correct": True}, {"id": 2, "correct": True}, {"id": 3, "correct": False}]
        b = [{"id": 1, "correct": True}, {"id": 2, "correct": False}, {"id": 3, "correct": False},
             {"id": 4, "correct": True}]
        self.assertEqual(score.paired(a, b), {"n": 3, "both_correct": 1, "only_a_correct": 1, "only_b_correct": 0,
                                              "neither_correct": 1, "mcnemar_exact_p": 1.0})


class QuestionTypeTest(unittest.TestCase):
    def test_types_from_gold_fields(self):
        two_tables = [[(1, "table")], [(2, "table")]]
        cases = {
            "lookup": (gold(), ["single_hop"]),
            "calculation": (gold(reasoning=("simple_calculation",), evidence=two_tables),
                            ["multi_hop", "numerical_reasoning", "table_reasoning"]),
            "text evidence": (gold(reasoning=("simple_calculation",), evidence=[[(1, "table")], [(2, "text")]]),
                              ["multi_hop", "numerical_reasoning"]),
            "two documents": (gold(docs=("A", "B"), scope="multi_document", reasoning=("aggregation",),
                                   evidence=two_tables),
                              ["multi_hop", "numerical_reasoning", "cross_document"]),
            "two operands, one table": (gold(reasoning=("simple_calculation",)) | {"operands": [{}, {}]},
                                        ["numerical_reasoning", "table_reasoning"]),
            "conditional": (gold(reasoning=("multi_hop_conditional",)), ["multi_hop"]),
            "unanswerable": (unanswerable(), ["unanswerable"]),
            "other": (gold(reasoning=("ranking",)), ["other"]),
        }
        for name, (row, types) in cases.items():
            with self.subTest(name):
                self.assertEqual(score.question_types(row), types)

    def test_gold_page_ids_map_to_corpus_pages(self):
        self.assertEqual(score.corpus_page_id("VJC_2018_x:extracted:44:43"), "VJC_2018_x:page:43")
        with self.assertRaises(ValueError):
            score.corpus_page_id("VJC_2018_x:page:43")
        pages, groups = score.evidence_pages(gold(evidence=[[(1, "table"), (5, "table")], [(2, "table")]]))
        doc = "VJC_2018_separate"
        self.assertEqual(groups, [{f"{doc}:page:1", f"{doc}:page:5"}, {f"{doc}:page:2"}])
        self.assertEqual(pages, {f"{doc}:page:1", f"{doc}:page:5", f"{doc}:page:2"})

    def test_grounded(self):
        self.assertTrue(score.grounded("208.253.201.298", "<td>208.253.201.298</td>"))
        self.assertTrue(score.grounded("(1.950)", "<td>1.950</td>"))
        self.assertFalse(score.grounded("1.951", "<td>1.950</td>"))
        self.assertFalse(score.grounded("", "<td>1.950</td>"))
        self.assertFalse(score.grounded("1.950", None))


class CorpusMetricsTest(unittest.TestCase):
    DOC = "VJC_2018_separate"

    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        db = tmp / "corpus.sqlite3"
        conn = sqlite3.connect(db)
        with conn:
            conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, page_id TEXT, text TEXT)")
            conn.executemany("INSERT INTO chunks VALUES (?, ?, ?)", [
                ("c43", f"{self.DOC}:page:43", "<td>Lãi tiền gửi</td><td>208.253.201.298</td>"),
                ("c44", f"{self.DOC}:page:44", "<td>Lãi tiền gửi</td><td>69.917.578.051</td>"),
                ("c50", f"{self.DOC}:page:50", "<td>Khác</td><td>1</td>"),
            ])
        conn.close()
        self.corpus = score.Corpus(db)
        self.addCleanup(self.corpus.close)

    def source(self, chunk_id, raw):
        return {"chunk_id": chunk_id, "doc_id": self.DOC, "raw_text": raw}

    def test_faithful_and_cited_on_gold_pages(self):
        g = gold(evidence=[[(43, "table")], [(44, "table")]])
        rec = record(answer=money(208253201298), sources=[self.source("c43", "208.253.201.298"),
                                                          self.source("c50", "1")])
        row = score.score_record(g, rec, self.corpus)
        self.assertEqual((row["faithful"], row["citation_correct"], row["citation_page_precision"],
                          row["ungrounded_citations"]), (True, True, 0.5, 0))

    def test_unsupported_value_is_a_hallucination(self):
        rec = record(answer=money(208253201298), sources=[self.source("c44", "208.253.201.298")])
        row = score.score_record(gold(), rec, self.corpus)
        self.assertEqual((row["faithful"], row["citation_correct"], row["ungrounded_citations"]), (False, False, 1))
        self.assertEqual(score.summarize([row])["quality"]["hallucination_rate"], 1.0)

    def test_recall_and_precision_at_k(self):
        g = gold(evidence=[[(43, "table")], [(44, "table")]])
        rec = record(answer=money(208253201298), retrieval=[["c50", "c43"], ["c44", "c50"]])
        row = score.score_record(g, rec, self.corpus)
        self.assertEqual((row["recall@1"], row["precision@1"]), (0.5, 0.5))
        self.assertEqual((row["recall@3"], row["precision@3"]), (1.0, 0.5))
        no_retrieval = score.score_record(g, record(answer=money(1)), self.corpus)
        self.assertEqual((no_retrieval["recall@5"], no_retrieval["precision@5"]), (0.0, None))


class LoadAndMainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.gold = self.write("gold.jsonl", [gold(1), gold(2, value="21.34", unit="%", comparison=ISCLOSE)])

    def write(self, name, rows):
        path = self.tmp / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return path

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = score.main([str(a) for a in argv])
            except SystemExit as exit_:
                code = exit_.code
        return code, out.getvalue(), err.getvalue()

    def test_load_run_rejects_mixed_or_inconsistent_files(self):
        golds = score.load_gold(self.gold)
        cases = {"mixed": [record(1), record(2, system="agentic_rag")],
                 "manifests": [record(1), record(2, manifest="m2")],
                 "duplicate": [record(1), record(1)],
                 "question": [record(1, question="Khác?")]}
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                score.load_run(self.write(f"{name}.jsonl", rows), golds)

    def test_load_run_keeps_only_gold_ids(self):
        system, records, _identity = score.load_run(self.write("r.jsonl", [record(1), record(9)]),
                                                    score.load_gold(self.gold))
        self.assertEqual((system, list(records)), ("advanced_rag", ["1"]))

    def test_load_gold_rejects_unknown_units(self):
        with self.assertRaises(ValueError):
            score.load_gold(self.write("bad.jsonl", [gold(unit="USD")]))

    def test_two_runs_scored_and_compared(self):
        advanced = self.write("adv.jsonl", [record(1, answer=money(208253201298)),
                                            record(2, status="refused", reason="data_not_gathered")])
        agentic = self.write("agt.jsonl", [record(1, answer=money(208253201298), system="agentic_rag", manifest="m9"),
                                           record(2, answer=ratio("0.2134"), system="agentic_rag", manifest="m9",
                                                  llm_calls=5)])
        out_dir = self.tmp / "out"
        out_dir.mkdir()
        code, out, err = self.main("--gold", self.gold, "--run", advanced, "--run", agentic, "--out-dir", out_dir)
        self.assertEqual(code, 0, err)
        self.assertIn("| Answer accuracy | 50.0% | 100.0% |", out)
        self.assertIn("| LLM calls (mean) | 2.00 | 3.50 |", out)
        self.assertIn("| single_hop (n=2) | 50.0% | 100.0% |", out)
        self.assertIn("only agentic_rag 1", out)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["paired"]["only_b_correct"], 1)
        self.assertEqual(summary["systems"]["advanced_rag"]["not_answered_reasons"], {"data_not_gathered": 1})
        self.assertEqual(summary["by_question_type"]["agentic_rag"]["single_hop"]["answer_accuracy"], 1.0)
        rows = [json.loads(l) for l in (out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 4)

    def test_partial_runs_need_the_flag(self):
        run = self.write("adv.jsonl", [record(1, answer=money(208253201298))])
        code, _, err = self.main("--gold", self.gold, "--run", run)
        self.assertEqual(code, 2)
        self.assertIn("misses 1 of 2 gold ids", err)
        code, out, _ = self.main("--gold", self.gold, "--run", run, "--allow-partial")
        self.assertEqual(code, 0)
        self.assertIn("| Questions | 1 |", out)

    def test_same_file_twice_is_refused(self):
        run = self.write("adv.jsonl", [record(1), record(2)])
        code, _, err = self.main("--gold", self.gold, "--run", run, "--run", run)
        self.assertEqual(code, 2)
        self.assertIn("the same run file is given twice", err)

    def test_repeated_runs_give_consistency(self):
        first = self.write("a1.jsonl", [record(1, answer=money(208253201298)), record(2, answer=ratio("0.2134"))])
        second = self.write("a2.jsonl", [record(1, answer=money(208253201298), manifest="m2"),
                                         record(2, answer=ratio("0.3"), manifest="m2")])
        out_dir = self.tmp / "out"
        out_dir.mkdir()
        code, out, err = self.main("--gold", self.gold, "--run", first, "--run", second, "--out-dir", out_dir)
        self.assertEqual(code, 0, err)
        self.assertIn("| Metric | advanced_rag | advanced_rag#2 |", out)
        self.assertNotIn("Paired comparison", out)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["consistency"]["advanced_rag"]["answer_consistency"], 0.5)

    def test_three_systems_are_refused(self):
        runs = [self.write(f"{s}.jsonl", [record(1, system=s), record(2, system=s)]) for s in ("a", "b", "c")]
        code, _, err = self.main("--gold", self.gold, *[x for r in runs for x in ("--run", r)])
        self.assertEqual(code, 2)
        self.assertIn("more than two systems", err)

    def test_missing_database_is_refused(self):
        run = self.write("adv.jsonl", [record(1), record(2)])
        code, _, err = self.main("--gold", self.gold, "--run", run, "--db", self.tmp / "none.sqlite3")
        self.assertEqual(code, 2)
        self.assertIn("database not found", err)


def stage(calls=1, inp=10, out=2, complete=True):
    return {"calls": calls, "input_tokens": inp, "output_tokens": out, "complete": complete}


def summary_row(planner=None, **extra):
    row = {"id": 1, "answerable": True, "answered": True, "verdict": "correct", "relative_error": "0",
           "faithful": None, "citation_correct": None, "citation_page_precision": None, "doc_hit": None,
           "doc_recall": None, "relevant": True, "reason": None, "status": "answered", "seconds": 1.0,
           "total_tokens": 100, "cost_usd": None, "llm_calls": 2, "retrieval_calls": 1, "correct": True,
           "question_types": [], "review_status": None,
           **{f"recall@{k}": None for k in score.K_VALUES}, **{f"precision@{k}": None for k in score.K_VALUES}}
    if planner is not None:
        row["tokens_by_stage"] = {"QueryPlan": planner}
    return row | extra


class FingerprintAndTokensTest(unittest.TestCase):
    setUp, write, main = LoadAndMainTest.setUp, LoadAndMainTest.write, LoadAndMainTest.main

    def sidecar(self, run, official=True, commit="c" * 40, fingerprint="f" * 64, bind=True,
                version=3, planner=PLANNER, **identity):
        """Write the sidecar; ``bind`` stamps its real manifest id on the run's records. Version 3
        records the planner settings (``planner``) and, like the runner, the records' system, model
        and config (``identity`` overrides them, None leaves one out); older versions have only
        ``identity``."""
        manifest = {"manifest_version": version,
                    "code": {"commit": commit, "dirty": False, "untracked": False, "official": official},
                    "semantic": {"fingerprint": fingerprint, "version": 1, "vocabulary_chars": 1}}
        if planner is not None and version not in (1, 2):
            manifest["paraphrase"] = planner
            first = json.loads(run.read_text(encoding="utf-8").splitlines()[0])
            identity = {"system": first["system"], "model": first["model"], "config": first["config"], **identity}
        identity = {key: value for key, value in identity.items() if value is not None}
        if "system" in identity:
            manifest["system"] = identity["system"]
        if "model" in identity:
            manifest["llm"] = {"provider": "openai", "model": identity["model"]}
        if "config" in identity:
            manifest["config"] = identity["config"]
        self.write_manifest(run, manifest, bind)

    def write_manifest(self, run, manifest, bind=True):
        run.with_name(run.name + ".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if bind:
            rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines() if line.strip()]
            for row in rows:
                row["manifest_id"] = manifest_id(manifest)
            run.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def two_records(self, **kw):
        return [record(1, answer=money(208253201298), **kw), record(2, answer=ratio("0.2134"), **kw)]

    def test_refuses_mismatched_fingerprints_across_systems(self):
        a = self.write("adv.jsonl", self.two_records(fingerprint="aaaa1111"))
        b = self.write("agt.jsonl", self.two_records(fingerprint="bbbb2222", system="agentic_rag", manifest="m9"))
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        for text in ("aaaa1111", "bbbb2222", "adv.jsonl", "agt.jsonl"):
            self.assertIn(text, str(code))
        self.assertEqual(out, "")

    def test_refuses_mismatched_fingerprints_across_repeats(self):
        a = self.write("r1.jsonl", self.two_records(fingerprint="aaaa1111"))
        b = self.write("r2.jsonl", self.two_records(fingerprint="bbbb2222", manifest="m2"))
        code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
        for text in ("aaaa1111", "bbbb2222", "r1.jsonl", "r2.jsonl"):
            self.assertIn(text, str(code))

    def test_refuses_mixed_legacy_and_fingerprinted(self):
        a = self.write("r1.jsonl", self.two_records(fingerprint="aaaa1111"))
        b = self.write("r2.jsonl", self.two_records(manifest="m2"))
        code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertIn("r2.jsonl", str(code))
        self.assertEqual(out, "")

    def test_accepts_two_legacy_runs_with_note(self):
        a = self.write("r1.jsonl", self.two_records())
        b = self.write("r2.jsonl", self.two_records(manifest="m2"))
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertEqual(code, 0, err)
        self.assertIn("semantic identity not recorded", out)
        self.assertIn("(exploratory)", out)

    def test_single_file_scores_alone(self):
        a = self.write("r1.jsonl", self.two_records(fingerprint="aaaa1111"))
        code, out, err = self.main("--gold", self.gold, "--run", a)
        self.assertEqual(code, 0, err)
        self.assertIn("aaaa1111", out)
        self.assertNotIn("semantic identity not recorded", out)

    def test_mixed_fingerprint_within_file_refused(self):
        rows = [record(1, fingerprint="aaaa1111"), record(2, fingerprint="bbbb2222")]
        with self.assertRaises(SystemExit) as caught:
            score.load_run(self.write("mix.jsonl", rows), score.load_gold(self.gold))
        self.assertIn("mix.jsonl", str(caught.exception.code))

    def test_load_run_reads_sidecar(self):
        golds = score.load_gold(self.gold)
        run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
        _, _, identity = score.load_run(run, golds)
        self.assertEqual((identity.official, identity.commit, identity.fingerprint),
                         (False, None, "f" * 64))
        self.sidecar(run)
        _, _, identity = score.load_run(run, golds)
        self.assertEqual((identity.official, identity.commit, identity.path), (True, "c" * 40, run))

    def test_sidecar_matching_records_gives_label(self):
        golds = score.load_gold(self.gold)
        for official, label in ((False, "exploratory"), (True, "official")):
            with self.subTest(official=official):
                run = self.write(f"m{official}.jsonl", self.two_records(fingerprint="f" * 64))
                self.sidecar(run, official=official)
                _, _, identity = score.load_run(run, golds)
                self.assertEqual(score.run_label([identity]), label)

    def test_sidecar_fingerprint_differs_from_records_refused(self):
        run = self.write("r1.jsonl", self.two_records(fingerprint="a" * 64))
        self.sidecar(run, fingerprint="b" * 64)
        with self.assertRaises(SystemExit) as caught:
            score.load_run(run, score.load_gold(self.gold))
        message = str(caught.exception.code)
        for text in ("r1.jsonl.manifest.json", "a" * 64, "b" * 64):
            self.assertIn(text, message)

    def test_sidecar_of_another_run_refused(self):
        run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64, manifest="m-other"))
        self.sidecar(run, bind=False)
        manifest = json.loads(run.with_name(run.name + ".manifest.json").read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit) as caught:
            score.load_run(run, score.load_gold(self.gold))
        message = str(caught.exception.code)
        for text in ("r1.jsonl.manifest.json", "m-other", manifest_id(manifest)):
            self.assertIn(text, message)

    def test_stale_official_sidecar_on_exploratory_records_refused(self):
        run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
        self.sidecar(run, official=False)  # records now carry the exploratory manifest id
        self.sidecar(run, official=True, bind=False)  # the sidecar is later replaced by an official one
        with self.assertRaises(SystemExit):
            score.load_run(run, score.load_gold(self.gold))

    def test_records_without_manifest_id_next_to_sidecar_refused(self):
        run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
        rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            del row["manifest_id"]
        run.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        self.sidecar(run, bind=False)
        with self.assertRaises(SystemExit):
            score.load_run(run, score.load_gold(self.gold))

    def test_legacy_records_without_sidecar_score_as_before(self):
        run = self.write("r1.jsonl", self.two_records())
        _, _, identity = score.load_run(run, score.load_gold(self.gold))
        self.assertEqual((identity.fingerprint, identity.official, identity.commit), (None, False, None))
        self.assertEqual(score.check_fingerprints([identity]), "semantic identity not recorded")

    def test_legacy_shaped_sidecar_is_accepted(self):
        run = self.write("r1.jsonl", self.two_records())
        manifest = {"manifest_version": 1, "code": {"commit": "c" * 40, "dirty": True}}
        self.write_manifest(run, manifest)
        _, _, identity = score.load_run(run, score.load_gold(self.gold))
        self.assertEqual((identity.fingerprint, identity.official, identity.commit), (None, False, "c" * 40))

    def test_identity_function_equals_runner_manifest_id(self):
        sample = {"code": {"commit": "c" * 40, "official": True}, "semantic": {"fingerprint": "é"}, "n": [1, 2]}
        self.assertEqual(score._manifest_id(sample), manifest_id(sample))

    def test_official_label(self):
        I = score.RunIdentity
        p = Path("x")
        off = I(p, "f1", True, "c1")
        self.assertEqual(score.run_label([off, I(p, "f1", True, "c1")]), "official")
        self.assertEqual(score.run_label([off, I(p, "f1", False, "c1")]), "exploratory")
        self.assertEqual(score.run_label([off, I(p, "f1", True, "c2")]), "exploratory")
        self.assertEqual(score.run_label([I(p, None, True, "c1")]), "exploratory")

    def test_official_label_in_report_and_commit_mismatch_still_scored(self):
        a = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
        b = self.write("r2.jsonl", self.two_records(fingerprint="f" * 64, manifest="m2"))
        self.sidecar(a)
        self.sidecar(b)
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertEqual(code, 0, err)
        self.assertIn("(official)", out)
        self.assertIn("f" * 12, out)
        self.sidecar(b, commit="d" * 40)
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertEqual(code, 0, err)
        self.assertIn("(exploratory)", out)
        self.assertNotIn("(official)", out)

    # --- manifest versions and planner provenance -------------------------------------------
    def pair(self, a_kw=None, b_kw=None, b_system="agentic_rag"):
        """An advanced_rag run and a second run (another system by default), each with a sidecar."""
        a = self.write("adv.jsonl", self.two_records(fingerprint="f" * 64))
        b = self.write("agt.jsonl", self.two_records(fingerprint="f" * 64, system=b_system, manifest="m9"))
        self.sidecar(a, **(a_kw or {}))
        self.sidecar(b, **(b_kw or {}))
        return a, b

    def test_identity_keeps_manifest_version_and_planner_settings(self):
        golds = score.load_gold(self.gold)
        run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
        self.sidecar(run)
        _, _, identity = score.load_run(run, golds)
        self.assertEqual((identity.manifest_version, identity.paraphrase), (3, PLANNER))
        self.assertEqual(MANIFEST_VERSION, 4)
        self.sidecar(run, version=2)
        _, _, identity = score.load_run(run, golds)
        self.assertEqual((identity.manifest_version, identity.paraphrase), (2, None))

    def test_v3_runs_with_identical_planner_settings_are_compared(self):
        a, b = self.pair()
        out_dir = self.tmp / "out"
        out_dir.mkdir()
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b, "--out-dir", out_dir)
        self.assertEqual(code, 0, err)
        self.assertIn("## Paired comparison: advanced_rag vs agentic_rag (official)", out)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["paired_label"], "official")
        for label in ("advanced_rag", "agentic_rag"):
            self.assertEqual((summary["identity"][label]["manifest_version"], summary["identity"][label]["paraphrase"]),
                             (3, PLANNER))

    def test_v3_runs_with_different_planner_settings_are_refused(self):
        for b_system in ("agentic_rag", "advanced_rag"):  # paired comparison, then repeated runs
            with self.subTest(b_system=b_system):
                a, b = self.pair(b_kw={"planner": dict(PLANNER, max_subqueries=1)}, b_system=b_system)
                code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
                message = str(code)
                for text in ("planner settings differ", "adv.jsonl", "agt.jsonl", "max_subqueries"):
                    self.assertIn(text, message)
                self.assertEqual(out, "")

    def test_v3_and_v2_runs_are_refused(self):
        for kw in ({"version": 2}, {"version": 2, "official": False}):
            with self.subTest(kw=kw):
                a, b = self.pair(b_kw=kw)
                code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
                for text in ("manifest versions differ", "adv.jsonl: 3", "agt.jsonl: 2"):
                    self.assertIn(text, str(code))
                self.assertEqual(out, "")

    def test_v3_run_and_a_run_without_manifest_are_refused(self):
        a = self.write("adv.jsonl", self.two_records(fingerprint="f" * 64))
        b = self.write("agt.jsonl", self.two_records(fingerprint="f" * 64, system="agentic_rag", manifest="m9"))
        self.sidecar(a)
        code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertIn("manifest versions differ", str(code))
        self.assertIn("agt.jsonl: no manifest", str(code))
        self.assertEqual(out, "")

    def test_unsupported_manifest_versions_are_refused(self):
        for version in (99, 0, None, "3", True):
            with self.subTest(version=version):
                a, b = self.pair(b_kw={"version": version} if version is not None else {"version": 3})
                if version is None:  # no manifest_version key at all
                    manifest = json.loads(b.with_name(b.name + ".manifest.json").read_text(encoding="utf-8"))
                    del manifest["manifest_version"]
                    self.write_manifest(b, manifest)
                code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
                self.assertIn("unsupported manifest version", str(code))
                self.assertIn("agt.jsonl.manifest.json", str(code))
                self.assertEqual(out, "")
        run = self.write("alone.jsonl", self.two_records(fingerprint="f" * 64))
        self.sidecar(run, version=99)  # refused on its own too
        code, out, _ = self.main("--gold", self.gold, "--run", run)
        self.assertIn("unsupported manifest version 99", str(code))

    def test_v3_manifest_without_planner_settings_is_refused(self):
        for planner in (None, {}, "8"):
            with self.subTest(planner=planner):
                run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
                self.sidecar(run)
                manifest = json.loads(run.with_name(run.name + ".manifest.json").read_text(encoding="utf-8"))
                if planner is None:
                    del manifest["paraphrase"]
                else:
                    manifest["paraphrase"] = planner
                self.write_manifest(run, manifest)
                with self.assertRaises(SystemExit) as caught:
                    score.load_run(run, score.load_gold(self.gold))
                self.assertIn("planner settings", str(caught.exception.code))

    def test_v2_official_controlled_comparison_is_refused(self):
        for b_system in ("agentic_rag", "advanced_rag"):
            with self.subTest(b_system=b_system):
                a, b = self.pair(a_kw={"version": 2}, b_kw={"version": 2}, b_system=b_system)
                code, out, _ = self.main("--gold", self.gold, "--run", a, "--run", b)
                for text in ("official", "manifest version 3", "planner settings", "adv.jsonl", "agt.jsonl"):
                    self.assertIn(text, str(code))
                self.assertEqual(out, "")

    def test_v2_exploratory_comparison_stays_exploratory(self):
        a, b = self.pair(a_kw={"version": 2, "official": False}, b_kw={"version": 2, "official": False})
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertEqual(code, 0, err)
        self.assertIn("(exploratory)", out)
        self.assertNotIn("(official)", out)

    def test_standalone_historical_v2_and_v1_runs_are_scored(self):
        for version in (2, 1):
            with self.subTest(version=version):
                run = self.write(f"v{version}.jsonl", self.two_records(fingerprint="f" * 64))
                self.sidecar(run, version=version)
                code, out, err = self.main("--gold", self.gold, "--run", run)
                self.assertEqual(code, 0, err)
                self.assertIn("| Answer accuracy | 100.0% |", out)
                self.assertIn(f"manifest_version={version}", out)

    # --- records against their manifest: system, model, config -------------------------------
    def assert_load_refused(self, run, *texts):
        with self.assertRaises(SystemExit) as caught:
            score.load_run(run, score.load_gold(self.gold))
        for text in texts:
            self.assertIn(text, str(caught.exception.code))

    def test_records_contradicting_their_manifest_are_refused(self):
        agentic = dataclasses.asdict(experiment_config("agentic_rag"))
        cases = {"system": ({"system": "agentic_rag"}, "system"),
                 "model": ({"model": "other-model"}, "model"),
                 "config": ({"config": agentic}, "config"),
                 "config int vs bool": ({"config": dict(RECORD_CONFIG, max_repairs=False)}, "config"),
                 "config int vs float": ({"config": dict(RECORD_CONFIG, max_repairs=0.0)}, "config")}
        for name, (identity, text) in cases.items():
            with self.subTest(name):
                run = self.write(f"{name}.jsonl", self.two_records(fingerprint="f" * 64))
                self.sidecar(run, **identity)
                self.assert_load_refused(run, f"{name}.jsonl", text, "contradicts its manifest")

    def test_one_contradicting_record_is_enough(self):
        rows = [record(1, answer=money(208253201298), fingerprint="f" * 64),
                record(2, answer=ratio("0.2134"), fingerprint="f" * 64, model="other-model")]
        run = self.write("r1.jsonl", rows)
        self.sidecar(run, model="test-model")
        self.assert_load_refused(run, "record 2", "model")

    def test_v3_manifest_without_system_model_or_config_is_refused(self):
        for field_name in ("system", "model", "config"):
            with self.subTest(field_name):
                run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
                self.sidecar(run, **{field_name: None})
                self.assert_load_refused(run, "r1.jsonl.manifest.json", field_name)

    def test_historical_manifest_contradiction_is_refused_when_recorded(self):
        run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
        self.sidecar(run, version=2, system="agentic_rag")
        self.assert_load_refused(run, "system", "contradicts its manifest")
        self.sidecar(run, version=2, system="advanced_rag", model="test-model", config=RECORD_CONFIG)
        _, _, identity = score.load_run(run, score.load_gold(self.gold))
        self.assertEqual(identity.manifest_version, 2)

    def test_records_matching_their_manifest_are_scored_for_both_systems(self):
        for system in ("advanced_rag", "agentic_rag"):
            with self.subTest(system):
                config = dataclasses.asdict(experiment_config(system))
                run = self.write(f"{system}.jsonl", self.two_records(fingerprint="f" * 64, system=system, config=config))
                self.sidecar(run)
                code, out, err = self.main("--gold", self.gold, "--run", run)
                self.assertEqual(code, 0, err)
                self.assertIn("| Answer accuracy | 100.0% |", out)

    def test_scorer_enforces_the_planner_contract(self):
        for name, (value, valid) in planner_cases().items():
            with self.subTest(name):
                run = self.write("r1.jsonl", self.two_records(fingerprint="f" * 64))
                self.sidecar(run)
                manifest = json.loads(run.with_name(run.name + ".manifest.json").read_text(encoding="utf-8"))
                manifest["paraphrase"] = value
                self.write_manifest(run, manifest)
                if valid:
                    _, _, identity = score.load_run(run, score.load_gold(self.gold))
                    self.assertEqual(json.dumps(identity.paraphrase, sort_keys=True), json.dumps(value, sort_keys=True))
                else:
                    self.assert_load_refused(run, "r1.jsonl.manifest.json", "planner settings")

    def test_row_carries_tokens_by_stage(self):
        stages = {"QueryPlan": stage()}
        row = score.score_record(gold(1), record(1, answer=money(208253201298), tokens_by_stage=stages))
        self.assertEqual(row["tokens_by_stage"], stages)
        self.assertIsNone(score.score_record(gold(1), record(1, answer=money(1)))["tokens_by_stage"])

    def test_planner_tokens_and_stage_aggregates(self):
        rows = [summary_row(stage(calls=c, inp=i, out=1)) for c, i in ((1, 10), (2, 20), (1, 30))]
        s = score.summarize(rows)
        self.assertEqual(s["planner_input_tokens_mean"], 20)
        self.assertEqual(s["planner_input_tokens_p50"], score.percentile([10, 20, 30], 50))
        self.assertEqual(s["planner_input_tokens_p95"], score.percentile([10, 20, 30], 95))
        plan = s["stages"]["QueryPlan"]
        self.assertEqual((plan["calls"], plan["input_tokens"], plan["output_tokens"]), (4, 60, 3))
        self.assertEqual(plan["input_tokens_per_question"], 20)

    def test_incomplete_stage_is_not_counted(self):
        s = score.summarize([summary_row(stage(inp=10)), summary_row(stage(inp=99, complete=False))])
        self.assertEqual(s["planner_input_tokens_mean"], 10)
        self.assertEqual(s["stages"]["QueryPlan"]["input_tokens"], 10)

    def test_no_per_call_percentile_keys(self):
        s = score.summarize([summary_row(stage())])
        keys = [*s, *(k for v in s["stages"].values() for k in v)]
        self.assertFalse([k for k in keys if "per_call" in k])

    def test_legacy_rows_have_no_stage_tokens(self):
        s = score.summarize([summary_row(), summary_row()])
        self.assertIsNone(s["planner_input_tokens_mean"])
        self.assertEqual(s["stages"], {})


if __name__ == "__main__":
    unittest.main()
