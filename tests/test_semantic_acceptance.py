"""T1 acceptance: a metric added through YAML only reaches planner, validator, mapping, calculation."""
import re
import shutil
import subprocess
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from src.agent.metrics import MetricMapping, map_metrics
from src.calculation.facts import FactSet
from src.calculation.sandbox import ExecutionResult, run as sandbox_run
from src.calculation.units import Dimension
from src.extraction.templates import TickerTemplates
from src.preprocess.cleaner import fold_text
from src.query_paraphrase import build_paraphrase_prompt, validate_plan
from src.query_paraphrase.prompts import vocabulary_block
from src.query_paraphrase.schemas import QueryPlan
from src.semantic import SemanticLayer
from tests.test_calculation_helpers import context, fact
from tests.test_query_validation import REGISTRY, SETTINGS, plan, sq

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Hệ số vốn chủ sở hữu trên tổng tài sản"
ALIAS = "tỷ lệ vốn chủ sở hữu trên tổng tài sản"
SCOPED_ALIAS = "tỷ lệ vốn chủ sở hữu trên tổng tài sản hợp nhất"
NEW_METRIC = f"""
- id: equity_to_assets
  label_vi: {LABEL}
  aliases: [{ALIAS}]
  templates: [corporate]
  dimension: ratio
  formulas:
    - owners_equity / total_assets
"""
SCOPED_SUFFIX = f"  scope_aliases:\n    consolidated: [{SCOPED_ALIAS}]\n"
TEMPLATES = TickerTemplates({"VJC": "corporate", "ACB": "bank"})
CODE = "def solution():\n    return answer(metric('equity_to_assets', 'VJC', 2023), 'times')"


class FailLlm:
    def __call__(self, prompt, schema):
        raise AssertionError("LLM must not be called")


def _copy_config(tmp: Path, extra: str) -> SemanticLayer:
    shutil.copytree(ROOT / "config" / "metrics", tmp / "metrics")
    shutil.copytree(ROOT / "config" / "semantic", tmp / "semantic")
    with open(tmp / "metrics" / "derived.yaml", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(extra)
    return SemanticLayer.load(metrics_dir=tmp / "metrics", semantic_dir=tmp / "semantic",
                              templates=TEMPLATES)


def _validate(layer, raw, question):
    return validate_plan(raw, question, None, registry=REGISTRY, settings=SETTINGS, semantic=layer)


def _question_plan(text, metric_text, *, operation="lookup", scope=None, metric="equity_to_assets",
                   question=None):
    question = question or f"{text} của VJC năm 2023?"
    raw = plan(question, sq(ticker="VJC", year=2023, metric=metric, metric_text=metric_text,
                            scope=scope, question=question, search=question.rstrip("?")),
               operation=operation)
    return question, raw


class AddMetricThroughYamlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.layer = _copy_config(Path(cls._dir.name) / "plain", NEW_METRIC)
        cls.baseline = SemanticLayer.load(templates=TEMPLATES)
        cls.unmodified = _copy_config(Path(cls._dir.name) / "unmodified", "")

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_prompt_lists_new_metric(self):
        prompt = build_paraphrase_prompt("q", [], settings=SETTINGS, semantic=self.layer)
        self.assertIn("- equity_to_assets [corporate]:", prompt)
        self.assertIn(LABEL, prompt)
        self.assertIn(ALIAS, prompt)
        self.assertIn(f"- equity_to_assets [corporate]: {LABEL}; {ALIAS}", prompt.splitlines())

    def test_validator_accepts_alias_and_label_rejects_neither(self):
        question, raw = _question_plan(
            "Tỷ lệ vốn chủ sở hữu trên tổng tài sản", ALIAS, operation="calculate",
            question="Tỷ lệ vốn chủ sở hữu trên tổng tài sản của VJC năm 2023 là bao nhiêu?")
        result = _validate(self.layer, raw, question)
        self.assertEqual(result.status, "valid", result.issues)
        question, raw = _question_plan(LABEL, LABEL)
        result = _validate(self.layer, raw, question)
        self.assertEqual(result.status, "valid", result.issues)
        question = "Doanh thu thuần của VJC năm 2023?"
        raw = plan(question, sq(ticker="VJC", year=2023, metric="equity_to_assets",
                                question=question, search=question.rstrip("?")))
        result = _validate(self.layer, raw, question)
        self.assertNotEqual(result.status, "valid")
        self.assertTrue({i.code for i in result.issues} & {"missing_metric", "metric_mismatch"},
                        result.issues)

    def test_map_metrics_by_id_alias_label_without_llm(self):
        for kwargs, how in (({"metric": "equity_to_assets"}, "catalog"),
                            ({"metric_text": ALIAS}, "alias"),
                            ({"metric_text": LABEL}, "alias")):
            with self.subTest(kwargs=kwargs):
                parsed = QueryPlan.model_validate(
                    plan("câu hỏi", sq(ticker="VJC", year=2023, **kwargs)))
                mappings, _ = map_metrics(parsed, self.layer, FailLlm())
                self.assertEqual(mappings, (MetricMapping("q1", "equity_to_assets", how),))

    def test_calculation_from_synthetic_facts(self):
        leaves = self.layer.tree.required_leaves("equity_to_assets", "corporate", 2023)
        names = {request.metric_id for group in leaves for request in group}
        self.assertTrue({"owners_equity", "total_assets"} <= names, names)
        facts = FactSet([fact("owners_equity", 40, period="closing"),
                         fact("total_assets", 100, period="closing")])
        result = sandbox_run(CODE, self.layer.tree, facts, context())
        self.assertIsInstance(result, ExecutionResult, result)
        self.assertEqual(result.answer.kind, "quantity")
        self.assertEqual(result.answer.unit, "times")
        self.assertEqual(result.answer.value.value, Decimal("0.4"))
        self.assertEqual(result.answer.value.dimension, Dimension.RATIO)

    def test_shown_terms_equal_recognized_terms(self):
        shown = set()
        for line in vocabulary_block(self.layer).splitlines():
            head, _, rest = line.partition(": ")
            metric_id = head.split()[1]
            terms = []
            for part in rest.split(" — ")[0].split("; "):
                for piece in part.split(" / "):
                    terms += re.split(r", (?![^()]*\))", piece)
            for term in terms:
                scoped = term.endswith(")") and " (scope: " in term
                text = term.split(" (scope: ")[0] if scoped else term
                self.assertEqual(self.layer.find_metrics(text), {metric_id}, (metric_id, text))
                shown.add(fold_text(text))
        self.assertEqual(shown, set(self.layer._terms))
        self.assertIn(fold_text(ALIAS), shown)

    def test_fingerprint_differs_from_unmodified_copy(self):
        self.assertNotEqual(self.layer.fingerprint, self.baseline.fingerprint)
        self.assertEqual(self.unmodified.fingerprint, self.baseline.fingerprint)
        self.assertNotEqual(self.layer.fingerprint, self.unmodified.fingerprint)


class ScopedAliasThroughYamlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.layer = _copy_config(Path(cls._dir.name) / "scoped", NEW_METRIC + SCOPED_SUFFIX)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_prompt_shows_scope(self):
        prompt = build_paraphrase_prompt("q", [], settings=SETTINGS, semantic=self.layer)
        self.assertIn(f"{SCOPED_ALIAS} (scope: consolidated)", prompt)

    def test_validator_requires_the_implied_scope(self):
        text = "Tỷ lệ vốn chủ sở hữu trên tổng tài sản hợp nhất"
        question, raw = _question_plan(text, SCOPED_ALIAS, operation="calculate")
        result = _validate(self.layer, raw, question)
        self.assertNotEqual(result.status, "valid")
        self.assertIn("missing_scope", {i.code for i in result.issues})
        question, raw = _question_plan(text, SCOPED_ALIAS, operation="calculate",
                                       scope="consolidated")
        result = _validate(self.layer, raw, question)
        self.assertEqual(result.status, "valid", result.issues)


class NoSourceFileChangedTest(unittest.TestCase):
    def test_no_python_or_prompt_file_changed(self):
        try:
            done = subprocess.run(
                ["git", "status", "--porcelain", "--", "src", "config/metrics", "config/semantic"],
                cwd=ROOT, capture_output=True, text=True, check=False)
        except OSError:
            self.skipTest("git is unavailable")
        if done.returncode != 0:
            self.skipTest("git status failed: " + done.stderr.strip())
        self.assertEqual(done.stdout, "")


if __name__ == "__main__":
    unittest.main()
