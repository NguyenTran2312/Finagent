import json
import unittest
from pathlib import Path

import re

from src.calculation.metric_tree import MetricTree, TEMPLATES
from src.query_paraphrase import prompts
from src.semantic import default_layer

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def derived_formulas(tree: MetricTree) -> dict:
    # MetricTree has no public iterator over derived nodes.
    return {d.id: [f.text for f in d.formulas] for d in sorted(tree._derived.values(), key=lambda d: d.id)}


def leaf_definitions(tree: MetricTree) -> list:
    rows = [[d.id, d.template, list(d.codes), d.statement_kind, d.period_kind, d.source,
             d.dimension, d.parent] for t in TEMPLATES for d in tree.leaves(t)]
    return sorted(rows, key=lambda r: (r[1], r[0]))


class SemanticGuardTests(unittest.TestCase):
    """Pin formulas and leaf definitions against the branch base (aa6e6fd)."""

    def test_derived_formulas_unchanged(self):
        expected = json.loads((FIXTURES / "derived_formulas_snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(derived_formulas(MetricTree.load()), expected)

    def test_leaf_codes_and_dimensions_unchanged(self):
        expected = json.loads((FIXTURES / "leaf_definitions_snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(leaf_definitions(MetricTree.load()), expected)

    def test_prompt_template_has_no_metric_id(self):
        for metric_id in default_layer().metric_ids():
            self.assertIsNone(re.search(rf"(?<![A-Za-z0-9_]){re.escape(metric_id)}(?![A-Za-z0-9_])",
                                        prompts._INSTRUCTIONS), metric_id)


if __name__ == "__main__":
    unittest.main()
