import typing
import unittest

from src.agent.metrics import MetricChoice, MetricChoices, MetricMapping, map_metrics
from src.semantic import SemanticLayer
from src.extraction.templates import TickerTemplates
from src.query_paraphrase.schemas import QueryPlan
from tests.agent_fixtures import ScriptedLlm
from tests.test_query_validation import plan, sq

TEMPLATES = TickerTemplates({"VJC": "corporate", "ACB": "bank"})


class FailLlm:
    def __call__(self, prompt, schema):
        raise AssertionError("LLM must not be called")


def make_plan(*subqueries):
    return QueryPlan.model_validate(plan("câu hỏi", *subqueries))


class MetricMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = SemanticLayer.load(templates=TEMPLATES)
        cls.tree = cls.layer.tree

    def run_map(self, p, llm):
        return map_metrics(p, self.layer, llm)

    def test_former_catalog_targets_resolve_by_id(self):
        for target in ("net_revenue", "profit_before_tax", "profit_after_tax",
                       "profit_after_tax_parent_share"):
            self.assertEqual(self.layer.resolve_id(target, "corporate").status, "matched", target)

    def test_catalog_metric_maps_without_llm(self):
        llm = ScriptedLlm()
        mappings, tree = self.run_map(make_plan(sq(ticker="VJC", year=2023, metric="net_revenue")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", "net_revenue", "catalog"),))
        self.assertIs(tree, self.tree)
        self.assertEqual(llm.prompts, [])

    def test_metric_text_alias_maps_without_llm(self):
        llm = ScriptedLlm()
        mappings, _ = self.run_map(
            make_plan(sq(ticker="VJC", year=2023, metric_text="chi phí lãi vay")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", "interest_expense", "alias"),))

    def test_unresolved_texts_use_one_llm_call(self):
        llm = ScriptedLlm(MetricChoices(choices=[
            MetricChoice(subquery_id="q1", node_id="gross_margin"),
            MetricChoice(subquery_id="q2", node_id="total_assets")]))
        p = make_plan(sq("q1", ticker="VJC", year=2023, metric_text="zzz một"),
                      sq("q2", ticker="VJC", year=2023, metric_text="zzz hai"))
        mappings, _ = self.run_map(p, llm)
        self.assertEqual(mappings, (MetricMapping("q1", "gross_margin", "llm"),
                                    MetricMapping("q2", "total_assets", "llm")))
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn("gross_margin", llm.prompts[0])

    def test_prompt_requires_exact_line_item_match(self):
        llm = ScriptedLlm(MetricChoices(choices=[MetricChoice(subquery_id="q1")]))
        p = make_plan(sq("q1", ticker="VJC", year=2023, metric_text="Lãi tiền gửi"))
        mappings, _ = self.run_map(p, llm)
        self.assertEqual(mappings, (MetricMapping("q1", None, "unmapped"),))
        self.assertIn("đúng cùng một khoản mục", llm.prompts[0])
        self.assertIn("Lãi tiền gửi", llm.prompts[0])
        self.assertIn("trả null", llm.prompts[0])

    def test_llm_node_must_apply_to_template(self):
        llm = ScriptedLlm(MetricChoices(choices=[MetricChoice(subquery_id="q1", node_id="loan_to_deposit")]))
        mappings, _ = self.run_map(make_plan(sq(ticker="VJC", year=2023, metric_text="zzz")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", None, "unmapped"),))

    def test_missing_choice_is_unmapped(self):
        llm = ScriptedLlm(MetricChoices(choices=[]))
        mappings, _ = self.run_map(make_plan(sq(ticker="VJC", year=2023, metric_text="zzz")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", None, "unmapped"),))

    def test_bank_template_used_for_bank_ticker(self):
        llm = ScriptedLlm(MetricChoices(choices=[MetricChoice(subquery_id="q1", node_id="loan_to_deposit")]))
        mappings, _ = self.run_map(make_plan(sq(ticker="ACB", year=2023, metric_text="zzz")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", "loan_to_deposit", "llm"),))

    def test_plan_id_maps_by_catalog(self):
        mappings, _ = self.run_map(make_plan(sq(ticker="VJC", year=2023, metric="net_revenue")), FailLlm())
        self.assertEqual(mappings, (MetricMapping("q1", "net_revenue", "catalog"),))

    def test_metric_text_maps_by_alias(self):
        mappings, _ = self.run_map(
            make_plan(sq(ticker="VJC", year=2023, metric=None, metric_text="doanh thu")), FailLlm())
        self.assertEqual(mappings, (MetricMapping("q1", "net_revenue", "alias"),))

    def test_f11_bank_inventory_is_inapplicable(self):
        mappings, _ = self.run_map(
            make_plan(sq(ticker="ACB", year=2023, metric_text="hàng tồn kho")), FailLlm())
        self.assertEqual(mappings, (MetricMapping("q1", None, "inapplicable"),))

    def test_f11_bank_parent_share_is_inapplicable(self):
        mappings, _ = self.run_map(make_plan(sq(
            ticker="ACB", year=2023, metric_text="lợi nhuận sau thuế thuộc cổ đông công ty mẹ")), FailLlm())
        self.assertEqual(mappings, (MetricMapping("q1", None, "inapplicable"),))

    def test_f11_inapplicable_id_not_rescued_by_text(self):
        mappings, _ = self.run_map(make_plan(sq(
            ticker="ACB", year=2023, metric="inventories", metric_text="lợi nhuận sau thuế")), FailLlm())
        self.assertEqual(mappings, (MetricMapping("q1", None, "inapplicable"),))

    def test_unrecognized_reaches_llm(self):
        llm = ScriptedLlm(MetricChoices(choices=[MetricChoice(subquery_id="q1", node_id="total_assets")]))
        mappings, _ = self.run_map(
            make_plan(sq(ticker="VJC", year=2023, metric_text="chỉ tiêu lạ")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", "total_assets", "llm"),))
        self.assertEqual(len(llm.prompts), 1)
        llm = ScriptedLlm(MetricChoices(choices=[MetricChoice(subquery_id="q1", node_id="not_a_node")]))
        mappings, _ = self.run_map(
            make_plan(sq(ticker="VJC", year=2023, metric_text="chỉ tiêu lạ")), llm)
        self.assertEqual(mappings, (MetricMapping("q1", None, "unmapped"),))

    def test_f8_no_proposal_and_tree_unchanged(self):
        how = typing.get_args(MetricMapping.__dataclass_fields__["how"].type) or             typing.get_args(typing.get_type_hints(MetricMapping)["how"])
        self.assertNotIn("proposal", how)
        self.assertIn("inapplicable", how)
        self.assertNotIn("proposal", MetricChoice.model_fields)
        _, tree = self.run_map(make_plan(sq(ticker="VJC", year=2023, metric="net_revenue")), FailLlm())
        self.assertIs(tree, self.layer.tree)


if __name__ == "__main__":
    unittest.main()
