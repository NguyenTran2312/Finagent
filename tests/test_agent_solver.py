import unittest
from decimal import Decimal as D

from src.agent.gather import Gatherer
from src.agent.llm import LlmMalformedOutput, LlmUnavailable
from src.agent.metrics import MetricMapping
from src.agent.solver import (
    CLAIM_UNITS,
    MALFORMED_DRAFT,
    Attempt,
    NeedModel,
    SolutionDraft,
    build_context,
    claimed_answer,
    data_failure_fields,
    declared_needs,
    draft_solution,
    execute,
    precheck,
    solve,
)
from src.agent.types import AgentConfig, DataNeed
from src.calculation import MONEY_SCALES, Answer, Dimension, Quantity, display_unit, to_display
from src.calculation.facts import FactSet
from src.extraction.extractor import LeafExtractor
from src.query_paraphrase.schemas import QueryPlan
from tests.agent_fixtures import ScriptedLlm
from tests.extraction_fixtures import record
from tests.test_extraction_extractor import default_store, doc, is_rows, is_table, store_of, templates, tree
from tests.test_query_validation import plan, sq

QUESTION = "Chi phí lãi vay của VJC năm 2023 là bao nhiêu tỷ đồng?"
PLAN = QueryPlan.model_validate(
    plan(QUESTION, sq(ticker="VJC", year=2023, metric_text="chi phí lãi vay")))
MAPPINGS = (MetricMapping("q1", "interest_expense", "alias"),)
INTEREST = NeedModel(node_id="interest_expense", ticker="VJC", year=2023)
GOOD_CODE = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
UNDECLARED = "code used data not declared in needs"


def draft(code=GOOD_CODE, value="-1950.25", unit="ty", needs=(INTEREST,)):
    return SolutionDraft(code=code, claimed_value=value, claimed_unit=unit, needs=list(needs))


def make_gatherer(store=None):
    store = store if store is not None else default_store()
    factory = lambda loc: LeafExtractor(store, tree, templates, fallback=loc)
    return Gatherer(tree, templates, factory, None, 6, "consolidated")


def gross_profit_store(reported=True):
    """VJC 2023 income statement without cost of goods sold (code 11); gross profit (20) optional."""
    rows = is_rows(2023)
    if reported:
        rows.append(["20", "Lợi nhuận gộp về bán hàng và cung cấp dịch vụ", "", "1.000", "900"])
    return store_of((doc("VJC23C", 2023), [is_table("VJC23C", rows)]))


class ClaimedAnswerTest(unittest.TestCase):
    def test_claimed_answer_round_trips_every_quantity_unit(self):
        units = [*MONEY_SCALES, "percent", "percentage_points", "times", "days", "money_per_share"]
        for unit in units:
            for value in ("12.5", "-1950.25", "0"):
                with self.subTest(unit=unit, value=value):
                    claimed = claimed_answer(draft(value=value, unit=unit))
                    self.assertEqual((claimed.kind, claimed.unit), ("quantity", unit))
                    self.assertEqual(to_display(claimed.value, display_unit(unit)), D(value))

    def test_claimed_answer_dimensions(self):
        self.assertEqual(claimed_answer(draft(value="2", unit="ty")).value,
                         Quantity(D("2000000000"), Dimension.MONEY))
        self.assertEqual(claimed_answer(draft(value="12.5", unit="percent")).value,
                         Quantity(D("0.125"), Dimension.RATIO))
        self.assertEqual(claimed_answer(draft(value="3", unit="days")).value.dimension, Dimension.DAYS)

    def test_claimed_answer_other_kinds(self):
        self.assertEqual(claimed_answer(draft(value="2023", unit="year")), Answer("year", 2023, "year"))
        self.assertEqual(claimed_answer(draft(value="3", unit="count")), Answer("count", 3, "count"))
        self.assertEqual(claimed_answer(draft(value="VJC", unit="ticker")), Answer("ticker", "VJC", "ticker"))
        self.assertEqual(claimed_answer(draft(value="true", unit="boolean")), Answer("boolean", True, "boolean"))
        self.assertEqual(claimed_answer(draft(value="False", unit="boolean")), Answer("boolean", False, "boolean"))

    def test_every_listed_claim_unit_parses(self):
        for unit in CLAIM_UNITS:
            value = "VJC" if unit == "ticker" else "true" if unit == "boolean" else "3"
            with self.subTest(unit=unit):
                self.assertIsNotNone(claimed_answer(draft(value=value, unit=unit)))

    def test_claimed_answer_unparseable_is_none(self):
        for value, unit in (("khoảng 2 tỷ", "ty"), ("NaN", "ty"), ("2", "parsecs"), ("2023.5", "year"),
                            ("maybe", "boolean"), ("", "ticker")):
            with self.subTest(value=value, unit=unit):
                self.assertIsNone(claimed_answer(draft(value=value, unit=unit)))


class BuildContextTest(unittest.TestCase):
    def test_context_from_question_and_mappings(self):
        mappings = (*MAPPINGS, MetricMapping("q2", None, "unmapped"))
        context = build_context(QUESTION, mappings, templates, "separate")
        self.assertEqual(context.default_scope, "separate")
        self.assertEqual(dict(context.ticker_templates), {"VJC": "corporate", "ACB": "bank"})
        self.assertEqual(context.question_literals, frozenset({D(2023)}))
        self.assertEqual((context.requested_unit, context.requested_kind), ("ty", "quantity"))
        self.assertEqual(context.named_metrics, frozenset({"interest_expense"}))


class SolveTest(unittest.TestCase):
    def setUp(self):
        self.gatherer = make_gatherer()
        self.context = build_context(QUESTION, MAPPINGS, templates, "consolidated")
        self.seen = []

    def run_solve(self, *drafts, config=AgentConfig()):
        self.llm = ScriptedLlm(*drafts)
        return solve(QUESTION, PLAN, MAPPINGS, self.gatherer, tree, self.context, self.llm, config,
                     self.seen.append)

    def pregather(self):
        self.gatherer.gather([DataNeed("interest_expense", "VJC", 2023)])

    def test_good_draft_passes_first_attempt(self):
        self.pregather()
        result = self.run_solve(draft())
        self.assertEqual(result.status, "passed")
        self.assertEqual(result.result.answer.value, Quantity(D("-1950254195864"), Dimension.MONEY))
        (attempt,) = result.attempts
        self.assertEqual((attempt.number, attempt.outcome, attempt.problems, attempt.gathered),
                         (1, "passed", (), ()))
        self.assertEqual(attempt.needs, (DataNeed("interest_expense", "VJC", 2023),))
        self.assertEqual(result.failed, ())
        self.assertEqual(self.seen, list(result.attempts))
        prompt = self.llm.prompts[0]
        self.assertIn(QUESTION, prompt)
        self.assertIn("q1 → interest_expense", prompt)
        self.assertIn("interest_expense VJC 2023 consolidated = -1950254195864", prompt)
        self.assertIn("Read one reported line item", prompt)  # fact() docstring
        self.assertIn("No attribute access at all", prompt)  # code constraints

    def test_bad_then_good_draft(self):
        self.pregather()
        bad = 'def solution():\n    import os\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
        result = self.run_solve(draft(code=bad), draft())
        self.assertEqual(result.status, "passed")
        self.assertEqual([a.outcome for a in result.attempts], ["repair", "passed"])
        self.assertTrue(any("import is forbidden" in p for p in result.attempts[0].problems))
        self.assertIn("import is forbidden", self.llm.prompts[1])
        self.assertIn("import os", self.llm.prompts[1])
        self.assertNotIn("import is forbidden", self.llm.prompts[0])
        self.assertEqual(self.seen, list(result.attempts))

    def test_gate_errors_every_attempt_fail(self):
        self.pregather()
        result = self.run_solve(*(draft(value="5") for _ in range(4)))
        self.assertEqual(result.status, "gates_failed")
        self.assertIsNone(result.result)
        self.assertEqual(len(result.attempts), 4)
        self.assertEqual({a.outcome for a in result.attempts}, {"repair"})
        self.assertTrue(any(p.startswith("agreement") for p in result.attempts[-1].problems))
        self.assertEqual(result.failed, ())
        self.assertEqual(len(self.llm.prompts), 4)

    def test_new_need_gathers_before_running(self):
        self.assertEqual(len(self.gatherer.facts), 0)
        result = self.run_solve(draft())
        self.assertEqual(result.status, "passed")
        (attempt,) = result.attempts
        self.assertEqual([(l.leaf_id, l.outcome) for l in attempt.gathered], [("interest_expense", "Found")])
        self.assertEqual(attempt.outcome, "passed")
        self.assertEqual(len(self.gatherer.facts), 1)

    def test_failed_declared_need_is_facts_missing(self):
        code = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2030), "ty")\n'
        need = NeedModel(node_id="interest_expense", ticker="VJC", year=2030)
        result = self.run_solve(draft(code=code, needs=[need]))
        self.assertEqual(result.status, "facts_missing")
        self.assertIsNone(result.result)
        (attempt,) = result.attempts
        self.assertEqual(attempt.outcome, "facts_missing")
        self.assertEqual([(l.leaf_id, l.year, l.outcome) for l in result.failed],
                         [("interest_expense", 2030, "ReportMissing")])
        self.assertEqual(self.seen, [attempt])

    def test_undeclared_data_is_repair(self):
        self.pregather()
        code = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2022), "ty")\n'
        result = self.run_solve(draft(code=code, needs=[]), draft())
        self.assertEqual(result.status, "passed")
        self.assertEqual(result.attempts[0].problems, (UNDECLARED,))
        self.assertEqual(result.attempts[0].gathered, ())
        self.assertIn(UNDECLARED, self.llm.prompts[1])

    def test_unknown_node_in_needs_is_repair_without_running(self):
        self.pregather()
        unknown = NeedModel(node_id="no_such_node", ticker="VJC", year=2023)
        result = self.run_solve(draft(needs=[INTEREST, unknown]), draft())
        self.assertEqual(result.status, "passed")
        first = result.attempts[0]
        # The code would pass if it ran; the repair proves it was not run.
        self.assertEqual((first.outcome, first.problems, first.gathered),
                         ("repair", ("unknown node id: no_such_node",), ()))
        self.assertIn("unknown node id: no_such_node", self.llm.prompts[1])

    def test_unparseable_claim_is_repair(self):
        self.pregather()
        result = self.run_solve(draft(unit="tỷ"), draft())
        self.assertEqual(result.status, "passed")
        self.assertEqual([a.outcome for a in result.attempts], ["repair", "passed"])
        (problem,) = result.attempts[0].problems
        self.assertTrue(problem.startswith("claim does not parse: -1950.25 tỷ"))
        self.assertIn("claim does not parse", self.llm.prompts[1])
        self.assertIn("nghin_ty", self.llm.prompts[1])  # the allowed units are listed

    def test_unparseable_claim_never_passes(self):
        self.pregather()
        result = self.run_solve(draft(value="~1950"), config=AgentConfig(max_repairs=0))
        self.assertEqual(result.status, "gates_failed")
        self.assertIsNone(result.result)

    def test_failed_alternative_of_satisfied_need_is_not_facts_missing(self):
        # gross_profit = gross_profit_reported | net_revenue - cost_of_goods_sold: the first
        # alternative is complete, so the NotFound COGS leaf is over-fetch, not a missing fact.
        self.gatherer = make_gatherer(gross_profit_store())
        gross = NeedModel(node_id="gross_profit", ticker="VJC", year=2023)
        result = self.run_solve(draft(needs=[gross]), draft())
        self.assertEqual(result.status, "passed")
        first = result.attempts[0]
        self.assertIn(("cost_of_goods_sold", "NotFound"), [(l.leaf_id, l.outcome) for l in first.gathered])
        self.assertEqual((first.outcome, first.problems), ("repair", (UNDECLARED,)))
        self.assertEqual(result.failed, ())

    def test_need_without_complete_alternative_is_facts_missing(self):
        self.gatherer = make_gatherer(gross_profit_store(reported=False))
        gross = NeedModel(node_id="gross_profit", ticker="VJC", year=2023)
        result = self.run_solve(draft(needs=[gross]))
        self.assertEqual(result.status, "facts_missing")
        self.assertEqual(sorted(l.leaf_id for l in result.failed),
                         ["cost_of_goods_sold", "gross_profit_reported"])

    def test_malformed_draft_is_repair(self):
        self.pregather()
        result = self.run_solve(LlmMalformedOutput("ValidationError"), draft())
        self.assertEqual(result.status, "passed")
        first = result.attempts[0]
        self.assertEqual((first.number, first.outcome, first.problems, first.code, first.needs),
                         (1, "repair", (MALFORMED_DRAFT,), "", ()))
        self.assertEqual(self.seen, list(result.attempts))
        self.assertIn(MALFORMED_DRAFT, self.llm.prompts[1])

    def test_malformed_drafts_consume_attempts(self):
        result = self.run_solve(*(LlmMalformedOutput("MalformedOutput") for _ in range(2)),
                                config=AgentConfig(max_repairs=1))
        self.assertEqual(result.status, "gates_failed")
        self.assertEqual([a.problems for a in result.attempts], [(MALFORMED_DRAFT,)] * 2)

    def test_unavailable_llm_still_propagates(self):
        with self.assertRaises(LlmUnavailable):
            self.run_solve(LlmUnavailable("TimeoutError"))

    def test_exhausted_gather_rounds_runs_without_gathering(self):
        config = AgentConfig(max_repairs=0, max_gather_rounds=0)
        result = self.run_solve(draft(), config=config)
        self.assertEqual(result.status, "gates_failed")
        (attempt,) = result.attempts
        self.assertEqual((attempt.gathered, attempt.problems), ((), (UNDECLARED,)))
        self.assertEqual(attempt.ungathered, (DataNeed("interest_expense", "VJC", 2023),))
        self.assertEqual(self.gatherer.log, ())

    def test_undeclared_data_is_not_ungathered(self):
        self.pregather()
        code = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2022), "ty")\n'
        result = self.run_solve(draft(code=code), config=AgentConfig(max_repairs=0, max_gather_rounds=0))
        (attempt,) = result.attempts
        self.assertEqual((attempt.problems, attempt.ungathered), ((UNDECLARED,), ()))



# --- S1: step functions (solve() composes them; its tests above are the behavioural proof) -------
ROE_QUESTION = "ROA của VJC năm 2023 là bao nhiêu phần trăm?"
ROE_CODE = 'def solution():\n    return answer(metric("roe", "VJC", 2023), "percent")\n'


def roe_gatherer():
    income = is_rows(2023) + [["60", "Lợi nhuận sau thuế thu nhập doanh nghiệp", "", "1.000.000.000",
                               "900.000.000"]]
    balance = [["Mã số", "", "Thuyết minh", "31.12.2023 VND", "31.12.2022 VND"],
               ["400", "Vốn chủ sở hữu", "", "12.000.000.000", "8.000.000.000"]]
    store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", income),
                                            record("VJC23C", 2, 14, balance, kind="balance_sheet")]))
    gatherer = make_gatherer(store)
    gatherer.gather([DataNeed("roe", "VJC", 2023)])
    return gatherer


class StepFunctionTest(unittest.TestCase):
    def setUp(self):
        self.context = build_context(QUESTION, MAPPINGS, templates, "consolidated")

    def pregathered(self):
        gatherer = make_gatherer()
        gatherer.gather([DataNeed("interest_expense", "VJC", 2023)])
        return gatherer

    def test_draft_solution_returns_the_draft_of_one_call(self):
        llm = ScriptedLlm(draft())
        self.assertEqual(draft_solution(QUESTION, PLAN, MAPPINGS, tree, FactSet(()), self.context, llm, None),
                         draft())
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn("(none yet)", llm.prompts[0])
        self.assertNotIn("Problems found:", llm.prompts[0])

    def test_draft_solution_returns_none_on_malformed_output(self):
        llm = ScriptedLlm(LlmMalformedOutput("x"))
        self.assertIsNone(draft_solution(QUESTION, PLAN, MAPPINGS, tree, FactSet(()), self.context, llm, None))
        self.assertEqual(len(llm.prompts), 1)

    def test_draft_solution_shows_the_last_attempt(self):
        last = Attempt(1, "def solution():\n    pass\n", (), (), ("agreement: x",), "repair")
        llm = ScriptedLlm(draft())
        draft_solution(QUESTION, PLAN, MAPPINGS, tree, self.pregathered().facts, self.context, llm, last)
        self.assertIn("Problems found:\n- agreement: x", llm.prompts[0])
        self.assertIn("interest_expense VJC 2023 consolidated = -1950254195864", llm.prompts[0])

    def test_draft_solution_propagates_unavailable(self):
        with self.assertRaises(LlmUnavailable):
            draft_solution(QUESTION, PLAN, MAPPINGS, tree, FactSet(()), self.context,
                           ScriptedLlm(LlmUnavailable("TimeoutError")), None)

    def test_declared_needs(self):
        scoped = NeedModel(node_id="roe", ticker="vjc", year=2023, scope="separate", helper="metric")
        self.assertEqual(declared_needs(draft(needs=(INTEREST, scoped))),
                         (DataNeed("interest_expense", "VJC", 2023, None, "metric"),
                          DataNeed("roe", "vjc", 2023, "separate", "metric")))

    def test_precheck_blocks_unknown_nodes_before_any_gather(self):
        bad = NeedModel(node_id="nope", ticker="VJC", year=2023)
        claimed, claim_problems, blocking = precheck(draft(needs=(bad, bad, INTEREST)), tree)
        self.assertEqual(blocking[0], "unknown node id: nope")
        self.assertEqual((claim_problems, blocking), ((), ("unknown node id: nope",)))
        self.assertIsNotNone(claimed)
        claimed, claim_problems, blocking = precheck(draft(value="x", needs=(bad,)), tree)
        self.assertIsNone(claimed)
        self.assertEqual(blocking, ("unknown node id: nope", *claim_problems))
        self.assertTrue(claim_problems[0].startswith("claim does not parse: x ty"))

    def test_precheck_does_not_block_on_a_bad_claim_alone(self):
        claimed, claim_problems, blocking = precheck(draft(value="x"), tree)
        self.assertEqual((claimed, blocking, len(claim_problems)), (None, (), 1))

    def test_execute_reads_only_the_given_facts(self):
        claimed = claimed_answer(draft())
        run = execute(draft(), claimed, (), tree, FactSet(()), self.context)
        self.assertEqual((run.kind, run.problems), ("data_failure", ()))
        self.assertEqual((run.result, run.gate_codes, run.metrics_used), (None, (), ()))

    def test_execute_passes_over_the_given_facts(self):
        claimed = claimed_answer(draft())
        run = execute(draft(), claimed, (), tree, self.pregathered().facts, self.context)
        self.assertEqual((run.kind, run.problems, run.gate_codes), ("passed", (), ()))
        self.assertEqual(run.result.answer.value, Quantity(D("-1950254195864"), Dimension.MONEY))

    def test_execute_failure_keeps_rejections_then_claim_problems(self):
        bad = 'def solution():\n    import os\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
        run = execute(draft(code=bad), None, ("claim problem",), tree, self.pregathered().facts, self.context)
        self.assertEqual(run.kind, "failure")
        self.assertTrue(any("import is forbidden" in p for p in run.problems))
        self.assertEqual(run.problems[-1], "claim problem")
        self.assertIsNone(run.result)

    def test_execute_never_gates_without_a_claim(self):
        run = execute(draft(), None, ("claim problem",), tree, self.pregathered().facts, self.context)
        self.assertEqual((run.kind, run.problems, run.result, run.gate_codes), ("no_claim", ("claim problem",), None, ()))

    def test_gate_failure_keeps_codes_and_metrics_used(self):
        context = build_context(ROE_QUESTION, (MetricMapping("q1", "roa", "alias"),), templates, "consolidated")
        roe = draft(code=ROE_CODE, value="10", unit="percent", needs=(NeedModel(node_id="roe", ticker="VJC", year=2023),))
        run = execute(roe, claimed_answer(roe), (), tree, roe_gatherer().facts, context)
        self.assertEqual(run.kind, "gates_failed")
        self.assertEqual(run.gate_codes, ("formula",))
        self.assertIn("roe", run.metrics_used)
        self.assertTrue(run.problems[0].startswith("formula: "))
        self.assertIsNone(run.result)

    def test_data_failure_fields_for_a_failed_declared_need(self):
        gatherer = make_gatherer(store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))])))
        needs = (DataNeed("interest_expense", "VJC", 2023),)
        gatherer.gather(needs)
        failed, problems, ungathered = data_failure_fields(needs, gatherer, ("claim problem",))
        self.assertEqual([(l.leaf_id, l.outcome) for l in failed], [("interest_expense", "NotFound")])
        self.assertEqual((problems, ungathered), ((), ()))

    def test_data_failure_fields_for_undeclared_data(self):
        gatherer = self.pregathered()
        later = DataNeed("interest_expense", "VJC", 2022)
        needs = (DataNeed("interest_expense", "VJC", 2023), later, later)
        failed, problems, ungathered = data_failure_fields(needs, gatherer, ("claim problem",))
        self.assertEqual((failed, problems, ungathered), ((), (UNDECLARED, "claim problem"), (later,)))


if __name__ == "__main__":
    unittest.main()
