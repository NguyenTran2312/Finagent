import dataclasses
import json
import unittest
from decimal import Decimal as D

from src.agent.experiment import experiment_config, run_record
from src.agent.gather import CappedLocator, Gatherer
from src.agent.types import AgentRun, DataNeed, LeafLog
from src.calculation.facts import FactKey
from src.extraction.extractor import LeafExtractor, LocatorResult
from src.extraction.llm_fallback import LlmCellLocator
from tests.test_extraction_extractor import (
    StubLocator,
    default_store,
    doc,
    is_rows,
    is_table,
    store_of,
    templates,
    tree,
)


class CountingStore:
    """Wraps a store and counts the sessions opened, one per ``extract`` call."""

    def __init__(self, inner):
        self._inner = inner
        self.sessions = 0

    def session(self):
        self.sessions += 1
        return self._inner.session()


def gatherer(store=None, locator=None, max_calls=6, default_scope="consolidated"):
    store = store if store is not None else default_store()
    factory = lambda loc: LeafExtractor(store, tree, templates, fallback=loc)
    return Gatherer(tree, templates, factory, locator, max_calls, default_scope)


class GatherTest(unittest.TestCase):
    def test_found_leaf_enters_factset(self):
        g = gatherer()
        logs = g.gather([DataNeed("interest_expense", "VJC", 2023)])
        fact = g.facts.get(FactKey("interest_expense", "VJC", 2023, "consolidated", "flow"))
        self.assertEqual(fact.value.value, D("-1950254195864"))
        (log,) = logs
        self.assertEqual((log.leaf_id, log.outcome, log.tool), ("interest_expense", "Found", "extractor"))
        self.assertEqual(log.value, D("-1950254195864"))
        self.assertEqual(log.doc_id, "VJC23C")
        self.assertEqual(g.log, logs)

    def test_derived_need_requests_all_alternative_leaves(self):
        g = gatherer()
        g.gather([DataNeed("gross_margin", "VJC", 2023)])
        ids = {log.leaf_id for log in g.log}
        self.assertTrue({"net_revenue", "cost_of_goods_sold", "gross_profit_reported"} <= ids)

    def test_missing_scope_report_is_logged(self):
        g = gatherer()
        need = DataNeed("interest_expense", "VJC", 2023, scope="separate")
        (log,) = g.gather([need])
        self.assertEqual((log.outcome, log.scope), ("ReportMissing", "separate"))
        self.assertIsNone(log.value)
        self.assertEqual(g.failures(need), (log,))

    def test_no_leaf_requested_twice(self):
        store = CountingStore(default_store())
        g = gatherer(store)
        need = DataNeed("interest_expense", "VJC", 2023)
        self.assertEqual(len(g.gather([need])), 1)
        self.assertTrue(g.requested(need))
        self.assertEqual(g.gather([need]), ())
        self.assertEqual(store.sessions, 1)
        self.assertEqual(len(g.log), 1)
        self.assertEqual(g.failures(need), ())

    def test_avg_balance_requests_prior_year(self):
        g = gatherer()
        g.gather([DataNeed("interest_expense", "VJC", 2023, helper="avg_balance")])
        self.assertEqual({(l.leaf_id, l.year) for l in g.log},
                         {("interest_expense", 2023), ("interest_expense", 2022)})

    def test_unknown_ticker_logged_with_node_id(self):
        g = gatherer()
        need = DataNeed("gross_margin", "XXX", 2023)
        (log,) = g.gather([need])
        self.assertEqual((log.leaf_id, log.outcome), ("gross_margin", "UnknownTicker"))
        self.assertEqual(g.failures(need), (log,))

    def test_unsupported_template_logged(self):
        from src.extraction.templates import TickerTemplates

        factory = lambda loc: LeafExtractor(default_store(), tree, TickerTemplates({"ZZZ": "insurance"}), fallback=loc)
        g = Gatherer(tree, TickerTemplates({"ZZZ": "insurance"}), factory, None, 6, "consolidated")
        (log,) = g.gather([DataNeed("net_revenue", "ZZZ", 2023)])
        self.assertEqual(log.outcome, "UnsupportedTemplate")

    def test_locator_cap_marks_skipped(self):
        store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]))
        stub = StubLocator(lambda views: LocatorResult(None, None, ()))
        absent = [l.id for l in tree.leaves("corporate") if l.id not in ("net_revenue", "gross_revenue", "interest_expense")][:7]
        g = gatherer(store, stub, max_calls=6)
        g.gather([DataNeed(i, "VJC", 2023) for i in absent])
        self.assertEqual(len(stub.calls), 6)
        self.assertEqual([l.outcome for l in g.log].count("NotFound"), 7)
        self.assertEqual([l.tool for l in g.log].count("locator_skipped"), 1)

    def test_locator_found_is_tagged_locator(self):
        from tests.test_extraction_extractor import read_label

        store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]))
        stub = StubLocator(read_label("- Trong đó: Chi phí lãi vay", col=3))
        g = gatherer(store, stub)
        (log,) = g.gather([DataNeed("interest_expense", "VJC", 2023)])
        self.assertEqual((log.outcome, log.tool), ("Found", "locator"))


class LeafLogWarningsTest(unittest.TestCase):
    """S2: a LeafLog carries its outcome's warnings; records keep their evidence fields."""

    def test_leaf_log_carries_outcome_warnings(self):
        def timeout(prompt):
            raise TimeoutError("secret")

        store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]))
        g = gatherer(store, LlmCellLocator(timeout))
        (log,) = g.gather([DataNeed("interest_expense", "VJC", 2023)])
        self.assertEqual((log.outcome, log.tool), ("NotFound", "extractor"))
        self.assertIn("llm_fallback_error:TimeoutError", log.warnings)
        self.assertNotIn("secret", " ".join(log.warnings))

    def test_found_from_next_year_report_keeps_its_warning(self):
        store = store_of((doc("VJC24C", 2024), [is_table("VJC24C", is_rows(2024, "(9)", "(1.383.641.245.573)"))]))
        g = gatherer(store)
        (found_log,) = g.gather([DataNeed("interest_expense", "VJC", 2023)])
        self.assertEqual((found_log.outcome, found_log.doc_id), ("Found", "VJC24C"))
        self.assertIn("from_next_year_report:VJC24C", found_log.warnings)
        request = next(iter(tree.required_leaves("interest_expense", "corporate", 2023)[0]))
        (outcome,) = LeafExtractor(store, tree, templates).extract("VJC", "consolidated", [request]).outcomes
        self.assertEqual(found_log.warnings, outcome.extracted.warnings)

    def test_other_outcomes_carry_no_warnings(self):
        g = gatherer()
        (log,) = g.gather([DataNeed("interest_expense", "VJC", 2023, scope="separate")])
        self.assertEqual((log.outcome, log.warnings), ("ReportMissing", ()))

    def test_warnings_is_the_last_field_and_defaults_to_empty(self):
        self.assertEqual(dataclasses.fields(LeafLog)[-1].name, "warnings")
        log = LeafLog("interest_expense", "VJC", 2023, "consolidated", "NotFound", "no_row", None, None, None, None,
                      None, "extractor")
        self.assertEqual(log.warnings, ())

    def test_record_evidence_fields_are_unchanged(self):
        def timeout(prompt):
            raise TimeoutError("secret")

        store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]))
        evidence = gatherer(store, LlmCellLocator(timeout)).gather([DataNeed("interest_expense", "VJC", 2023)])
        self.assertTrue(evidence[0].warnings)
        run = AgentRun("refused", "x", "facts_missing", None, (), (), 1, 0.0, evidence=evidence)
        record = run_record(run, question_id=1, question="q", system="advanced_rag",
                            config=experiment_config("advanced_rag"), model="m", retrieval_calls=0,
                            llm_calls_by_stage={}, tokens=None)
        self.assertEqual(set(record["evidence"][0]), {"leaf_id", "ticker", "year", "scope", "outcome",
                                                      "reason", "value", "chunk_id", "doc_id", "page",
                                                      "row_label", "tool"})
        self.assertNotIn("llm_fallback_error", json.dumps(record))


class CappedLocatorTest(unittest.TestCase):
    def test_past_cap_skips_without_calling_inner(self):
        stub = StubLocator(lambda views: LocatorResult(None, "x", ()))
        capped = CappedLocator(stub, 1)
        leaf = tree.leaf("net_revenue", "corporate")
        req = next(iter(tree.required_leaves("net_revenue", "corporate", 2023)[0]))
        capped.locate(leaf, req, "primary", ())
        result = capped.locate(leaf, req, "primary", ())
        self.assertEqual((result.read, result.reason, result.warnings), (None, "locator_skipped", ()))
        self.assertEqual((capped.calls, len(stub.calls)), (1, 1))
        self.assertEqual(capped.skipped, {("net_revenue", 2023)})


if __name__ == "__main__":
    unittest.main()
