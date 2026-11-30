import dataclasses
import json
import unittest
from decimal import Decimal as D

from src.agent.experiment import experiment_config, run_record
from src.agent.gather import CappedLocator, Gatherer
from src.agent.types import AgentRun, DataNeed, LeafLog
from src.calculation.facts import FactKey
from src.extraction.extractor import LeafExtractor, LocatorResult
from src.extraction.templates import TickerTemplates
from src.extraction.llm_fallback import LlmCellLocator
from tests.test_extraction_extractor import (
    StubLocator,
    default_store,
    doc,
    is_rows,
    is_table,
    read_label,
    store_of,
    templates,
    tree,
    variant_store,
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



# --- S3: deferred locator ------------------------------------------------------------------------
def deferred_gatherer(store, locator, max_calls=6, ticker_templates=templates, defer_locator=True):
    factory = lambda loc: LeafExtractor(store, tree, ticker_templates, fallback=loc)
    return Gatherer(tree, ticker_templates, factory, locator, max_calls, "consolidated", defer_locator=defer_locator)


def not_present(views):
    return LocatorResult(None, None, ())


def invocations(stub):
    return [(leaf_id, ids[0]) for leaf_id, _, _, ids in stub.calls]


IE, COGS = ("interest_expense", "VJC", 2023, "consolidated"), ("cost_of_goods_sold", "VJC", 2023, "consolidated")
TWO_TARGETS = [DataNeed("interest_expense", "VJC", 2023), DataNeed("cost_of_goods_sold", "VJC", 2023)]


class DeferredGatherTest(unittest.TestCase):
    def test_gather_defers_without_any_locator_call(self):
        stub = StubLocator(not_present)
        g = deferred_gatherer(variant_store(), stub, max_calls=4)
        logs = g.gather(TWO_TARGETS)
        self.assertEqual(stub.calls, [])
        self.assertEqual([(l.outcome, l.tool) for l in logs], [("NotFound", "extractor")] * 2)
        self.assertEqual(g.deferred_keys(), (IE, COGS))
        self.assertEqual((g.demand(g.deferred_keys()), g.demand([COGS]), g.demand(())), (6, 3, 0))
        self.assertEqual(g.locator_remaining(), 4)
        self.assertEqual((g.cached(IE), g.cached(("x", "VJC", 2023, "consolidated"))), (logs[0], None))
        self.assertEqual(g.need_keys(TWO_TARGETS[0]), [IE])

    def test_cap_truncates_two_targets_of_three_documents(self):  # cap 4, §11.8
        stub = StubLocator(not_present)
        g = deferred_gatherer(variant_store(), stub, max_calls=4)
        g.gather(TWO_TARGETS)
        before = g.log
        located = g.locate(g.deferred_keys())
        t1, t2 = "interest_expense", "cost_of_goods_sold"
        d1, d2, d3 = "VJC23C", "VJC23C1", "VJC23C2"
        self.assertEqual(invocations(stub), [(t1, d1), (t1, d2), (t1, d3), (t2, d1)])
        self.assertEqual(g.cached(COGS).tool, "locator_skipped")
        self.assertEqual(g.cached(IE).tool, "extractor")
        self.assertEqual(located, (g.cached(IE), g.cached(COGS)))
        self.assertEqual(g.log, located)  # replaced in place, same indices
        self.assertEqual(len(g.log), len(before))
        self.assertEqual((g.deferred_keys(), g.locator_remaining()), ((), 0))

    def test_locate_all_equals_the_inline_mode(self):  # Fixed F2 versus inline, §9.2 / §11.8
        needs = TWO_TARGETS + [DataNeed("net_revenue", "VJC", 2023)]
        for cap in (2, 4, 6):
            with self.subTest(cap=cap):
                inline_stub, deferred_stub = StubLocator(read_label("- Trong đó: Chi phí lãi vay")), \
                    StubLocator(read_label("- Trong đó: Chi phí lãi vay"))
                inline = deferred_gatherer(variant_store(), inline_stub, cap, defer_locator=False)
                inline.gather(needs)
                deferred = deferred_gatherer(variant_store(), deferred_stub, cap)
                deferred.gather(needs)
                deferred.locate(deferred.deferred_keys())
                self.assertEqual(deferred.log, inline.log)
                self.assertEqual(invocations(deferred_stub), invocations(inline_stub))
                self.assertEqual(list(deferred.facts), list(inline.facts))  # same FactSet order
                self.assertEqual(deferred.locator_remaining(), inline.locator_remaining())

    def test_skip_is_attributed_to_the_full_key_across_tickers(self):  # same leaf and year, VJC and HVN
        two = TickerTemplates({"VJC": "corporate", "HVN": "corporate"})
        store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]),
                         (doc("HVN23C", 2023, ticker="HVN"), [is_table("HVN23C", is_rows(2023, interest=False))]))
        g = deferred_gatherer(store, StubLocator(read_label("- Trong đó: Chi phí lãi vay")), 1, two)
        g.gather([DataNeed("interest_expense", "VJC", 2023), DataNeed("interest_expense", "HVN", 2023)])
        vjc, hvn = IE, ("interest_expense", "HVN", 2023, "consolidated")
        self.assertEqual(g.deferred_keys(), (vjc, hvn))
        g.locate([hvn, vjc])  # canonical order, not the order passed
        self.assertEqual((g.cached(vjc).tool, g.cached(hvn).tool), ("locator", "locator_skipped"))
        self.assertEqual((g.cached(vjc).outcome, g.cached(hvn).outcome), ("Found", "NotFound"))

    def test_group_order_is_a_stable_concatenation_not_a_sort(self):  # §11.8
        store = store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]),
                         (doc("VJC22C", 2022), [is_table("VJC22C", is_rows(2022, interest=False))]))
        g = deferred_gatherer(store, StubLocator(not_present))
        g.gather([DataNeed("interest_expense", "VJC", 2023),
                  DataNeed("cost_of_goods_sold", "VJC", 2023, helper="avg_balance"),
                  DataNeed("cost_of_goods_sold", "VJC", 2022)])  # shared key: once
        cogs_2022 = ("cost_of_goods_sold", "VJC", 2022, "consolidated")
        expected_concatenation = (IE, cogs_2022, COGS)
        self.assertEqual(g.deferred_keys(), expected_concatenation)
        self.assertNotEqual(expected_concatenation, tuple(sorted(expected_concatenation, key=lambda k: (k[2], k[0]))))

    def test_located_facts_join_the_factset_in_log_order(self):
        stub = StubLocator(read_label("- Trong đó: Chi phí lãi vay"))
        g = deferred_gatherer(variant_store(), stub)
        g.gather([DataNeed("interest_expense", "VJC", 2023), DataNeed("net_revenue", "VJC", 2023)])
        revenue = ("net_revenue", "VJC", 2023, "consolidated")
        self.assertEqual([f.metric_id for f in g.facts], ["net_revenue"])
        g.locate([IE])
        self.assertEqual([f.metric_id for f in g.facts], ["interest_expense", "net_revenue"])
        self.assertEqual([f.metric_id for f in g.facts_for([IE])], ["interest_expense"])
        self.assertEqual([f.metric_id for f in g.facts_for([revenue, COGS])], ["net_revenue"])

    def test_discard_deferred_leaves_no_snapshot(self):
        stub = StubLocator(not_present)
        g = deferred_gatherer(variant_store(), stub)
        logs = g.gather(TWO_TARGETS)
        g.discard_deferred()
        self.assertEqual(g.deferred_keys(), ())
        self.assertEqual(g.log, logs)  # the deterministic logs stay
        with self.assertRaises(KeyError):
            g.locate([IE])
        with self.assertRaises(KeyError):
            g.demand([IE])
        self.assertEqual(stub.calls, [])

    def test_a_located_key_is_consumed(self):
        stub = StubLocator(not_present)
        g = deferred_gatherer(variant_store(), stub)
        g.gather(TWO_TARGETS)
        g.locate([IE])
        self.assertEqual(g.deferred_keys(), (COGS,))
        with self.assertRaises(KeyError):
            g.locate([IE, COGS])
        self.assertEqual(len(stub.calls), 3)  # the refused call located nothing

    def test_inline_mode_is_the_default_and_unchanged(self):
        stub = StubLocator(not_present)
        g = gatherer(variant_store(), stub, max_calls=4)
        g.gather(TWO_TARGETS)
        self.assertEqual(g.deferred_keys(), ())
        self.assertEqual(len(stub.calls), 4)
        self.assertEqual(g.locator_remaining(), 0)
        self.assertEqual(g.cached(COGS).tool, "locator_skipped")
        self.assertEqual(gatherer().locator_remaining(), 0)  # no locator



class LocatorDown(Exception):
    """A locator failure that is not mapped to a NotFound (outside ``llm_errors``), so it propagates."""


def scripted(*steps):
    """One response per locator invocation, in order; ``not_present`` once the script runs out."""
    steps = list(steps)

    def respond(views):
        step = steps.pop(0) if steps else not_present
        if isinstance(step, Exception):
            raise step
        return step(views)
    return respond


class DeferredLocateFailureTest(unittest.TestCase):
    """A propagated locator exception: completed targets stay published, the attempted snapshot is retired."""

    def one_doc_store(self):
        return store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]))

    def test_exception_after_a_completed_target_keeps_public_views_consistent(self):
        down = LocatorDown("down")
        stub = StubLocator(scripted(read_label("- Trong đó: Chi phí lãi vay"), down))
        g = deferred_gatherer(self.one_doc_store(), stub, max_calls=6)
        g.gather(TWO_TARGETS)
        with self.assertRaises(LocatorDown) as raised:
            g.locate(g.deferred_keys())
        self.assertIs(raised.exception, down)  # the original exception
        located = g.cached(IE)
        self.assertEqual((located.outcome, located.tool), ("Found", "locator"))
        self.assertIn(located, g.log)
        self.assertEqual([f.metric_id for f in g.facts], ["interest_expense"])
        self.assertEqual([f.metric_id for f in g.facts_for([IE, COGS])], ["interest_expense"])
        self.assertEqual((g.cached(COGS).outcome, g.cached(COGS).tool), ("NotFound", "extractor"))
        self.assertEqual(g.deferred_keys(), ())  # the attempted snapshot is retired
        self.assertEqual((len(stub.calls), g.locator_remaining()), (2, 4))  # budget stays consumed

    def test_exception_midway_through_variants_retires_only_that_snapshot(self):
        down = LocatorDown("down")
        stub = StubLocator(scripted(not_present, down))
        g = deferred_gatherer(variant_store(), stub, max_calls=6)
        deterministic = g.gather(TWO_TARGETS)
        with self.assertRaises(LocatorDown) as raised:
            g.locate(g.deferred_keys())
        self.assertIs(raised.exception, down)
        self.assertEqual(invocations(stub), [("interest_expense", "VJC23C"), ("interest_expense", "VJC23C1")])
        self.assertEqual(g.locator_remaining(), 4)
        self.assertEqual(g.deferred_keys(), (COGS,))  # never attempted: kept
        self.assertEqual(g.log, deterministic)  # nothing completed: the deterministic logs stand
        self.assertEqual(list(g.facts), list(g.facts_for([IE, COGS])))
        with self.assertRaises(KeyError):
            g.locate([IE])  # an attempted snapshot never runs again
        self.assertEqual(len(stub.calls), 2)
        self.assertEqual(g.demand(g.deferred_keys()), 3)
        (cogs,) = g.locate([COGS])  # the unattempted target locates under the remaining cap
        self.assertEqual(invocations(stub)[2:], [("cost_of_goods_sold", d) for d in ("VJC23C", "VJC23C1", "VJC23C2")])
        self.assertEqual((cogs.tool, g.locator_remaining(), g.deferred_keys()), ("extractor", 1, ()))

    def test_locator_errors_still_become_not_found(self):
        def timeout(prompt):
            raise TimeoutError("secret")

        inline = deferred_gatherer(self.one_doc_store(), LlmCellLocator(timeout), defer_locator=False)
        inline.gather(TWO_TARGETS)
        g = deferred_gatherer(self.one_doc_store(), LlmCellLocator(timeout))
        g.gather(TWO_TARGETS)
        located = g.locate(g.deferred_keys())
        self.assertIn("llm_fallback_error:TimeoutError", located[0].warnings)
        self.assertEqual((g.log, g.deferred_keys()), (inline.log, ()))


if __name__ == "__main__":
    unittest.main()
