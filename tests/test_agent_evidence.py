"""Active evidence membership and need classification (spec §4.2, S4; §11.8 classification rows)."""

import dataclasses
import unittest
from decimal import Decimal as D

from src.agent.evidence import Classification, classify, inside, need_validity, satisfiable
from src.agent.gather import Gatherer
from src.agent.solver import build_context
from src.agent.types import DataNeed
from src.calculation.facts import FactSet
from src.calculation.helpers import MetricUnavailable, Trace, build_helpers
from src.calculation.units import Dimension, Quantity
from src.extraction.extractor import LeafExtractor, LocatorResult
from tests.extraction_fixtures import record
from tests.test_extraction_extractor import StubLocator, doc, is_rows, is_table, store_of, templates, tree

_ROWS = {
    "10": ["10", "Doanh thu thuần về bán hàng và cung cấp dịch vụ", "29", "58.340.618.715.308", "40.141.863.488.029"],
    "11": ["11", "Giá vốn hàng bán và dịch vụ cung cấp", "30", "(55.819.871.829.489)", "(42.135.151.389.707)"],
    "20": ["20", "Lợi nhuận/(lỗ) gộp về bán hàng và cung cấp dịch vụ", "", "2.520.746.885.819",
           "(1.993.287.901.678)"],
    "23": ["23", "- Trong đó: Chi phí lãi vay", "32", "(1.950.254.195.864)", "(1.383.641.245.573)"],
    "zero_revenue": ["10", "Doanh thu thuần về bán hàng và cung cấp dịch vụ", "29", "0", "0"],
}
_BALANCE = [["Mã số", "", "Thuyết minh", "31.12.2023 VND", "31.12.2022 VND"],
            ["400", "Vốn chủ sở hữu", "", "12.000.000.000", "8.000.000.000"]]


def store(*rows):
    """VJC's 2023 report: an income statement with the given rows, and a balance sheet (owners' equity)."""
    income = is_rows(2023)[:2] + [_ROWS[r] for r in rows]
    return store_of((doc("VJC23C", 2023), [is_table("VJC23C", income),
                                           record("VJC23C", 2, 14, _BALANCE, kind="balance_sheet")]))


def gatherer(*rows, locator=None, defer_locator=False):
    s = store(*rows)
    factory = lambda loc: LeafExtractor(s, tree, templates, fallback=loc)
    return Gatherer(tree, templates, factory, locator, 6, "consolidated", defer_locator=defer_locator)


def key(leaf, year=2023, ticker="VJC"):
    return (leaf, ticker, year, "consolidated")


def cached_keys(g):
    return frozenset((l.leaf_id, l.ticker, l.year, l.scope) for l in g.log)


CONTEXT = build_context("Biên lợi nhuận gộp của VJC năm 2023?", (), templates, "consolidated")
GP = DataNeed("gross_profit", "VJC", 2023)  # gross_profit_reported | net_revenue - abs(cost_of_goods_sold)
GM = DataNeed("gross_margin", "VJC", 2023)  # gross_profit / net_revenue: gross_profit is nested
NR = DataNeed("net_revenue", "VJC", 2023, helper="fact")
NR_PRIOR = DataNeed("net_revenue", "VJC", 2022, helper="fact")  # an unstated y-1
IE = DataNeed("interest_expense", "VJC", 2023, helper="fact")
OE = DataNeed("owners_equity", "VJC", 2023, helper="fact")
OE_AVG = DataNeed("owners_equity", "VJC", 2023, helper="avg_balance")
GP_FACT = DataNeed("gross_profit", "VJC", 2023, helper="fact")


class ClassificationTest(unittest.TestCase):
    def classify(self, needs, g, active=None, authorized=None) -> Classification:
        active = cached_keys(g) if active is None else active
        if authorized is None:
            authorized = cached_keys(g) | {k for n in needs for k in g.need_keys(n)}
        return classify(needs, g, frozenset(active), frozenset(authorized), tree, templates, CONTEXT)

    def sat(self, need, g):
        return satisfiable(need, g.facts, tree, templates, CONTEXT)

    # --- satisfiability: the shared metric() semantics, not the acquisition expansion ----------
    def test_first_alternative_missing_second_complete_is_satisfiable(self):  # not F5
        g = gatherer("10", "11")
        g.gather([GP])
        self.assertEqual(g.cached(key("gross_profit_reported")).outcome, "NotFound")
        self.assertTrue(self.sat(GP, g))
        c = self.classify([GP], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F4", (), ()))

    def test_unmet_wins_over_ungathered(self):  # F5
        g = gatherer("10")
        g.gather([GP])  # gross_profit_reported and cost_of_goods_sold NotFound, all cached
        c = self.classify([IE, GP], g)  # IE: never gathered
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F5", (GP,), (IE,)))

    def test_cached_non_found_plus_absent_key_is_ungathered(self):  # F3, differs from Gatherer.unmet
        g = gatherer("10", "11")
        g.gather([DataNeed("gross_profit_reported", "VJC", 2023, helper="fact"), NR])  # COGS absent
        self.assertIsNone(g.cached(key("cost_of_goods_sold")))
        self.assertTrue(g.unmet(GP))  # legacy: unmet
        c = self.classify([GP], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F3", (), (GP,)))

    def test_nested_alternative_complete_is_satisfiable(self):  # Gatherer.unmet reports unmet
        g = gatherer("10", "20")
        g.gather([GM])  # the acquisition expansion: gross_profit_reported, cost_of_goods_sold, net_revenue
        self.assertEqual(g.cached(key("cost_of_goods_sold")).outcome, "NotFound")
        self.assertTrue(g.unmet(GM))
        self.assertTrue(self.sat(GM, g))
        c = self.classify([GM], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F4", (), ()))

    def test_missing_unused_operand_top_and_nested_levels(self):  # satisfiable
        g = gatherer("10", "20")
        g.gather([GP, GM])
        self.assertTrue(self.sat(GP, g))  # top level: the unused second alternative lacks COGS
        self.assertTrue(self.sat(GM, g))  # nested: the same alternative, one level down
        self.assertEqual(self.classify([GP, GM], g).unmet, ())

    def test_genuinely_unsatisfied_formula_all_cached(self):  # F5
        g = gatherer("10")
        g.gather([GM])
        c = self.classify([GM], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F5", (GM,), ()))
        self.assertEqual(c.unmet_logs, g.failures(GM))
        self.assertEqual({l.leaf_id for l in c.unmet_logs}, {"gross_profit_reported", "cost_of_goods_sold"})

    def test_calculation_failure_is_not_missing_evidence(self):  # F4
        g = gatherer("zero_revenue", "20")
        g.gather([GM])
        with self.assertRaises(Exception) as raised:
            build_helpers(tree, g.facts, CONTEXT, Trace())["metric"]("gross_margin", "VJC", 2023)
        self.assertNotIsInstance(raised.exception, LookupError)  # neither MissingFact nor MetricUnavailable
        self.assertTrue(self.sat(GM, g))
        c = self.classify([GM], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F4", (), ()))

        with self.subTest("unit mismatch in the first complete alternative"):
            g = gatherer("10", "11")
            g.gather([GP])
            cogs = g.facts_for([key("cost_of_goods_sold")])
            (fact,) = list(cogs)
            mixed = FactSet([*g.facts_for([key("net_revenue")]),
                             dataclasses.replace(fact, value=Quantity(D("0.5"), Dimension.RATIO))])
            self.assertTrue(satisfiable(GP, mixed, tree, templates, CONTEXT))

    def test_absence_is_unsatisfiable_for_every_helper(self):
        empty = FactSet(())
        for need in (GP, GM, NR, OE, OE_AVG):
            with self.subTest(need=need):
                self.assertFalse(satisfiable(need, empty, tree, templates, CONTEXT))
        with self.assertRaises(MetricUnavailable):
            build_helpers(tree, empty, CONTEXT, Trace())["metric"]("gross_margin", "VJC", 2023)

    # --- validity (step 0) ---------------------------------------------------------------------
    def test_inapplicable_need_is_invalid(self):  # F4, "applicability"
        g = gatherer("10")
        for need in (DataNeed("gross_margin", "ACB", 2022), DataNeed("gross_margin", "ZZZ", 2023),
                     DataNeed("no_such_node", "VJC", 2023)):
            with self.subTest(need=need):
                self.assertEqual(need_validity(need, tree, templates), "applicability")
                g.gather([need])
                c = self.classify([need], g)
                self.assertEqual((c.fork, c.invalid, c.activate, c.rerun), ("F4", ((need, "applicability"),),
                                                                            frozenset(), False))
                self.assertEqual((c.unmet, c.ungathered, c.unauthorized), ((), (), ()))

    def test_fact_on_derived_metric_is_invalid_whatever_the_evidence(self):  # F4, "helper_node", nothing activated
        self.assertEqual(need_validity(GP_FACT, tree, templates), "helper_node")
        with self.subTest("expanded leaves all Found, none active"):
            g = gatherer("10", "11", "20")
            g.gather([GP_FACT])
            c = self.classify([GP_FACT], g, active=frozenset())
            self.assertEqual((c.fork, c.invalid, c.activate, c.rerun), ("F4", ((GP_FACT, "helper_node"),),
                                                                        frozenset(), False))
        with self.subTest("an expanded leaf NotFound"):
            g = gatherer("10")
            g.gather([GP_FACT])
            c = self.classify([GP_FACT], g)
            self.assertEqual((c.fork, c.unmet, c.invalid), ("F4", (), ((GP_FACT, "helper_node"),)))

    def test_avg_balance_on_flow_leaf_or_derived_node_is_invalid(self):  # F4
        flow = DataNeed("net_revenue", "VJC", 2023, helper="avg_balance")
        derived = DataNeed("gross_margin", "VJC", 2023, helper="avg_balance")
        g = gatherer("10", "20")
        g.gather([flow, derived])
        self.assertEqual(g.cached(key("net_revenue", 2022)).outcome, "Found")  # both years Found, as flow facts
        for need in (flow, derived):
            with self.subTest(need=need):
                self.assertEqual(need_validity(need, tree, templates), "helper_node")
                c = self.classify([need], g)
                self.assertEqual((c.fork, c.invalid), ("F4", ((need, "helper_node"),)))

    def test_valid_fact_and_avg_balance_needs_are_satisfiable(self):
        g = gatherer("10")
        g.gather([NR, OE_AVG])
        for need in (NR, OE, OE_AVG, GP, GM, DataNeed("roe", "VJC", 2023)):
            with self.subTest(need=need):
                self.assertIsNone(need_validity(need, tree, templates))
        for need in (NR, OE, OE_AVG):  # OE: fact() reads the leaf's own period kind (closing)
            with self.subTest(need=need):
                self.assertTrue(self.sat(need, g))
        c = self.classify([NR, OE_AVG], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered, c.invalid), ("F4", (), (), ()))

    def test_avg_balance_prior_year_absent_is_ungathered(self):  # F3
        g = gatherer("10")
        g.gather([OE])
        self.assertIsNone(g.cached(key("owners_equity", 2022)))
        c = self.classify([OE_AVG], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F3", (), (OE_AVG,)))

    def test_valid_fact_cached_not_found_is_unmet(self):  # F5
        g = gatherer("10")
        g.gather([IE])
        c = self.classify([IE], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered), ("F5", (IE,), ()))
        self.assertEqual(c.unmet_logs, g.failures(IE))

    def test_invalid_need_wins_over_missing_evidence(self):  # F4; unmet still listed
        g = gatherer("10")
        g.gather([GP_FACT, IE])
        c = self.classify([GP_FACT, IE], g)
        self.assertEqual((c.fork, c.invalid), ("F4", ((GP_FACT, "helper_node"),)))
        self.assertEqual((c.unmet, c.activate, c.rerun, c.ungathered), ((IE,), frozenset(), False, ()))

    # --- precedence with a wrong-period fact() call, invisible at need level ------------------
    def test_wrong_period_fact_with_everything_satisfiable(self):  # F4 (UNDECLARED_DATA)
        g = gatherer("10")
        g.gather([NR])
        c = self.classify([NR], g)
        self.assertEqual((c.fork, c.unmet, c.ungathered, c.unauthorized), ("F4", (), (), ()))

    def test_wrong_period_fact_with_another_need_unmet(self):  # F5
        g = gatherer("10")
        g.gather([NR, IE])
        self.assertEqual(self.classify([NR, IE], g).fork, "F5")

    def test_wrong_period_fact_with_another_need_ungathered(self):  # F3
        g = gatherer("10")
        g.gather([NR, OE])
        c = self.classify([NR, OE_AVG], g)
        self.assertEqual((c.fork, c.ungathered), ("F3", (OE_AVG,)))

    # --- authorization ---------------------------------------------------------------------------
    def authorized_for(self, g, *needs):
        return frozenset(k for n in needs for k in g.need_keys(n))

    def test_unauthorized_only_failure_goes_to_f4(self):  # nothing activated
        g = gatherer("10")
        g.gather([NR])
        c = self.classify([NR, NR_PRIOR], g, authorized=self.authorized_for(g, NR))
        self.assertEqual((c.fork, c.unauthorized, c.activate), ("F4", (NR_PRIOR,), frozenset()))
        self.assertEqual((c.unmet, c.ungathered), ((), ()))
        self.assertFalse(inside(NR_PRIOR, g, self.authorized_for(g, NR)))
        self.assertTrue(inside(NR, g, self.authorized_for(g, NR)))

    def test_unauthorized_plus_authorized_unmet_is_f5(self):
        g = gatherer("10")
        g.gather([IE])
        c = self.classify([NR_PRIOR, IE], g, authorized=self.authorized_for(g, IE))
        self.assertEqual((c.fork, c.unmet, c.unauthorized), ("F5", (IE,), (NR_PRIOR,)))

    def test_unauthorized_plus_authorized_ungathered_is_f3(self):  # ungathered excludes it
        g = gatherer("10")
        c = self.classify([NR_PRIOR, OE_AVG], g, authorized=self.authorized_for(g, OE_AVG))
        self.assertEqual((c.fork, c.ungathered, c.unauthorized), ("F3", (OE_AVG,), (NR_PRIOR,)))

    def test_unauthorized_key_cached_by_superseded_plan_is_not_activated(self):  # F4
        g = gatherer("10")
        g.gather([NR, NR_PRIOR])  # NR_PRIOR: cached Found by an earlier plan
        self.assertEqual(g.cached(key("net_revenue", 2022)).outcome, "Found")
        c = self.classify([NR, NR_PRIOR], g, active=frozenset({key("net_revenue")}),
                          authorized=self.authorized_for(g, NR))
        self.assertEqual((c.fork, c.unauthorized, c.activate, c.rerun), ("F4", (NR_PRIOR,), frozenset(), False))

    def test_invalid_need_outside_a_is_f4_at_step_0(self):
        g = gatherer("10")
        c = self.classify([GP_FACT], g, authorized=frozenset())
        self.assertEqual((c.fork, c.invalid, c.unauthorized), ("F4", ((GP_FACT, "helper_node"),), ()))

    # --- activation (step 1) ---------------------------------------------------------------------
    def test_activation_makes_a_need_satisfiable_and_requests_a_rerun(self):  # rerun True, fork None
        g = gatherer("10", "11")
        g.gather([GP, IE])
        c = self.classify([GP], g, active=frozenset())
        self.assertEqual((c.rerun, c.fork), (True, None))
        self.assertEqual(c.activate, frozenset(g.need_keys(GP)))  # every cached key of the need, NotFound too
        self.assertEqual(g.cached(key("gross_profit_reported")).outcome, "NotFound")
        self.assertNotIn(key("interest_expense"), c.activate)

        with self.subTest("activation that satisfies nothing: steps 2-5 over active | activate"):
            c = self.classify([IE], g, active=frozenset())
            self.assertEqual((c.rerun, c.fork, c.activate, c.unmet), (False, "F5", frozenset({key("interest_expense")}),
                                                                      (IE,)))
            self.assertEqual(c.unmet_logs, g.failures(IE))

        with self.subTest("an unmet need's logs are restricted to active keys"):
            c = self.classify([GP_FACT, IE], g, active=frozenset())  # step 0: no activation
            self.assertEqual((c.fork, c.unmet, c.unmet_logs), ("F4", (IE,), ()))

    def test_cached_need_outside_a_is_never_activated(self):
        g = gatherer("10", "11", "20")
        g.gather([GP])
        c = self.classify([GP], g, active=frozenset({key("net_revenue")}),
                          authorized=frozenset({key("net_revenue")}))  # GP outside A: never activated
        self.assertEqual((c.fork, c.unauthorized, c.activate, c.rerun), ("F4", (GP,), frozenset(), False))

    # --- legacy agreement and state isolation ---------------------------------------------------
    def test_flat_single_plan_agrees_with_gatherer_unmet(self):  # same unmet needs
        g = gatherer("10", "20")
        needs = [GP, IE, NR, DataNeed("net_margin", "VJC", 2023), DataNeed("ebit", "VJC", 2023)]
        g.gather(needs)
        c = self.classify(needs, g)
        self.assertEqual(c.unmet, tuple(n for n in needs if g.unmet(n)))
        self.assertEqual(c.ungathered, ())
        self.assertTrue(c.unmet)

    def test_classification_mutates_no_gatherer_state(self):
        g = gatherer("10", "11", locator=StubLocator(lambda views: LocatorResult(None, None, ())), defer_locator=True)
        g.gather([GP, IE, NR])
        before = (g.log, list(g.facts), g.deferred_keys(), g.locator_remaining(), g.facts.warnings)
        for needs, active in (([GP], frozenset()), ([IE, GP_FACT], None), ([OE_AVG, NR_PRIOR], None)):
            self.classify(needs, g, active=active)
        self.assertEqual((g.log, list(g.facts), g.deferred_keys(), g.locator_remaining(), g.facts.warnings), before)

    def test_satisfiable_rejects_an_invalid_need(self):
        with self.assertRaises(ValueError):
            satisfiable(GP_FACT, FactSet(()), tree, templates, CONTEXT)

    def test_repeated_needs_are_listed_once(self):
        g = gatherer("10")
        g.gather([IE])
        self.assertEqual(self.classify([IE, IE], g).unmet, (IE,))


if __name__ == "__main__":
    unittest.main()
