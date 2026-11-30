"""Guard G1: anti-regression against evidence omission (spec §7; §11.6 rows on synthetic traces)."""

import unittest
from decimal import Decimal as D
from itertools import chain
from types import MappingProxyType, SimpleNamespace

from src.agent.authorization import Obligations
from src.agent.guard import baseline, g1_applies, g1_dropped
from src.agent.types import DataNeed
from src.calculation import sandbox
from src.calculation.facts import Fact, FactSet, FactSource
from src.calculation.gates import run_gates
from src.calculation.helpers import ExecutionContext, Trace, build_helpers
from src.calculation.metric_tree import MetricTree
from src.calculation.units import Dimension, Quantity
from src.extraction.templates import TickerTemplates

TREE = MetricTree.load()
TEMPLATES = TickerTemplates({"VJC": "corporate", "HPG": "corporate", "FPT": "corporate", "ACB": "bank"})
C, S = "consolidated", "separate"
CONTEXT = ExecutionContext(default_scope=C, ticker_templates=TEMPLATES.calculation_templates(),
                           question_literals=frozenset({D(5)}), requested_unit=None, requested_kind="quantity")


def fact(metric_id, value, ticker="VJC", year=2023, scope=C):
    period = TREE.leaf(metric_id, "corporate").period_kind
    source = FactSource(chunk_id=f"c-{metric_id}-{ticker}-{year}-{scope}", doc_id="d1", page=1,
                        row_label=metric_id, raw_text=str(value), unit_text="VND", scale=D(1))
    return Fact(metric_id, ticker, year, scope, period, Quantity(D(value), Dimension.MONEY), source)


PAT = {("VJC", 2023, C): 300, ("VJC", 2022, C): 100, ("HPG", 2023, C): 200, ("HPG", 2022, C): 150,
       ("VJC", 2023, S): 50, ("VJC", 2022, S): 30, ("HPG", 2023, S): 40, ("VJC", 2021, C): 50,
       ("FPT", 2023, C): 100}
NR = {("VJC", 2023): 1000, ("VJC", 2022): 800, ("HPG", 2023): 2000, ("HPG", 2022): 1800}
TA = {("VJC", 2023): 5000, ("VJC", 2022): 4000, ("VJC", 2021): 3000, ("HPG", 2023): 9000, ("HPG", 2022): 8000}
FACTS = ([fact("profit_after_tax", v, t, y, s) for (t, y, s), v in PAT.items()]
         + [fact("net_revenue", v, t, y) for (t, y), v in NR.items()]
         + [fact("total_assets", v, t, y) for (t, y), v in TA.items()]
         + [fact("net_revenue", 900, "VJC", 2023, S),
            fact("gross_profit_reported", 400), fact("cost_of_goods_sold", -600)])

OB = Obligations(tickers=frozenset({"VJC", "HPG"}), years=frozenset({2022, 2023}),
                 metrics=frozenset({"net_revenue", "profit_after_tax", "total_assets", "roa", "gross_margin",
                                    "gross_profit", "net_margin"}),
                 scopes=frozenset(), periods=frozenset(), inherited=MappingProxyType({}))


def e(m, t="VJC", y=2023, s=C):
    return (m, t, y, s)


def run(code, facts=FACTS):
    """The trace a generated solution() leaves when it calls the shared helpers."""
    trace = Trace()
    code(SimpleNamespace(**build_helpers(TREE, FactSet(facts), CONTEXT, trace)))
    return trace


def dropped(b, trace, obligations=OB):
    return g1_dropped(frozenset(b), trace, TREE, TEMPLATES, obligations)


def by_ticker(h, node="profit_after_tax", year=2023, scope=None, tickers=("VJC", "HPG")):
    return {t: h.metric(node, t, year, scope) for t in tickers}


def by_year(h, ticker="VJC", node="profit_after_tax", scope=None, years=(2022, 2023)):
    return {y: h.metric(node, ticker, y, scope) for y in years}


# B of the running example: an earlier attempt read the target for both candidates.
TARGETS = {e("net_revenue"), e("net_revenue", "HPG")}


class AppliesTest(unittest.TestCase):
    def test_g1_applies_from_the_second_attempt_or_after_a_replan(self):
        self.assertFalse(g1_applies(1, False))
        self.assertTrue(g1_applies(1, True))
        self.assertTrue(g1_applies(2, False))
        self.assertTrue(g1_applies(3, True))


class BaselineTest(unittest.TestCase):
    def test_baseline_uses_declared_needs_only_without_traces(self):
        # attempt 1 raised MissingFact on an undeclared fact, attempt 2 timed out, attempt 3 was malformed (needs=())
        attempts = [(DataNeed("net_revenue", " vjc ", 2023),),
                    (DataNeed("net_revenue", "HPG", 2023, C), DataNeed("total_assets", "VJC", 2023, helper="avg_balance")),
                    ()]
        self.assertEqual(baseline(chain(*attempts), OB, C),
                         frozenset({e("net_revenue"), e("net_revenue", "HPG"), e("total_assets"),
                                    e("total_assets", y=2022)}))
        self.assertEqual(baseline((), OB, C), frozenset())

    def test_baseline_is_restricted_to_the_obligations(self):
        outside = [DataNeed("owners_equity", "VJC", 2023),      # not in M_q
                   DataNeed("net_revenue", "FPT", 2023),        # not in T_q
                   DataNeed("net_revenue", "VJC", 2021),        # not in Y_q
                   DataNeed("net_revenue", "VJC", 2023, S)]     # no stated scope: the default only
        self.assertEqual(baseline(outside, OB, C), frozenset())
        separate = Obligations(OB.tickers, OB.years, OB.metrics, frozenset({S}), OB.periods, OB.inherited)
        self.assertEqual(baseline([DataNeed("net_revenue", "VJC", 2023, S), DataNeed("net_revenue", "VJC", 2023)],
                                  separate, C), frozenset({e("net_revenue", s=S)}))
        one_year = Obligations(OB.tickers, frozenset({2023}), OB.metrics, OB.scopes, OB.periods, OB.inherited)
        self.assertEqual(baseline([DataNeed("total_assets", "VJC", 2023, helper="avg_balance")], one_year, C),
                         frozenset({e("total_assets")}))  # y-1 is outside Y_q


class PassConditionTest(unittest.TestCase):
    def test_candidate_omitted_during_repair_is_dropped(self):
        trace = run(lambda h: h.answer(h.metric("net_revenue", "VJC", 2023), "ty"))
        self.assertEqual(dropped(TARGETS, trace), (e("net_revenue", "HPG"),))

    def test_every_element_satisfied_drops_nothing(self):
        trace = run(lambda h: [h.metric("net_revenue", t, 2023) for t in ("VJC", "HPG")])
        self.assertEqual(dropped(TARGETS, trace), ())

    def test_alternative_formula_path_through_metric_passes(self):  # ROA through metric()
        b = {e("roa"), e("profit_after_tax"), e("total_assets"), e("total_assets", y=2022)}
        trace = run(lambda h: h.answer(h.metric("roa", "VJC", 2023), "percent"))
        self.assertEqual(dropped(b, trace), ())

    def test_leaf_read_inside_parent_metric_passes(self):
        trace = run(lambda h: h.metric("gross_margin", "VJC", 2023))
        self.assertEqual(dropped({e("net_revenue")}, trace), ())

    def test_leaf_read_for_other_year_or_only_cross_check_blocked(self):
        for name, code in (("other year", lambda h: h.metric("roa", "VJC", 2022)),
                           ("other scope", lambda h: h.metric("net_margin", "VJC", 2023, S)),
                           ("other ticker", lambda h: h.metric("roa", "HPG", 2023))):
            with self.subTest(name):
                self.assertEqual(dropped({e("profit_after_tax")}, run(code)), (e("profit_after_tax"),))
        with self.subTest("only in a cross_check step"):
            trace = run(lambda h: h.metric("gross_profit", "VJC", 2023))  # primary: gross_profit_reported
            self.assertEqual([s.helper for s in trace.steps], ["metric", "cross_check"])
            self.assertIn("net_revenue", {k.metric_id for k in trace.steps[1].fact_keys})
            self.assertEqual(dropped({e("net_revenue")}, trace), (e("net_revenue"),))
            self.assertEqual(dropped({e("gross_profit")}, trace), ())

    def test_leaf_read_through_avg_balance_passes_both_years(self):
        b = baseline([DataNeed("total_assets", "VJC", 2023, helper="avg_balance")], OB, C)
        self.assertEqual(dropped(b, run(lambda h: h.avg_balance("total_assets", "VJC", 2023))), ())
        self.assertEqual(dropped(b, run(lambda h: h.fact("total_assets", "VJC", 2023, "closing"))),
                         (e("total_assets", y=2022),))

    def test_full_key_identity_and_sorted_output(self):
        trace = run(lambda h: h.fact("net_revenue", "VJC", 2023, "flow", S))  # the separate key only
        b = {e("net_revenue", "HPG"), e("net_revenue"), e("net_revenue", s=S), e("net_revenue", y=2022)}
        self.assertEqual(dropped(b, trace), (e("net_revenue", "HPG"), e("net_revenue", y=2022), e("net_revenue")))
        for name, code in (("other scope", lambda h: h.metric("net_margin", "VJC", 2023, S)),
                           ("other year", lambda h: h.metric("net_margin", "VJC", 2022)),
                           ("other ticker", lambda h: h.metric("net_margin", "HPG", 2023))):
            with self.subTest(f"a derived node's own metric step, {name}"):
                self.assertEqual(dropped({e("net_margin")}, run(code)), (e("net_margin"),))


class SelectionExceptionTest(unittest.TestCase):
    def test_unneeded_evidence_excluded_through_argmax_passes(self):
        def code(h):
            best = h.argmax(by_ticker(h))                  # VJC: 300 > 200
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code)), ())

    def test_exclusion_with_if_is_blocked_known_false_refusal(self):
        def code(h):
            pat = by_ticker(h)
            best = "VJC" if pat["VJC"] > pat["HPG"] else "HPG"
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))

    def test_wrong_direction_argmin_passes_recorded_as_l2(self):  # never claimed as caught
        def code(h):
            worst = h.argmin(by_ticker(h))                 # HPG; the question asked for the largest
            return h.answer(h.metric("net_revenue", worst, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code)), ())

    def test_wrong_key_value_on_excluded_key_is_blocked(self):
        def code(h):
            pat = by_ticker(h)
            pat["HPG"] = h.metric("profit_after_tax", "HPG", 2022)  # HPG's 2022 value under its 2023 label
            best = h.argmax(pat)
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))

    def test_wrong_key_value_on_kept_key_is_blocked(self):  # condition 2, in a step that supports an exception
        def code(h):
            pat = by_ticker(h)
            pat["VJC"] = h.metric("profit_after_tax", "HPG", 2022) + h.metric("profit_after_tax", "VJC", 2022)
            best = h.argmax(pat)                           # VJC (250 > 200), under a value no evaluation gave
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))

    def test_equal_value_collision_passes_recorded_as_l3(self):
        collide = [f for f in FACTS if (f.metric_id, f.ticker, f.fiscal_year, f.scope)
                   != ("profit_after_tax", "VJC", 2022, C)] + [fact("profit_after_tax", 300, "VJC", 2022)]

        def code(h):
            pat = {"VJC": h.metric("profit_after_tax", "VJC", 2022),  # mislabelled, equal to the 2023 value
                   "HPG": h.metric("profit_after_tax", "HPG", 2023)}
            h.metric("profit_after_tax", "VJC", 2023)
            best = h.argmax(pat)
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code, collide)), ())

    def test_mislabel_in_step_supporting_no_exception_passes_l3(self):  # the check is not invoked
        def code(h):
            pat = by_ticker(h)
            pat["HPG"] = h.metric("profit_after_tax", "HPG", 2022)
            h.argmax(pat)
            return [h.metric("net_revenue", t, 2023) for t in ("VJC", "HPG")]
        self.assertEqual(dropped(TARGETS, run(code)), ())

    def test_context_mismatch_other_year_or_scope_is_blocked(self):
        for name, kwargs, excluded in (("other year", {"year": 2022}, "VJC"),  # 2022: HPG 150 > VJC 100
                                       ("other scope", {"scope": S}, "HPG")):  # separate: VJC 50 > HPG 40
            with self.subTest(name):
                def code(h, kwargs=kwargs):
                    best = h.argmax(by_ticker(h, **kwargs))
                    return h.answer(h.metric("net_revenue", best, 2023), "ty")
                self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", excluded),))

    def test_entity_axis_selection_passes(self):  # filter_by over a ticker-keyed mapping of one year and scope
        def code(h):
            kept = h.filter_by(by_ticker(h, "roa"), ">", h.percent(5))  # VJC 6.7 %, HPG 2.4 %
            return h.answer(h.metric("net_revenue", next(iter(kept)), 2023), "ty")
        trace = run(code)
        self.assertEqual(dropped(TARGETS, trace), ())
        with self.subTest("an element of another year is outside the fixed context"):
            self.assertEqual(dropped(TARGETS | {e("profit_after_tax", "HPG", 2022)}, trace),
                             (e("profit_after_tax", "HPG", 2022),))

    def test_kept_candidate_is_not_excused(self):
        def code(h):
            h.filter_by(by_ticker(h), ">", h.money(0, "dong"))  # both kept
            return h.metric("net_revenue", "VJC", 2023)
        self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))

    def test_temporal_axis_selection_passes(self):  # argmax over a year-keyed mapping of one ticker and scope
        def code(h):
            best = h.argmax(by_year(h))                    # 2023: 300 > 100
            return h.answer(h.metric("net_revenue", "VJC", best), "ty")
        years = {e("net_revenue"), e("net_revenue", y=2022)}
        self.assertEqual(dropped(years, run(code)), ())
        with self.subTest("a dropped element of another ticker is outside the fixed context"):
            self.assertEqual(dropped(years | {e("net_revenue", "HPG", 2022)}, run(code)),
                             (e("net_revenue", "HPG", 2022),))

    def test_year_keyed_values_from_other_ticker_or_scope_blocked(self):
        years = {e("net_revenue"), e("net_revenue", y=2022)}
        for name, kwargs in (("other ticker", {"ticker": "HPG"}), ("other scope", {"scope": S})):
            with self.subTest(name):
                def code(h, kwargs=kwargs):
                    best = h.argmax(by_year(h, **kwargs))  # 2023 in both
                    return h.answer(h.metric("net_revenue", "VJC", best), "ty")
                self.assertEqual(dropped(years, run(code)), (e("net_revenue", y=2022),))

    def test_mixed_or_string_year_keys_have_no_axis(self):
        years = {e("net_revenue"), e("net_revenue", y=2022)}
        for name, keys in (("string years", ("2022", "2023")), ("mixed", ("VJC", 2022))):
            with self.subTest(name):
                def code(h, keys=keys):
                    values = [h.metric("profit_after_tax", "VJC", y) for y in (2022, 2023)]
                    h.argmax(dict(zip(keys, values)))
                    return h.metric("net_revenue", "VJC", 2023)
                self.assertEqual(dropped(years, run(code)), (e("net_revenue", y=2022),))
        with self.subTest("a correctly evaluated year outside Y_q"):
            def code(h):
                h.argmax(by_year(h, years=(2021, 2022, 2023)))  # 2023
                return h.metric("net_revenue", "VJC", 2023)
            self.assertEqual(dropped(years, run(code)), (e("net_revenue", y=2022),))
        with self.subTest("a correctly evaluated ticker outside T_q"):
            def code(h):
                best = h.argmax(by_ticker(h, tickers=("VJC", "HPG", "FPT")))  # VJC 300 > HPG 200 > FPT 100
                return h.metric("net_revenue", best, 2023)
            self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))

    # --- review M1: a fact() read of a leaf of M_q is a recorded evaluation of that node ------------
    def test_fact_selection_is_excused_like_the_metric_selection(self):
        for name, read in (("fact()", lambda h, t: h.fact("profit_after_tax", t, 2023)),
                           ("fact() with explicit period and scope", lambda h, t: h.fact("profit_after_tax", t, 2023,
                                                                                         "flow", C)),
                           ("metric()", lambda h, t: h.metric("profit_after_tax", t, 2023))):
            with self.subTest(name):
                def code(h, read=read):
                    best = h.argmax({t: read(h, t) for t in ("VJC", "HPG")})  # VJC
                    return h.answer(h.metric("net_revenue", best, 2023), "ty")
                self.assertEqual(dropped(TARGETS, run(code)), ())
        with self.subTest("temporal axis, fact()"):
            def code(h):
                best = h.argmax({y: h.fact("profit_after_tax", "VJC", y) for y in (2022, 2023)})  # 2023
                return h.answer(h.metric("net_revenue", "VJC", best), "ty")
            self.assertEqual(dropped({e("net_revenue"), e("net_revenue", y=2022)}, run(code)), ())

    def test_fact_selection_with_mismatched_identity_scope_period_value_or_dimension_is_blocked(self):
        hpg = {"other ticker": lambda h: h.fact("profit_after_tax", "FPT", 2023),
               "other year": lambda h: h.fact("profit_after_tax", "HPG", 2022),
               "other scope": lambda h: h.fact("profit_after_tax", "HPG", 2023, "flow", S),
               "other value": lambda h: h.fact("profit_after_tax", "HPG", 2023) + h.money(1, "dong")}
        for name, read in hpg.items():
            with self.subTest(name):
                def code(h, read=read):
                    best = h.argmax({"VJC": h.fact("profit_after_tax", "VJC", 2023), "HPG": read(h)})  # VJC
                    return h.answer(h.metric("net_revenue", best, 2023), "ty")
                self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))
        with self.subTest("other dimension (equal number, ratio)"):
            def code(h):
                best = h.argmax({t: h.fact("profit_after_tax", t, 2023) / h.money(1, "dong") for t in ("VJC", "HPG")})
                return h.answer(h.metric("net_revenue", best, 2023), "ty")
            self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue", "HPG"),))
        with self.subTest("leaf outside M_q (node identity)"):
            def code(h):
                best = h.argmax({t: h.fact("profit_after_tax", t, 2023) for t in ("VJC", "HPG")})
                return h.answer(h.metric("net_revenue", best, 2023), "ty")
            no_pat = Obligations(OB.tickers, OB.years, OB.metrics - {"profit_after_tax"}, OB.scopes, OB.periods,
                                 OB.inherited)
            self.assertEqual(dropped(TARGETS, run(code), no_pat), (e("net_revenue", "HPG"),))
        with self.subTest("a period kind that is not the leaf's"):
            flows = FACTS + [Fact("total_assets", t, 2023, C, "flow", Quantity(D(v), Dimension.MONEY),
                                  FactSource(f"flow-{t}", "d1", 1, "total_assets", str(v), "VND", D(1)))
                             for t, v in (("VJC", 5000), ("HPG", 9000))]

            def code(h):
                best = h.argmax({t: h.fact("total_assets", t, 2023, "flow") for t in ("VJC", "HPG")})  # HPG
                return h.answer(h.metric("net_revenue", best, 2023), "ty")
            self.assertEqual(dropped(TARGETS, run(code, flows)), (e("net_revenue"),))

    def test_an_avg_balance_result_is_not_an_evaluation_of_the_node(self):  # an average of y and y-1, not total_assets(y)
        def code(h):
            best = h.argmax({t: h.avg_balance("total_assets", t, 2023) for t in ("VJC", "HPG")})  # HPG 8500 > 4500
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        self.assertEqual(dropped(TARGETS, run(code)), (e("net_revenue"),))

    def test_a_cross_check_result_is_never_an_evaluation(self):
        facts = [f for f in FACTS if f.metric_id != "gross_profit_reported"] + [fact("gross_profit_reported", 450)]

        def code(h):
            h.metric("gross_profit", "VJC", 2023)  # 450 from the reported line; cross_check: 1000 - 600 = 400
            best = h.argmax({"VJC": h.money(400, "dong"), "HPG": h.metric("profit_after_tax", "HPG", 2023)})  # VJC
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        trace = run(code, facts)
        self.assertEqual([s.result for s in trace.steps if s.helper == "cross_check"], ["400 money"])
        self.assertEqual(dropped({e("net_revenue", "HPG")}, trace), (e("net_revenue", "HPG"),))

    # --- review M2: numeric equality, exact dimension --------------------------------------------
    def test_equal_values_in_other_decimal_representations_match(self):
        for factor, divisor in ((D("1.0"), 1), (D("1.000"), 1), (D("1E+1"), 10)):  # 300.0, 300.000, 3.0E+2
            with self.subTest(factor=str(factor)):
                def code(h, factor=factor, divisor=divisor):
                    best = h.argmax({t: h.metric("profit_after_tax", t, 2023) * factor / divisor
                                     for t in ("VJC", "HPG")})
                    return h.answer(h.metric("net_revenue", best, 2023), "ty")
                trace = run(code)
                rendered = [str(v.value) for _, v in next(s for s in trace.steps if s.helper == "argmax").args[0]]
                self.assertNotEqual(rendered, ["300", "200"])  # another representation than the evaluations'
                self.assertEqual(dropped(TARGETS, trace), ())

    def test_unequal_values_are_not_matched_even_below_float_precision(self):
        def code(h):
            pat = by_ticker(h)
            pat["VJC"] = pat["VJC"] + h.money(D("1E-19"), "dong")  # 300.0000000000000000001: float() would call it 300
            best = h.argmax(pat)
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        trace = run(code)
        value = next(s for s in trace.steps if s.helper == "argmax").args[0][0][1]
        self.assertEqual(float(value.value), 300.0)
        self.assertEqual(dropped(TARGETS, trace), (e("net_revenue", "HPG"),))

    def test_equal_number_of_another_dimension_is_not_matched(self):
        def code(h):
            best = h.argmax({t: h.metric("profit_after_tax", t, 2023) / h.money(1, "dong") for t in ("VJC", "HPG")})
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        trace = run(code)
        self.assertEqual({v.dimension for _, v in next(s for s in trace.steps if s.helper == "argmax").args[0]},
                         {Dimension.RATIO})
        self.assertEqual(dropped(TARGETS, trace), (e("net_revenue", "HPG"),))

    # --- review M3: integral Decimal year keys, as the helpers read years ------------------------
    def test_decimal_year_keys_match_int_year_keys(self):  # D3: a year literal in generated code is a Decimal
        years = {e("net_revenue"), e("net_revenue", y=2022)}
        for name, keys in (("int (range())", (2022, 2023)), ("Decimal literals", (D(2022), D(2023))),
                           ("integral Decimal with exponent", (D("2022.0"), D("2.023E+3")))):
            with self.subTest(name):
                def code(h, keys=keys):
                    best = h.argmax({k: h.metric("profit_after_tax", "VJC", k) for k in keys})  # the 2023 key
                    return h.answer(h.metric("net_revenue", "VJC", best), "ty")
                self.assertEqual(dropped(years, run(code)), ())

                def kept(h, keys=keys):
                    h.filter_by({k: h.metric("profit_after_tax", "VJC", k) for k in keys}, ">", h.money(200, "dong"))
                    return h.metric("net_revenue", "VJC", 2023)
                self.assertEqual(dropped(years, run(kept)), ())
                self.assertEqual(dropped(years | {e("net_revenue", "HPG", 2022)}, run(code)),
                                 (e("net_revenue", "HPG", 2022),))  # still one ticker's fixed context

    def test_non_integral_boolean_string_mixed_or_out_of_context_year_keys_have_no_axis(self):
        years = {e("net_revenue"), e("net_revenue", y=2022)}
        for name, keys in (("fractional Decimal", (D("2022.5"), D(2023))), ("booleans", (False, True)),
                           ("strings", ("2022", "2023")), ("mixed axes", ("VJC", D(2023))),
                           ("Decimal outside Y_q", (D(2021), D(2023)))):
            with self.subTest(name):
                def code(h, keys=keys):
                    h.argmax(dict(zip(keys, (h.metric("profit_after_tax", "VJC", y) for y in (2022, 2023)))))
                    return h.metric("net_revenue", "VJC", 2023)
                self.assertEqual(dropped(years, run(code)), (e("net_revenue", y=2022),))

    def test_selection_metric_outside_m_q_supports_no_exception(self):  # L5: mapped by the LLM
        def code(h):
            best = h.argmax(by_ticker(h, "total_assets"))  # HPG
            return h.answer(h.metric("net_revenue", best, 2023), "ty")
        no_assets = Obligations(OB.tickers, OB.years, OB.metrics - {"total_assets"}, OB.scopes, OB.periods,
                                OB.inherited)
        self.assertEqual(dropped(TARGETS, run(code)), ())
        self.assertEqual(dropped(TARGETS, run(code), no_assets), (e("net_revenue"),))


YEARS = {e("net_revenue"), e("net_revenue", y=2022)}
PROGRAMS = {  # name: (B, generated code, dropped); each passes the shared gates
    "fact() selection": (TARGETS, """
def solution():
    best = argmax({t: fact("profit_after_tax", t, 2023) for t in ["VJC", "HPG"]})
    return answer(metric("net_revenue", best, 2023), "ty")
""", ()),
    "metric() selection": (TARGETS, """
def solution():
    best = argmax({t: metric("profit_after_tax", t, 2023) for t in ["VJC", "HPG"]})
    return answer(metric("net_revenue", best, 2023), "ty")
""", ()),
    "equal value, other exponent": (TARGETS, """
def solution():
    best = argmax({t: metric("profit_after_tax", t, 2023) * 1.0 for t in ["VJC", "HPG"]})
    return answer(metric("net_revenue", best, 2023), "ty")
""", ()),
    "year literals (Decimal keys)": (YEARS, """
def solution():
    best = argmax({2022: metric("profit_after_tax", "VJC", 2022), 2023: metric("profit_after_tax", "VJC", 2023)})
    return answer(metric("net_revenue", "VJC", best), "ty")
""", ()),
    "range() years (int keys)": (YEARS, """
def solution():
    best = argmax({y: metric("profit_after_tax", "VJC", y) for y in range(2022, 2024)})
    return answer(metric("net_revenue", "VJC", best), "ty")
""", ()),
    "year literals, values of another ticker": (YEARS, """
def solution():
    best = argmax({2022: metric("profit_after_tax", "HPG", 2022), 2023: metric("profit_after_tax", "HPG", 2023)})
    return answer(metric("net_revenue", "VJC", best), "ty")
""", (e("net_revenue", y=2022),)),
    "omission without selection": (TARGETS, """
def solution():
    return answer(metric("net_revenue", "VJC", 2023), "ty")
""", (e("net_revenue", "HPG"),)),
}


class SandboxEndToEndTest(unittest.TestCase):
    """Generated code through the real sandbox (D3: literals become Decimals) and the shared gates, then G1."""

    def test_programs_that_pass_the_shared_gates(self):
        facts = FactSet(FACTS)
        for name, (b, code, expected) in PROGRAMS.items():
            with self.subTest(name):
                result = sandbox.run(code, TREE, facts, CONTEXT, timeout=10)
                self.assertIsInstance(result, sandbox.ExecutionResult, result)
                self.assertTrue(run_gates(code, result, TREE, facts, CONTEXT).passed)
                self.assertEqual(dropped(b, result.trace), expected)
                if name.startswith("year literals"):
                    keys = next(st for st in result.trace.steps if st.helper == "argmax").args[0]
                    self.assertEqual({type(k).__name__ for k, _ in keys}, {"Decimal"})


if __name__ == "__main__":
    unittest.main()
