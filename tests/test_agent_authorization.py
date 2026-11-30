"""Authorized evidence set A, effective context and obligations (spec §6.1-§6.3; §11.8 rows, regime R0)."""

import unittest
from types import MappingProxyType

from src.agent.authorization import (
    EffectiveContext,
    Obligations,
    authorized_keys,
    dropped_inherited,
    effective_context,
    obligations,
)
from src.agent.gather import Gatherer
from src.agent.metrics import MetricMapping, map_metrics
from src.agent.types import DataNeed
from src.query_paraphrase import QATurn, QueryPlan
from src.query_paraphrase.validator import AcceptedContext, accepted_context
from tests.test_query_validation import LAYER, REGISTRY, SETTINGS, plan, sq

TREE, TEMPLATES = LAYER.tree, LAYER.templates
SCOPE = "consolidated"


def key(leaf, year, ticker="VJC", scope=SCOPE):
    return (leaf, ticker, year, scope)


def no_llm(prompt, schema):
    raise AssertionError("authorization makes no LLM call")


def context(tickers=("VJC",), years=(), intervals=(), metrics=(), scopes=(SCOPE,), periods=()):
    return EffectiveContext(frozenset(tickers), frozenset(years), tuple(intervals), frozenset(metrics),
                            frozenset(scopes), frozenset(periods))


def keys_for(*subqueries, ctx=None, nodes=None):
    """A over a hand-built plan; ``nodes`` maps subquery id -> node id (default: the subquery's metric)."""
    p = QueryPlan.model_validate(plan("q", *subqueries))
    nodes = nodes or {}
    mappings = tuple(MetricMapping(s.id, nodes.get(s.id, s.metric), "catalog") for s in p.subqueries)
    return authorized_keys(p, mappings, ctx or context(), TREE, TEMPLATES, SCOPE)


def accept(question, raw, history=None) -> tuple[QueryPlan, AcceptedContext]:
    accepted = accepted_context(raw, question, history, registry=REGISTRY, settings=SETTINGS, semantic=LAYER)
    assert accepted is not None, "the plan must validate"
    return QueryPlan.model_validate(raw), accepted


def validated_keys(question, raw, history=None):
    p, accepted = accept(question, raw, history)
    mappings, _ = map_metrics(p, LAYER, no_llm)
    ctx = effective_context(question, accepted, SCOPE)
    return authorized_keys(p, mappings, ctx, TREE, TEMPLATES, SCOPE), ctx, accepted


HISTORY_VJC_2022 = [QATurn(question="Doanh thu thuần của VJC năm 2022 là bao nhiêu?")]
Q_FOLLOW_UP = "Còn năm 2023 của công ty đó?"
INHERITING = plan(Q_FOLLOW_UP, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0}))


class AuthorizedKeysTest(unittest.TestCase):
    # --- pass 1 and the constraints -----------------------------------------------------------
    def test_base_year_is_authorized(self):
        q = "Doanh thu thuần của VJC năm 2023 là bao nhiêu?"
        a, _, _ = validated_keys(q, plan(q, sq(ticker="VJC", year=2023, metric="net_revenue")))
        self.assertEqual(a, frozenset({key("net_revenue", 2023)}))

    def test_ticker_outside_context_is_excluded(self):
        self.assertEqual(keys_for(sq(ticker="HPG", year=2023, metric="net_revenue")), frozenset())
        both = keys_for(sq("q1", ticker="HPG", year=2023, metric="net_revenue"),
                        sq("q2", ticker="VJC", year=2023, metric="net_revenue"))
        self.assertEqual(both, frozenset({key("net_revenue", 2023)}))

    def test_scope_is_never_widened(self):
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="net_revenue", scope="separate")), frozenset())
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="net_revenue")),
                         frozenset({key("net_revenue", 2023)}))  # no scope: the default
        separate = context(scopes=("separate",))
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="net_revenue", scope="separate"), ctx=separate),
                         frozenset({key("net_revenue", 2023, scope="separate")}))
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="net_revenue"), ctx=separate), frozenset())

    def test_inapplicable_or_unmapped_nodes_authorize_nothing(self):
        bank = context(tickers=("ACB",))
        self.assertEqual(keys_for(sq(ticker="ACB", year=2022, metric="gross_margin"), ctx=bank), frozenset())
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric_text="chỉ số hạnh phúc")), frozenset())
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="net_revenue"), nodes={"q1": None}), frozenset())

    def test_no_cartesian_expansion_across_subqueries(self):
        q = "Doanh thu thuần của VJC năm 2022 và HPG năm 2023?"
        a, ctx, _ = validated_keys(q, plan(q, sq("q1", ticker="VJC", year=2022, metric="net_revenue"),
                                           sq("q2", ticker="HPG", year=2023, metric="net_revenue")))
        self.assertEqual((ctx.tickers, ctx.years), (frozenset({"VJC", "HPG"}), frozenset({2022, 2023})))
        self.assertEqual(a, frozenset({key("net_revenue", 2022), key("net_revenue", 2023, "HPG")}))

    # --- pass 2: stated intervals (D1), no +-1 under R0 ------------------------------------------
    def test_stated_range_years_are_authorized(self):
        q = "Doanh thu thuần của VJC từ năm 2020 đến năm 2022 là bao nhiêu?"
        a, ctx, _ = validated_keys(q, plan(q, *(sq(f"q{y}", ticker="VJC", year=y, metric="net_revenue")
                                                for y in (2020, 2021, 2022))))
        self.assertEqual(ctx.intervals, ((2020, 2022),))
        self.assertEqual(a, frozenset(key("net_revenue", y) for y in (2020, 2021, 2022)))
        with self.subTest("a metric planned for one year of the interval gets every year of it"):
            ranged = context(intervals=((2020, 2022),))
            self.assertEqual(keys_for(sq(ticker="VJC", year=2021, metric="cost_of_goods_sold"), ctx=ranged),
                             frozenset(key("cost_of_goods_sold", y) for y in (2020, 2021, 2022)))

    def test_interval_boundaries(self):
        ranged = context(intervals=((2020, 2022),))
        for year, expected in ((2020, {2020, 2021, 2022}), (2022, {2020, 2021, 2022}), (2019, {2019}),
                               (2023, {2023})):
            with self.subTest(year=year):
                self.assertEqual(keys_for(sq(ticker="VJC", year=year, metric="net_revenue"), ctx=ranged),
                                 frozenset(key("net_revenue", y) for y in expected))
        with self.subTest("a reversed pair contains no year"):
            reversed_ = context(intervals=((2023, 2021),))
            self.assertEqual(keys_for(sq(ticker="VJC", year=2022, metric="net_revenue"), ctx=reversed_),
                             frozenset({key("net_revenue", 2022)}))

    def test_pass_2_runs_once(self):
        chained = context(intervals=((2018, 2020), (2020, 2022)))  # 2020 is in both; only 2022's interval applies
        self.assertEqual(keys_for(sq(ticker="VJC", year=2022, metric="net_revenue"), ctx=chained),
                         frozenset(key("net_revenue", y) for y in (2020, 2021, 2022)))

    def test_plus_or_minus_one_is_not_authorized_under_r0(self):  # flow leaf at y-1 outside A
        a = keys_for(sq(ticker="VJC", year=2023, metric="net_revenue"), ctx=context(years=(2023,)))
        self.assertNotIn(key("net_revenue", 2022), a)
        self.assertNotIn(key("net_revenue", 2024), a)

    # --- pass 3: formula dependencies and the avg_balance prior-year key ------------------------
    def test_nested_offset_roe_prior_equity_is_authorized(self):  # owners_equity y-1
        q = "ROE của VJC năm 2023 là bao nhiêu?"
        a, _, _ = validated_keys(q, plan(q, sq(ticker="VJC", year=2023, metric="roe")))
        self.assertEqual(a, frozenset({key("profit_after_tax", 2023), key("owners_equity", 2023),
                                       key("owners_equity", 2022)}))

    def test_avg_balance_prior_closing_key_is_authorized(self):
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="owners_equity")),
                         frozenset({key("owners_equity", 2023), key("owners_equity", 2022)}))
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="liabilities_to_equity")),
                         frozenset({key("owners_equity", y) for y in (2023, 2022)}
                                   | {key("liabilities", y) for y in (2023, 2022)}))
        self.assertEqual(keys_for(sq(ticker="VJC", year=2023, metric="gross_margin")),  # flow leaves: no y-1
                         frozenset({key("gross_profit_reported", 2023), key("cost_of_goods_sold", 2023),
                                    key("net_revenue", 2023)}))

    def test_year_minus_two_is_not_authorized(self):
        roe = keys_for(sq(ticker="VJC", year=2023, metric="roe"))
        self.assertNotIn(key("owners_equity", 2021), roe)  # an offset leaf gets no avg_balance offset
        turnover = keys_for(sq(ticker="VJC", year=2023, metric="asset_turnover"))
        self.assertEqual({k[2] for k in turnover if k[0] == "total_assets"}, {2023, 2022})

    def test_pass_3_keys_equal_the_gatherer_expansion_plus_the_closing_prior_year(self):
        g = Gatherer(TREE, TEMPLATES, lambda locator: None, None, 6, SCOPE)
        for node in ("roe", "roa", "gross_margin", "days_inventory", "quick_ratio", "interest_coverage"):
            with self.subTest(node=node):
                a = keys_for(sq(ticker="VJC", year=2023, metric=node))
                expansion = set(g.need_keys(DataNeed(node, "VJC", 2023)))
                self.assertLessEqual(expansion, a)
                extra = a - expansion
                self.assertTrue(all(k[2] == 2022 and key(k[0], 2023) in expansion
                                    and TREE.leaf(k[0], "corporate").period_kind == "closing" for k in extra))

    # --- effective context and inheritance ------------------------------------------------------
    def test_inherited_ticker_is_in_a_and_in_t_q(self):
        a, ctx, accepted = validated_keys(Q_FOLLOW_UP, INHERITING, HISTORY_VJC_2022)
        self.assertIn("VJC", ctx.tickers)
        self.assertEqual(a, frozenset({key("net_revenue", 2023)}))
        ob = obligations(ctx, accepted)
        self.assertIn("VJC", ob.tickers)
        self.assertEqual(ob.inherited["ticker"], frozenset({"VJC"}))

    def test_bare_follow_up_metric_is_in_a_and_in_m_q(self):
        history = [QATurn(question="Doanh thu thuần của VJC năm 2023 là bao nhiêu?")]
        q = "Còn HPG thì sao?"
        a, ctx, accepted = validated_keys(q, plan(q, sq(ticker="HPG", year=2023, metric="net_revenue",
                                                        refs={"year": 0, "metric": 0})), history)
        self.assertEqual(a, frozenset({key("net_revenue", 2023, "HPG")}))
        ob = obligations(ctx, accepted)
        self.assertEqual((ob.tickers, ob.years, ob.metrics), (frozenset({"HPG"}), frozenset({2023}),
                                                              frozenset({"net_revenue"})))
        self.assertNotIn("VJC", ctx.tickers)  # the turn's ticker is not referenced

    def test_unreferenced_history_contributes_nothing(self):
        history = [QATurn(question="Doanh thu thuần của HPG năm 2022 là bao nhiêu?")]
        q = "Doanh thu thuần của VJC năm 2023 là bao nhiêu?"
        a, ctx, accepted = validated_keys(q, plan(q, sq(ticker="VJC", year=2023, metric="net_revenue")), history)
        self.assertEqual((ctx.tickers, ctx.years), (frozenset({"VJC"}), frozenset({2023})))
        self.assertEqual(a, frozenset({key("net_revenue", 2023)}))
        self.assertEqual(dict(obligations(ctx, accepted).inherited), {})
        with self.subTest("a reference outside the retained window is rejected by the validator"):
            filler = [QATurn(question=f"Doanh thu thuần của VJC năm {y} là bao nhiêu?") for y in (2019, 2020, 2021)]
            old = [QATurn(question="Doanh thu thuần của HPG năm 2022 là bao nhiêu?")] + filler * SETTINGS.max_history_turns
            follow = plan(Q_FOLLOW_UP, sq(ticker="HPG", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0}))
            self.assertIsNone(accepted_context(follow, Q_FOLLOW_UP, old, registry=REGISTRY, settings=SETTINGS,
                                               semantic=LAYER))

    def test_effective_context_fields(self):
        q = "Chỉ số hạnh phúc của VJC năm 2023 là bao nhiêu?"
        _, accepted = accept(q, plan(q, sq(ticker="VJC", year=2023, metric_text="chỉ số hạnh phúc")))
        ctx = effective_context(q, accepted, SCOPE)
        self.assertEqual(ctx.metrics, frozenset())  # free-text metric_text authorizes nothing
        self.assertEqual((ctx.tickers, ctx.years, ctx.scopes, ctx.intervals), (frozenset({"VJC"}), frozenset({2023}),
                                                                                frozenset({SCOPE}), ()))
        q = "Doanh thu thuần báo cáo riêng của VJC năm 2023?"
        _, accepted = accept(q, plan(q, sq(ticker="VJC", year=2023, metric="net_revenue", scope="separate")))
        self.assertEqual(effective_context(q, accepted, SCOPE).scopes, frozenset({"separate"}))  # never widened

    def test_obligations_use_forcing_tickers_and_no_default_scope(self):
        accepted = AcceptedContext(
            facts=MappingProxyType({"ticker": frozenset(), "ticker_support": frozenset({"VJC"}),
                                    "year": frozenset({2023}), "metric": frozenset({"net_revenue"}),
                                    "scope": frozenset(), "period": frozenset(), "unit": frozenset()}),
            inherited=MappingProxyType({("unit", 0): frozenset({"billion_vnd"})}))
        ctx = effective_context("x", accepted, SCOPE)
        ob = obligations(ctx, accepted)
        self.assertIsInstance(ob, Obligations)
        self.assertEqual((ctx.tickers, ob.tickers), (frozenset({"VJC"}), frozenset()))
        self.assertEqual((ctx.scopes, ob.scopes), (frozenset({SCOPE}), frozenset()))
        self.assertEqual(dict(ob.inherited), {})  # a unit is no obligation (§6.3)

    # --- obligations across replans ---------------------------------------------------------------
    def test_replan_dropping_an_inherited_ticker_or_metric_is_reported(self):
        first_plan, first = accept(Q_FOLLOW_UP, INHERITING, HISTORY_VJC_2022)
        ob = obligations(effective_context(Q_FOLLOW_UP, first, SCOPE), first)
        self.assertEqual(dropped_inherited(ob, first_plan, first), ())
        drops_metric = plan(Q_FOLLOW_UP, sq(ticker="VJC", year=2023, refs={"ticker": 0}))
        replan, accepted = accept(Q_FOLLOW_UP, drops_metric, HISTORY_VJC_2022)  # the validator accepts it
        self.assertEqual(dropped_inherited(ob, replan, accepted), ("metric:net_revenue",))
        with self.subTest("a ticker no longer inherited (the validator rejects this plan itself)"):
            no_refs = AcceptedContext(facts=first.facts, inherited=MappingProxyType({}))
            self.assertEqual(dropped_inherited(ob, first_plan, no_refs), ("metric:net_revenue", "ticker:VJC"))
        with self.subTest("inherited but carried by no subquery"):
            other = QueryPlan.model_validate(plan(Q_FOLLOW_UP, sq(ticker="VJC", year=2023, metric="cost_of_goods_sold",
                                                                   refs={"ticker": 0, "metric": 0})))
            self.assertEqual(dropped_inherited(ob, other, first), ("metric:net_revenue",))

    # --- the golden plans ------------------------------------------------------------------------
    def test_every_initial_request_key_of_a_valid_plan_is_in_a(self):  # over the golden plans
        from tests.golden_harness import SCENARIOS

        g = Gatherer(TREE, TEMPLATES, lambda locator: None, None, 6, SCOPE)
        checked = []
        for name, build in SCENARIOS.items():
            scenario = build()
            raw = scenario.replies[0] if scenario.replies else None
            if not isinstance(raw, QueryPlan) or any(s.metric is None for s in raw.subqueries):
                continue
            accepted = accepted_context(raw, scenario.question, list(scenario.qa_history), registry=REGISTRY,
                                        settings=SETTINGS, semantic=LAYER)
            if accepted is None:
                continue
            mappings, _ = map_metrics(raw, LAYER, no_llm)
            a = authorized_keys(raw, mappings, effective_context(scenario.question, accepted, SCOPE), TREE,
                                TEMPLATES, SCOPE)
            nodes = {m.subquery_id: m.node_id for m in mappings}
            initial = {k for s in raw.subqueries
                       for k in g.need_keys(DataNeed(nodes[s.id], s.ticker, s.year, s.scope))}
            with self.subTest(scenario=name):
                self.assertLessEqual(initial, a)
            checked.append(name)
        self.assertTrue({"lookup", "change", "roe", "facts_missing", "locator_skipped"} <= set(checked), checked)


if __name__ == "__main__":
    unittest.main()
