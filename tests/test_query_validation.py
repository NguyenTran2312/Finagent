import copy
import json
from pathlib import Path
import unicodedata
import unittest

from pydantic import BaseModel, ConfigDict

from config.settings import ParaphraseSettings
from src.calculation.metric_tree import TEMPLATES, MetricTree
from src.preprocess.cleaner import fold_text
from src.query_paraphrase.entities import EntityRegistry
from src.query_paraphrase.schemas import QATurn, QueryPlan, Subquery
from src.query_paraphrase.paraphraser import QueryParaphraser
from src.query_paraphrase.validator import (AcceptedContext, _facts, _validated, accepted_context,
                                            prepare_history, validate_plan)
from src.semantic import default_layer


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = EntityRegistry.from_csv(ROOT / "data" / "code_stock.csv")
SETTINGS = ParaphraseSettings()
LAYER = default_layer()
LABELS = {term.id: term.labels[0] for term in LAYER.metric_vocabulary()}
SCOPE_TEXT = {"consolidated": "báo cáo hợp nhất", "separate": "báo cáo riêng", None: None}
Q_VJC = "Doanh thu VJC năm 2023 là bao nhiêu?"


def sq(sid="q1", *, ticker=None, year=None, metric=None, metric_text=None, scope=None,
       period=None, unit=None, company_name=None, refs=None, search=None, question=None):
    """Subquery payload whose texts are derived from its own metadata unless overridden."""
    parts = (LABELS.get(metric) or metric_text, ticker, year, period, SCOPE_TEXT[scope], unit)
    text = " ".join(str(part) for part in parts if part) or "Thông tin tài chính"
    return {"id": sid, "question": question or text + "?", "search_query": search or text,
            "ticker": ticker, "company_name": company_name, "year": year, "period": period,
            "scope": scope, "metric": metric, "metric_text": metric_text, "unit": unit,
            "context_refs": refs or {}}


def plan(question, *subqueries, operation="lookup", description=None, relationships=()):
    return {"original_question": question, "operation": operation,
            "operation_description": description, "subqueries": list(subqueries),
            "relationships": list(relationships)}


def run(raw, question, history=None, *, registry=REGISTRY, settings=SETTINGS):
    return validate_plan(raw, question, history, registry=registry, settings=settings)


class AdapterPlan(BaseModel):
    """Stand-in for a model returned by a structured-output adapter (different class)."""
    model_config = ConfigDict(extra="allow")


class ValidationTestCase(unittest.TestCase):
    def assertValid(self, result):
        self.assertEqual(result.status, "valid", result.issues)
        self.assertIsInstance(result.plan, QueryPlan)
        self.assertEqual(result.issues, [])
        self.assertEqual(result.semantic_status, "not_run")

    def assertRejected(self, result, status, *codes):
        self.assertEqual(result.status, status, result.issues)
        self.assertIsNone(result.plan)
        self.assertEqual(result.semantic_status, "not_run")
        found = {issue.code for issue in result.issues}
        self.assertTrue(found, "non-valid result must explain itself")
        self.assertTrue(set(codes) <= found, f"expected {codes}, got {result.issues}")

    def assertInvalid(self, result, *codes):
        self.assertRejected(result, "invalid", *codes)

    def assertClarify(self, result, *codes):
        self.assertRejected(result, "needs_clarification", *codes)


class StructuralValidationTests(ValidationTestCase):
    def test_simple_lookup_is_valid_as_mapping_json_and_model(self):
        payload = plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue"))
        expected = QueryPlan.model_validate(payload)
        for raw in (payload, json.dumps(payload, ensure_ascii=False), expected):
            with self.subTest(raw_type=type(raw).__name__):
                result = run(raw, Q_VJC)
                self.assertValid(result)
                self.assertEqual(result.plan, expected)
        self.assertIsNot(run(expected, Q_VJC).plan, expected)

    def test_multiple_years_metrics_and_entities_are_valid(self):
        cases = {
            "Doanh thu VJC năm 2022 và 2023": [
                sq("q1", ticker="VJC", year=2022, metric="net_revenue"),
                sq("q2", ticker="VJC", year=2023, metric="net_revenue")],
            "Doanh thu thuần và LNST của VJC năm 2023": [
                sq("q1", ticker="VJC", year=2023, metric="net_revenue"),
                sq("q2", ticker="VJC", year=2023, metric="profit_after_tax")],
            "Doanh thu VJC và HPG năm 2023": [
                sq("q1", ticker="VJC", year=2023, metric="net_revenue"),
                sq("q2", ticker="HPG", year=2023, metric="net_revenue")],
        }
        for question, subqueries in cases.items():
            with self.subTest(question=question):
                self.assertValid(run(plan(question, *subqueries), question))

    def test_duplicate_ids_needs_and_unknown_relationship_ids_are_invalid(self):
        question = "Doanh thu VJC năm 2022 và 2023"
        first = sq("q1", ticker="VJC", year=2022, metric="net_revenue")
        second = sq("q2", ticker="VJC", year=2023, metric="net_revenue")
        self.assertInvalid(run(plan(question, first, dict(second, id="q1")), question),
                           "schema_invalid")
        dangling = plan(question, first, second, relationships=[
            {"kind": "compare", "subquery_ids": ["q1", "q9"], "description": None}])
        self.assertInvalid(run(dangling, question), "schema_invalid")
        repeated = dict(first, id="q3", search_query="  doanh thu  vjc 2022 ")
        result = run(plan(question, first, second, repeated), question)
        self.assertInvalid(result, "duplicate_subquery")
        self.assertIn("q3", {issue.subquery_id for issue in result.issues})

    def test_subquery_limit_defaults_to_eight_and_is_configurable(self):
        question = "Doanh thu VJC từ 2016 đến 2023"
        payload = plan(question, *(sq(f"q{year}", ticker="VJC", year=year, metric="net_revenue")
                                   for year in range(2016, 2024)))
        self.assertValid(run(payload, question))
        self.assertInvalid(run(payload, question, settings=ParaphraseSettings(max_subqueries=7)),
                           "too_many_subqueries")
        question = "Doanh thu VJC từ 2015 đến 2023"
        payload = plan(question, *(sq(f"q{year}", ticker="VJC", year=year, metric="net_revenue")
                                   for year in range(2015, 2024)))
        self.assertInvalid(run(payload, question), "too_many_subqueries")

    def test_original_question_must_match_input(self):
        subquery = sq(ticker="VJC", year=2023, metric="net_revenue")
        self.assertInvalid(run(plan("Doanh thu VJC năm 2022 là bao nhiêu?", subquery), Q_VJC),
                           "original_question_mismatch")
        decomposed = unicodedata.normalize("NFD", Q_VJC)
        self.assertValid(run(plan(decomposed, subquery), Q_VJC))

    def test_malformed_json_markdown_extra_fields_and_types_are_invalid(self):
        payload = plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue"))
        text = json.dumps(payload, ensure_ascii=False)
        for raw in ("không phải JSON", f"```json\n{text}\n```", "Kế hoạch: " + text,
                    text + " xong", ""):
            with self.subTest(raw=raw[:20]):
                self.assertInvalid(run(raw, Q_VJC), "malformed_json")
        extra = copy.deepcopy(payload)
        extra["confidence"] = 0.9
        string_year = copy.deepcopy(payload)
        string_year["subqueries"][0]["year"] = "2023"
        for raw in (extra, string_year, json.dumps(extra), json.dumps(string_year)):
            with self.subTest(raw=str(raw)[:40]):
                self.assertInvalid(run(raw, Q_VJC), "schema_invalid")
        for raw in (None, 42, True, text.encode(), [payload]):
            with self.subTest(raw_type=type(raw).__name__):
                self.assertInvalid(run(raw, Q_VJC), "unsupported_output")

    def test_model_instances_are_revalidated_after_mutation(self):
        payload = plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue"))
        mutated = QueryPlan.model_validate(payload)
        mutated.subqueries[0].year = "2023"
        self.assertInvalid(run(mutated, Q_VJC), "schema_invalid")
        appended = QueryPlan.model_validate(payload)
        appended.subqueries.append(appended.subqueries[0].model_copy())
        self.assertInvalid(run(appended, Q_VJC), "schema_invalid")
        changed = QueryPlan.model_validate(payload)
        changed.subqueries[0].year = 2022
        self.assertInvalid(run(changed, Q_VJC), "invented_year")
        constructed = QueryPlan.model_construct(original_question=Q_VJC, operation="lookup",
                                                operation_description=None, subqueries=[])
        self.assertInvalid(run(constructed, Q_VJC), "schema_invalid")

    def test_adapter_returned_models_are_revalidated_via_model_dump(self):
        payload = plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue"))
        result = run(AdapterPlan(**payload), Q_VJC)
        self.assertValid(result)
        self.assertEqual(result.plan, QueryPlan.model_validate(payload))
        self.assertInvalid(run(AdapterPlan(**payload, confidence="high"), Q_VJC),
                           "schema_invalid")


class PreservationTests(ValidationTestCase):
    def check(self, asked, expected_code, **fields):
        result = run(plan(asked, sq(**fields)), asked)
        if expected_code is None:
            self.assertValid(result)
        else:
            self.assertInvalid(result, expected_code)
            if expected_code.startswith(("invented", "unknown", "metric", "search", "company")):
                self.assertIn("q1", {issue.subquery_id for issue in result.issues
                                     if issue.code == expected_code})
        return result

    def test_omitted_or_invented_ticker_and_year_are_invalid(self):
        cases = [
            (Q_VJC, "missing_ticker", dict(year=2023, metric="net_revenue")),
            ("Doanh thu năm 2023 là bao nhiêu?", "invented_ticker",
             dict(ticker="VJC", year=2023, metric="net_revenue")),
            (Q_VJC, "missing_year", dict(ticker="VJC", metric="net_revenue")),
            (Q_VJC, "invented_year", dict(ticker="VJC", year=2022, metric="net_revenue")),
            (Q_VJC, "unknown_ticker", dict(ticker="ZZZ", year=2023, metric="net_revenue")),
            (Q_VJC, "unknown_ticker", dict(ticker="vjc", year=2023, metric="net_revenue")),
            ("Doanh thu VJC năm 2022 và 2023", "missing_year",
             dict(ticker="VJC", year=2022, metric="net_revenue")),
        ]
        for question, code, fields in cases:
            with self.subTest(question=question, code=code):
                self.check(question, code, **fields)

    def test_recognized_metrics_and_distinct_variants_are_preserved(self):
        cases = [
            (Q_VJC, "missing_metric", dict(ticker="VJC", year=2023)),
            (Q_VJC, "invented_metric", dict(ticker="VJC", year=2023, metric="profit_after_tax")),
            # I2 (F1): "doanh thu" and "doanh thu thuần" are one tree id; the distinct-variant
            # intent is kept by two genuinely distinct tree metrics.
            ("Doanh thu thuần VJC năm 2023", "invented_metric",
             dict(ticker="VJC", year=2023, metric="gross_profit")),
            # I1 (F2, spec 5.5 and 9): the scoped alias implies the consolidated scope.
            ("LNST hợp nhất của VJC năm 2023", "missing_scope",
             dict(ticker="VJC", year=2023, metric="profit_after_tax")),
            ("LNST thuộc cổ đông công ty mẹ VJC năm 2023", "metric_mismatch",
             dict(ticker="VJC", year=2023, metric="profit_after_tax_parent_share",
                  metric_text="LNST")),
            (Q_VJC, "metric_not_normalized",
             dict(ticker="VJC", year=2023, metric_text="doanh thu")),
            (Q_VJC, "unknown_metric", dict(ticker="VJC", year=2023, metric="sales")),
            ("LNST hợp nhất của VJC năm 2023", None,
             dict(ticker="VJC", year=2023, metric="profit_after_tax", scope="consolidated")),
        ]
        for question, code, fields in cases:
            with self.subTest(question=question, code=code):
                self.check(question, code, **fields)

    def test_unknown_metric_keeps_metric_text_without_forcing_catalog(self):
        question = "Vốn lưu động ròng của VJC năm 2023?"
        self.check(question, None, ticker="VJC", year=2023, metric_text="vốn lưu động ròng")
        # I5: "tiền và tương đương tiền" now names cash_and_equivalents; this phrase names none.
        self.check(question, "invented_metric_text", ticker="VJC", year=2023,
                   metric_text="chỉ số hạnh phúc")
        self.check(question, "unknown_metric", ticker="VJC", year=2023,
                   metric="working_capital", metric_text="vốn lưu động ròng")

    def test_explicit_scope_is_preserved_and_never_invented(self):
        deposit = "Lãi tiền gửi năm 2018 của công ty mẹ VJC?"
        fields = dict(ticker="VJC", year=2018, metric_text="lãi tiền gửi")
        self.check(deposit, None, scope="separate", **fields)
        self.check(deposit, "missing_scope", **fields)
        self.check(deposit, "invented_scope", scope="consolidated", **fields)
        consolidated = "Doanh thu hợp nhất VJC năm 2023"
        self.check(consolidated, None, ticker="VJC", year=2023, metric="net_revenue",
                   scope="consolidated")
        self.check(consolidated, "missing_scope", ticker="VJC", year=2023, metric="net_revenue")
        self.check(Q_VJC, "invented_scope", ticker="VJC", year=2023, metric="net_revenue",
                   scope="consolidated")

    def test_parent_share_profit_keeps_scope_null(self):
        question = "LNST thuộc cổ đông công ty mẹ VJC 2023"
        fields = dict(ticker="VJC", year=2023, metric="profit_after_tax_parent_share")
        result = self.check(question, None, **fields)
        self.assertIsNone(result.plan.subqueries[0].scope)
        self.check(question, "invented_scope", scope="separate", **fields)

    def test_explicit_period_is_preserved_and_never_invented(self):
        quarter = "Doanh thu VJC quý 1 năm 2023"
        fields = dict(ticker="VJC", year=2023, metric="net_revenue")
        self.check(quarter, None, period="quý 1", **fields)
        self.check(quarter, None, period="Q1", **fields)
        self.check(quarter, "missing_period", **fields)
        self.check(quarter, "invented_period", period="quý 2", **fields)
        self.check("Doanh thu VJC 6 tháng đầu năm 2023", None, period="6 tháng đầu năm", **fields)
        self.check("Doanh thu lũy kế 9 tháng của VJC năm 2023", None,
                   period="lũy kế 9 tháng", **fields)
        self.check("Doanh thu lũy kế 9 tháng của VJC năm 2023", "missing_period",
                   period="9 tháng", **fields)
        self.check(Q_VJC, "invented_period", period="cả năm", **fields)
        self.check(Q_VJC, "invented_period", period="Q4", **fields)

    def test_explicit_unit_is_preserved_and_never_invented(self):
        question = "Doanh thu VJC năm 2023 là bao nhiêu tỷ đồng?"
        fields = dict(ticker="VJC", year=2023, metric="net_revenue")
        self.check(question, None, unit="tỷ đồng", **fields)
        self.check(question, "missing_unit", **fields)
        self.check(question, "invented_unit", unit="triệu đồng", **fields)
        self.check(Q_VJC, "invented_unit", unit="USD", **fields)
        ratio = "Tỷ lệ LNST trên doanh thu của VJC năm 2023 (%)"
        subqueries = (sq("q1", ticker="VJC", year=2023, metric="profit_after_tax"),
                      sq("q2", ticker="VJC", year=2023, metric="net_revenue"))
        relation = [{"kind": "calculate", "subquery_ids": ["q1", "q2"], "description": None}]
        self.assertValid(run(plan(ratio, *subqueries, operation="calculate",
                                  description="q1 chia q2, đơn vị %", relationships=relation),
                             ratio))
        self.assertInvalid(run(plan(ratio, *subqueries, operation="calculate",
                                    relationships=relation), ratio), "missing_unit")

    def test_metadata_must_not_contradict_search_text(self):
        fields = dict(ticker="VJC", year=2023, metric="net_revenue")
        for override in (dict(search="Doanh thu HPG 2023"), dict(search="Doanh thu VJC 2022"),
                         dict(search="LNST VJC 2023"),
                         dict(search="Doanh thu VJC 2023 báo cáo riêng"),
                         dict(search="Doanh thu VJC quý 2 2023"),
                         dict(question="Doanh thu ZZZ năm 2023?")):
            with self.subTest(override=override):
                self.check(Q_VJC, "search_text_conflict", **fields, **override)
        self.check(Q_VJC, "company_name_mismatch", company_name="CTCP Tập đoàn Hòa Phát",
                   **fields)

    def test_operation_intent_must_match_question(self):
        two_years = (sq("q1", ticker="VJC", year=2022, metric="net_revenue"),
                     sq("q2", ticker="VJC", year=2023, metric="net_revenue"))
        cases = [
            ("So sánh doanh thu VJC năm 2022 và 2023", "compare", "lookup"),
            ("Tăng trưởng doanh thu VJC năm 2023 so với 2022", "calculate", "compare"),
            ("Chênh lệch doanh thu VJC năm 2022 và 2023", "calculate", "lookup"),
            ("Doanh thu VJC năm 2022 cộng năm 2023", "aggregate", "lookup"),
        ]
        for question, right, wrong in cases:
            with self.subTest(question=question):
                self.assertValid(run(plan(question, *two_years, operation=right), question))
                self.assertInvalid(run(plan(question, *two_years, operation=wrong), question),
                                   "operation_mismatch")
        assets = "Tổng tài sản của VJC năm 2023"
        self.check(assets, None, ticker="VJC", year=2023, metric="total_assets",
                   metric_text="tổng tài sản")
        airport = "Doanh thu Tổng Công ty Cảng Hàng không Việt Nam - CTCP năm 2023"
        self.check(airport, None, ticker="ACV", year=2023, metric="net_revenue")
        question = "Doanh thu VJC năm 2022 và 2023"
        lookup_relation = plan(question, *two_years, relationships=[
            {"kind": "compare", "subquery_ids": ["q1", "q2"], "description": None}])
        self.assertInvalid(run(lookup_relation, question), "operation_mismatch")
        single = plan(question, *two_years, operation="compare", relationships=[
            {"kind": "compare", "subquery_ids": ["q1"], "description": None}])
        self.assertInvalid(run(single, question), "invalid_relationship")
        unsupported = plan(question, *two_years, operation="forecast")
        self.assertInvalid(run(unsupported, question), "schema_invalid")


class PairingTests(ValidationTestCase):
    QUESTION = "Doanh thu VJC năm 2022 và HPG năm 2023"

    def test_verifiable_pairs_reject_swaps_and_cartesian_products(self):
        def needs(*pairs):
            return [sq(f"q{i}", ticker=ticker, year=year, metric="net_revenue")
                    for i, (ticker, year) in enumerate(pairs)]
        self.assertValid(run(plan(self.QUESTION, *needs(("VJC", 2022), ("HPG", 2023))),
                             self.QUESTION))
        swapped = plan(self.QUESTION, *needs(("VJC", 2023), ("HPG", 2022)))
        self.assertInvalid(run(swapped, self.QUESTION), "pairing_mismatch")
        cartesian = plan(self.QUESTION, *needs(("VJC", 2022), ("VJC", 2023),
                                               ("HPG", 2022), ("HPG", 2023)))
        self.assertInvalid(run(cartesian, self.QUESTION), "pairing_mismatch")
        named = "Doanh thu VJC (CTCP Hàng không Vietjet) năm 2022 và HPG năm 2023"
        self.assertValid(run(plan(named, *needs(("VJC", 2022), ("HPG", 2023))), named))
        distributive = "Doanh thu VJC và HPG năm 2022 và 2023"
        self.assertValid(run(plan(distributive, *needs(("VJC", 2022), ("VJC", 2023),
                                                       ("HPG", 2022), ("HPG", 2023))),
                             distributive))

    def test_single_company_comparison_permits_exactly_the_two_needs(self):
        question = "So sánh doanh thu VJC 2022 và 2023"
        first = sq("q1", ticker="VJC", year=2022, metric="net_revenue")
        second = sq("q2", ticker="VJC", year=2023, metric="net_revenue")
        relation = [{"kind": "compare", "subquery_ids": ["q1", "q2"], "description": None}]
        result = run(plan(question, first, second, operation="compare",
                          relationships=relation), question)
        self.assertValid(result)
        self.assertEqual([(s.ticker, s.year) for s in result.plan.subqueries],
                         [("VJC", 2022), ("VJC", 2023)])
        self.assertInvalid(run(plan(question, first, operation="compare"), question),
                           "missing_year")
        extra = sq("q3", ticker="HPG", year=2023, metric="net_revenue")
        self.assertInvalid(run(plan(question, first, second, extra, operation="compare"),
                               question), "invented_ticker")
        self.assertInvalid(run(plan(question, first, second, dict(second, id="q3"),
                                    operation="compare"), question), "duplicate_subquery")

    def test_ambiguous_binding_needs_clarification(self):
        for question in ("Doanh thu năm 2022 của VJC và năm 2023 của HPG",
                         "Doanh thu VJC 2022, HPG và FPT 2023"):
            subqueries = [sq("q1", ticker="VJC", year=2022, metric="net_revenue"),
                          sq("q2", ticker="HPG", year=2023, metric="net_revenue")]
            if "FPT" in question:
                subqueries.append(sq("q3", ticker="FPT", year=2023, metric="net_revenue"))
            with self.subTest(question=question):
                self.assertClarify(run(plan(question, *subqueries), question),
                                   "ambiguous_binding")


class EntityTests(ValidationTestCase):
    def test_unknown_entity_blocks_even_when_plan_picks_a_real_ticker(self):
        question = "Doanh thu ZZZ năm 2023?"
        for ticker in ("VJC", None):
            with self.subTest(ticker=ticker):
                self.assertClarify(run(plan(question, sq(ticker=ticker, year=2023,
                                                         metric="net_revenue")), question),
                                   "unknown_entity")

    def test_ambiguous_alias_needs_clarification(self):
        registry = EntityRegistry.from_csv(ROOT / "data" / "code_stock.csv",
                                           aliases={"hãng bay": ["VJC", "ACV"]})
        question = "Doanh thu hãng bay năm 2023"
        result = run(plan(question, sq(ticker="VJC", year=2023, metric="net_revenue")), question,
                     registry=registry)
        self.assertClarify(result, "ambiguous_entity")

    def test_missing_company_without_mention_can_remain_null(self):
        question = "Doanh thu năm 2023 là bao nhiêu?"
        self.assertValid(run(plan(question, sq(year=2023, metric="net_revenue")), question))

    def test_full_name_resolution_and_metadata_consistency(self):
        question = "Doanh thu CTCP Hàng không Vietjet năm 2023"
        fields = dict(year=2023, metric="net_revenue")
        self.assertValid(run(plan(question, sq(ticker="VJC", company_name="CTCP Hàng không Vietjet",
                                               **fields)), question))
        self.assertInvalid(run(plan(question, sq(**fields)), question), "missing_ticker")
        fox = "LNST CTCP Viễn thông FPT năm 2023"
        fields = dict(year=2023, metric="profit_after_tax")
        self.assertValid(run(plan(fox, sq(ticker="FOX", **fields)), fox))
        self.assertInvalid(run(plan(fox, sq(ticker="FPT", **fields)), fox), "invented_ticker")

    def test_null_ticker_is_filled_from_a_uniquely_resolving_company_name(self):
        question = "Doanh thu của Tổng Công ty Cảng Hàng không Việt Nam năm 2022 là bao nhiêu?"
        payload = plan(question, sq(company_name="Tổng Công ty Cảng Hàng không Việt Nam",
                                    year=2022, metric="net_revenue"))
        result = run(payload, question)
        self.assertValid(result)
        self.assertEqual(result.plan.subqueries[0].ticker, "ACV")
        self.assertEqual(result.plan.subqueries[0].company_name,
                         "Tổng Công ty Cảng Hàng không Việt Nam")

    def test_filled_tickers_keep_two_companies_distinct(self):
        question = ("Chênh lệch doanh thu năm 2020 của công ty mẹ CTCP Vincom Retail và công ty mẹ "
                    "Tổng Công ty Phát triển Đô thị Kinh Bắc là bao nhiêu triệu đồng?")
        fields = dict(year=2020, metric="net_revenue", scope="separate", unit="triệu đồng")
        payload = plan(question, sq("q1", company_name="CTCP Vincom Retail", **fields),
                       sq("q2", company_name="Tổng Công ty Phát triển Đô thị Kinh Bắc", **fields),
                       operation="calculate",
                       relationships=[{"kind": "calculate", "subquery_ids": ["q1", "q2"],
                                       "description": None}])
        result = run(payload, question)
        self.assertValid(result)
        self.assertEqual([s.ticker for s in result.plan.subqueries], ["VRE", "KBC"])

    def test_filled_ticker_is_still_checked_against_the_question(self):
        question = "Doanh thu VJC năm 2023 là bao nhiêu?"
        payload = plan(question, sq(company_name="Tổng Công ty Cảng Hàng không Việt Nam",
                                    year=2023, metric="net_revenue"))
        self.assertInvalid(run(payload, question), "invented_ticker", "missing_ticker")

    def test_ticker_is_not_guessed_from_an_ambiguous_or_unknown_company_name(self):
        registry = EntityRegistry({"VJC": "CTCP Hàng không Vietjet", "AAA": "CTCP Alpha Beta",
                                   "BBB": "Alpha Beta - CTCP"})
        question = "Doanh thu VJC năm 2023 là bao nhiêu?"
        for name in ("Alpha Beta", "Hàng không Việt"):
            with self.subTest(name=name):
                payload = plan(question, sq(company_name=name, year=2023, metric="net_revenue"))
                self.assertInvalid(run(payload, question, registry=registry),
                                   "company_name_mismatch", "missing_ticker")

    def test_no_fuzzy_alias_without_injection(self):
        question = "Doanh thu Vietjet năm 2023"
        payload = plan(question, sq(ticker="VJC", company_name="Vietjet", year=2023,
                                    metric="net_revenue"))
        self.assertInvalid(run(payload, question), "invented_ticker", "company_name_mismatch")
        registry = EntityRegistry.from_csv(ROOT / "data" / "code_stock.csv",
                                           aliases={"Vietjet": "VJC"})
        self.assertValid(run(payload, question, registry=registry))

    def test_finance_acronyms_and_period_tokens_are_not_entities(self):
        question = "ROE của VJC FY2023?"
        self.assertValid(run(plan(question, sq(ticker="VJC", year=2023, metric="roe",
                                               metric_text="ROE")), question))
        question = "EBIT của VJC FY23?"
        self.assertValid(run(plan(question, sq(ticker="VJC", metric="ebit", metric_text="EBIT")),
                             question))

    def test_lowercase_ticker_words_support_but_never_force(self):
        question = "doanh thu gas năm 2023"
        self.assertValid(run(plan(question, sq(ticker="GAS", year=2023, metric="net_revenue")),
                             question))
        # Final-review ruling: a ticker-word mention with no subquery ticker is ambiguous.
        self.assertClarify(run(plan(question, sq(year=2023, metric="net_revenue")), question),
                           "ambiguous_entity_mention")
        deficit = "Thâm hụt ngân sách năm 2023?"
        self.assertValid(run(plan(deficit, sq(year=2023, metric_text="thâm hụt ngân sách")),
                             deficit))


class HistoryTests(ValidationTestCase):
    PREVIOUS = QATurn(question="Doanh thu VJC năm 2022 là bao nhiêu?",
                      answer="Khoảng 40.000 tỷ đồng.")
    FOLLOW_UP = "Còn năm 2023?"

    def follow_up(self, history, refs, question=None, **fields):
        question = question or self.FOLLOW_UP
        values = dict(ticker="VJC", year=2023, metric="net_revenue")
        values.update(fields)
        return run(plan(question, sq(refs=refs, **values)), question, history)

    def test_prepare_history_keeps_last_turns_with_original_indexes(self):
        self.assertEqual(prepare_history(None, SETTINGS), [])
        raw = [{"question": f"Doanh thu VJC năm {2015 + i}?", "answer": None} for i in range(7)]
        raw[3] = QATurn(question="LNST HPG năm 2018?")
        snapshot = copy.deepcopy(raw)
        retained = prepare_history(raw, SETTINGS)
        self.assertEqual([index for index, _ in retained], [2, 3, 4, 5, 6])
        self.assertTrue(all(isinstance(turn, QATurn) for _, turn in retained))
        self.assertEqual(retained[1][1].question, "LNST HPG năm 2018?")
        self.assertEqual(raw, snapshot)
        self.assertEqual(prepare_history(raw, ParaphraseSettings(max_history_turns=0)), [])
        as_dicts = prepare_history([turn.model_dump() for _, turn in retained], SETTINGS)
        self.assertEqual([turn for _, turn in as_dicts], [turn for _, turn in retained])

    def test_malformed_history_and_question_arguments_raise(self):
        short = ParaphraseSettings(max_input_chars=40)
        for history in ("Doanh thu?", ["Doanh thu?"], [{"answer": "x"}], [{"question": " "}],
                        [{"question": "Doanh thu?", "answer": 1}],
                        [{"question": "Doanh thu?", "extra": 1}], {"question": "Doanh thu?"}):
            with self.subTest(history=history), self.assertRaises(ValueError):
                prepare_history(history, SETTINGS)
        for history in ([{"question": "x" * 41}], [{"question": "Doanh thu?", "answer": "x" * 41}]):
            with self.subTest(limit=True), self.assertRaises(ValueError):
                prepare_history(history, short)
        payload = plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue"))
        for question in ("", "   ", None, 2023, "x" * 41):
            with self.subTest(question=question), self.assertRaises(ValueError):
                run(payload, question, settings=short)
        with self.assertRaises(ValueError):
            run(payload, Q_VJC, ["Doanh thu?"])

    def test_follow_up_inherits_missing_fields_only_with_valid_refs(self):
        for history in ([self.PREVIOUS], [self.PREVIOUS.model_dump()]):
            with self.subTest(history_type=type(history[0]).__name__):
                snapshot = copy.deepcopy(history)
                self.assertValid(self.follow_up(history, {"ticker": 0, "metric": 0}))
                self.assertEqual(history, snapshot)
        result = self.follow_up([self.PREVIOUS], {})
        self.assertInvalid(result, "invented_ticker", "invented_metric")

    def test_current_question_year_overrides_history(self):
        result = self.follow_up([self.PREVIOUS], {"ticker": 0, "metric": 0, "year": 0}, year=2022)
        self.assertInvalid(result, "context_overrides_question")
        stated = "Chỉ tiêu này của HPG năm 2023?"
        history = [QATurn(question="Doanh thu thuần VJC năm 2022?")]
        self.assertValid(self.follow_up(history, {"metric": 0}, question=stated, ticker="HPG",
                                        metric="net_revenue"))
        self.assertInvalid(self.follow_up(history, {"metric": 0, "ticker": 0}, question=stated,
                                          ticker="HPG", metric="net_revenue"),
                           "context_overrides_question")

    def test_answer_only_and_unrelated_context_fail(self):
        answer_only = [QATurn(question="Hãng bay nào có doanh thu lớn nhất năm 2022?",
                              answer="VJC có doanh thu lớn nhất.")]
        self.assertInvalid(self.follow_up(answer_only, {"ticker": 0, "metric": 0}),
                           "context_value_not_in_history")
        unrelated = [QATurn(question="LNST HPG năm 2022?")]
        self.assertInvalid(self.follow_up(unrelated, {"ticker": 0, "metric": 0}),
                           "context_value_not_in_history")
        self.assertInvalid(self.follow_up([self.PREVIOUS], {"ticker": 0, "metric": 0,
                                                            "period": 0}),
                           "context_ref_unused")

    def test_ambiguous_antecedents_need_clarification(self):
        question = "Còn năm 2023 của công ty đó?"
        both = [QATurn(question="Doanh thu VJC và HPG năm 2022?")]
        self.assertClarify(self.follow_up(both, {"ticker": 0, "metric": 0}, question=question),
                           "ambiguous_context")
        payload = plan(question, sq("q1", ticker="VJC", year=2023, metric="net_revenue",
                                    refs={"ticker": 0, "metric": 0}),
                       sq("q2", ticker="HPG", year=2023, metric="net_revenue",
                          refs={"ticker": 0, "metric": 0}))
        self.assertValid(run(payload, question, both))
        later = [self.PREVIOUS, QATurn(question="Doanh thu HPG năm 2022?")]
        self.assertClarify(self.follow_up(later, {"ticker": 0, "metric": 0}), "ambiguous_context")
        self.assertValid(self.follow_up(later, {"ticker": 1, "metric": 1}, ticker="HPG"))

    def test_refs_use_original_indexes_within_retained_window(self):
        history = ([QATurn(question=f"Doanh thu VJC năm {2015 + i}?") for i in range(2)]
                   + [QATurn(question=f"Tổng tài sản HPG năm {2017 + i}?") for i in range(4)]
                   + [QATurn(question="Doanh thu VJC năm 2022?")])
        self.assertValid(self.follow_up(history, {"ticker": 6, "metric": 6}))
        for refs in ({"ticker": 0, "metric": 6}, {"ticker": 9, "metric": 6}):
            with self.subTest(refs=refs):
                self.assertInvalid(self.follow_up(history, refs), "context_ref_out_of_window")
        self.assertInvalid(self.follow_up(history, {"ticker": 4, "metric": 6}),
                           "context_value_not_in_history")
        self.assertInvalid(self.follow_up([], {"ticker": 0, "metric": 0}),
                           "context_ref_out_of_window")

    def test_inheritance_requires_follow_up_marker(self):
        question = "Doanh thu năm 2023 là bao nhiêu?"
        self.assertClarify(self.follow_up([self.PREVIOUS], {"ticker": 0}, question=question),
                           "unsupported_context")

    def test_parent_share_history_does_not_imply_separate_scope(self):
        history = [QATurn(question="LNST thuộc cổ đông công ty mẹ VJC năm 2022?")]
        fields = dict(metric="profit_after_tax_parent_share")
        refs = {"ticker": 0, "metric": 0}
        self.assertValid(self.follow_up(history, refs, **fields))
        self.assertInvalid(self.follow_up(history, dict(refs, scope=0), scope="separate", **fields),
                           "context_value_not_in_history")
        self.assertInvalid(self.follow_up(history, refs, scope="separate", **fields),
                           "invented_scope")


class ReviewFixRoundOneTests(ValidationTestCase):
    """Regressions for review findings on the first Task 3 implementation."""
    HISTORY = [QATurn(question="Doanh thu VJC năm 2022 là bao nhiêu?")]

    def test_nested_models_in_mapping_are_revalidated_and_not_aliased(self):
        bad_types = Subquery.model_validate(sq(ticker="VJC", year=2023, metric="net_revenue"))
        bad_types.document_types = ["everything"]
        bad_refs = Subquery.model_validate(sq(ticker="VJC", year=2023, metric="net_revenue"))
        bad_refs.context_refs["bogus"] = 0
        for nested in (bad_types, bad_refs):
            with self.subTest(nested=nested.document_types):
                payload = plan(Q_VJC)
                payload["subqueries"] = [nested]
                self.assertInvalid(run(payload, Q_VJC), "schema_invalid")
        good = Subquery.model_validate(sq(ticker="VJC", year=2023, metric="net_revenue"))
        payload = plan(Q_VJC)
        payload["subqueries"] = [good]
        result = run(payload, Q_VJC)
        self.assertValid(result)
        self.assertIsNot(result.plan.subqueries[0], good)
        self.assertIsNot(result.plan.subqueries[0].document_types, good.document_types)
        self.assertIsNot(result.plan.subqueries, payload["subqueries"])

    def test_reworded_duplicate_need_is_invalid(self):
        question = "Tổng doanh thu VJC năm 2022 và 2023"
        needs = [sq("q1", ticker="VJC", year=2022, metric="net_revenue"),
                 sq("q2", ticker="VJC", year=2023, metric="net_revenue"),
                 sq("q3", ticker="VJC", year=2022, metric="net_revenue",
                    search="Doanh thu năm 2022 của VJC")]
        relation = [{"kind": "aggregate", "subquery_ids": ["q1", "q2", "q3"],
                     "description": None}]
        result = run(plan(question, *needs, operation="aggregate", relationships=relation),
                     question)
        self.assertInvalid(result, "duplicate_subquery")

    def test_metric_inheritance_needs_metric_reference_or_bare_follow_up(self):
        question = "Còn vốn chủ sở hữu năm 2023?"
        inherited = plan(question, sq(ticker="VJC", year=2023, metric="net_revenue",
                                      refs={"ticker": 0, "metric": 0}))
        # I3 (spec 9, wider recognition): the question's own metric is now recognized.
        self.assertInvalid(run(inherited, question, self.HISTORY),
                           "context_overrides_question", "missing_metric")
        unrecognized = "Còn vốn lưu động ròng năm 2023?"
        inherited = plan(unrecognized, sq(ticker="VJC", year=2023, metric="net_revenue",
                                          refs={"ticker": 0, "metric": 0}))
        self.assertClarify(run(inherited, unrecognized, self.HISTORY),
                           "unverified_metric_inheritance")
        own_metric = plan(question, sq(ticker="VJC", year=2023, metric="owners_equity",
                                       metric_text="vốn chủ sở hữu", refs={"ticker": 0}))
        self.assertValid(run(own_metric, question, self.HISTORY))

    def test_follow_up_resolving_nothing_needs_clarification(self):
        question = "Còn năm 2023?"
        result = run(plan(question, sq(year=2023)), question, self.HISTORY)
        self.assertClarify(result, "unresolved_follow_up")

    def test_single_year_group_inside_entities_is_ambiguous(self):
        cases = {"Doanh thu VJC năm 2022 và HPG": [("VJC", 2022), ("HPG", 2022)],
                 "Doanh thu VJC 2022 và 2023 so với HPG": [("VJC", 2022), ("VJC", 2023),
                                                          ("HPG", 2022), ("HPG", 2023)]}
        for question, pairs in cases.items():
            needs = [sq(f"q{i}", ticker=t, year=y, metric="net_revenue")
                     for i, (t, y) in enumerate(pairs)]
            with self.subTest(question=question):
                self.assertClarify(run(plan(question, *needs), question), "ambiguous_binding")
        leading = "Doanh thu năm 2022 và 2023 của VJC và HPG"
        needs = [sq(f"q{i}", ticker=t, year=y, metric="net_revenue")
                 for i, (t, y) in enumerate(cases["Doanh thu VJC 2022 và 2023 so với HPG"])]
        self.assertValid(run(plan(leading, *needs), leading))

    def test_relationship_kind_must_match_operation(self):
        question = "So sánh doanh thu VJC 2022 và 2023"
        needs = (sq("q1", ticker="VJC", year=2022, metric="net_revenue"),
                 sq("q2", ticker="VJC", year=2023, metric="net_revenue"))
        relation = [{"kind": "aggregate", "subquery_ids": ["q1", "q2"], "description": None}]
        self.assertInvalid(run(plan(question, *needs, operation="compare",
                                    relationships=relation), question), "operation_mismatch")

    def test_line_items_are_not_operation_cues_and_aggregate_needs_operands(self):
        cases = [("Tổng doanh thu của VJC năm 2023", dict(ticker="VJC", metric="net_revenue")),
                 ("Tổng lợi nhuận kế toán trước thuế của VJC năm 2023",
                  dict(ticker="VJC", metric="profit_before_tax",
                       metric_text="tổng lợi nhuận kế toán trước thuế")),
                 ("Tỷ lệ nợ xấu của VCB năm 2023", dict(ticker="VCB", metric_text="tỷ lệ nợ xấu")),
                 ("Tỷ lệ an toàn vốn của VCB năm 2023",
                  dict(ticker="VCB", metric_text="tỷ lệ an toàn vốn"))]
        for question, fields in cases:
            with self.subTest(question=question):
                self.assertValid(run(plan(question, sq(year=2023, **fields)), question))
        question = cases[0][0]
        self.assertInvalid(run(plan(question, sq(ticker="VJC", year=2023, metric="net_revenue"),
                                    operation="aggregate"), question), "insufficient_operands")

    def test_total_and_ratio_line_items_are_lookups_for_one_company_year(self):
        cases = [("Tổng tiền trả trước cho người bán ngắn hạn của công ty mẹ PC1 cuối năm 2023 "
                  "là bao nhiêu triệu đồng?",
                  dict(ticker="PC1", scope="separate", unit="triệu đồng",
                       metric_text="tổng tiền trả trước cho người bán ngắn hạn")),
                 ("Tổng giá trị hàng tồn kho của công ty mẹ HUT vào cuối năm 2024 là bao nhiêu?",
                  dict(ticker="HUT", scope="separate", year=2024, metric="inventories",
                       metric_text="tổng giá trị hàng tồn kho")),
                 ("Tổng cộng vốn chủ sở hữu của SSI cuối năm 2016 là bao nhiêu?",
                  dict(ticker="SSI", year=2016, metric="owners_equity",
                       metric_text="tổng cộng vốn chủ sở hữu")),
                 ("Tỷ lệ sở hữu của VJC năm 2023 là bao nhiêu?",
                  dict(ticker="VJC", metric_text="tỷ lệ sở hữu")),
                 ("Tổng tỷ lệ quyền biểu quyết của VJC năm 2023 là bao nhiêu?",
                  dict(ticker="VJC", metric_text="tổng tỷ lệ quyền biểu quyết"))]
        for question, fields in cases:
            fields.setdefault("year", 2023)
            with self.subTest(question=question):
                self.assertValid(run(plan(question, sq(**fields)), question))

    def test_total_across_companies_still_requires_aggregate(self):
        question = "Tổng doanh thu của VJC và HPG năm 2023 là bao nhiêu?"
        needs = (sq("q1", ticker="VJC", year=2023, metric="net_revenue"),
                 sq("q2", ticker="HPG", year=2023, metric="net_revenue"))
        self.assertInvalid(run(plan(question, *needs), question), "operation_mismatch")
        self.assertValid(run(plan(question, *needs, operation="aggregate"), question))

    def test_amount_word_ty_is_billion_vnd_unit(self):
        question = "Doanh thu VJC năm 2023 là bao nhiêu tỷ?"
        fields = dict(ticker="VJC", year=2023, metric="net_revenue")
        self.assertValid(run(plan(question, sq(unit="tỷ đồng", **fields)), question))
        self.assertInvalid(run(plan(question, sq(unit="triệu đồng", **fields)), question),
                           "invented_unit")
        self.assertInvalid(run(plan(question, sq(**fields)), question), "missing_unit")


class FinalReviewFixTests(ValidationTestCase):
    """Regressions for the final whole-branch review."""
    HISTORY = [QATurn(question="Doanh thu VJC năm 2022 là bao nhiêu?")]

    def test_follow_up_dropping_history_ticker_or_year_needs_clarification(self):
        cases = [("Còn năm 2023 thì sao?", dict(year=2023, metric="net_revenue", refs={"metric": 0})),
                 ("Còn lợi nhuận sau thuế năm 2023?", dict(year=2023, metric="profit_after_tax")),
                 ("Còn HPG thì sao?", dict(ticker="HPG", metric="net_revenue", refs={"metric": 0}))]
        for question, fields in cases:
            with self.subTest(question=question):
                self.assertClarify(run(plan(question, sq(**fields)), question, self.HISTORY),
                                   "unresolved_follow_up")

    def test_follow_up_with_inherited_ticker_or_year_stays_valid(self):
        cases = [("Còn năm 2023 thì sao?", dict(ticker="VJC", year=2023, metric="net_revenue",
                                                refs={"ticker": 0, "metric": 0})),
                 ("Còn lợi nhuận sau thuế năm 2023?",
                  dict(ticker="VJC", year=2023, metric="profit_after_tax", refs={"ticker": 0})),
                 ("Còn HPG thì sao?", dict(ticker="HPG", year=2022, metric="net_revenue",
                                           refs={"year": 0, "metric": 0}))]
        for question, fields in cases:
            with self.subTest(question=question):
                self.assertValid(run(plan(question, sq(**fields)), question, self.HISTORY))

    def test_lowercase_ticker_mention_without_subquery_ticker_needs_clarification(self):
        question = "doanh thu vjc năm 2023"
        self.assertClarify(run(plan(question, sq(year=2023, metric="net_revenue")), question),
                           "ambiguous_entity_mention")
        self.assertValid(run(plan(question, sq(ticker="VJC", year=2023, metric="net_revenue")),
                             question))

    def test_document_types_need_question_cues(self):
        def with_types(question, types):
            subquery = dict(sq(ticker="VJC", year=2023, metric="net_revenue"), document_types=types)
            return run(plan(question, subquery), question)

        for types in (["letters"], ["explanations"], ["financial_statements", "letters"]):
            with self.subTest(types=types):
                result = with_types(Q_VJC, types)
                self.assertInvalid(result, "invented_document_type")
                self.assertIn("q1", {i.subquery_id for i in result.issues
                                     if i.code == "invented_document_type"})
        self.assertValid(with_types(Q_VJC, ["financial_statements"]))
        notes = "Thuyết minh doanh thu VJC năm 2023"
        self.assertValid(with_types(notes, ["explanations"]))
        self.assertInvalid(with_types(notes, []), "missing_document_type")
        letters = "Thư giải trình doanh thu VJC năm 2023"
        self.assertValid(with_types(letters, ["letters"]))
        self.assertInvalid(with_types(letters, ["explanations"]),
                           "invented_document_type", "missing_document_type")


# Frozen copy of TODAY_SCOPES in tests/test_semantic_layer.py (Task 4, F7): the scope labels the
# legacy validator gave each phrase. Copied, not imported, so the test modules stay independent.
TODAY_SCOPES = {
    "báo cáo hợp nhất": {"consolidated"},
    "báo cáo riêng": {"separate"},
    "hợp nhất": {"consolidated"},
    "LNST thuộc cổ đông công ty mẹ": set(),
    "Lãi tiền gửi năm 2018 của công ty mẹ VJC?": {"separate"},
    "Doanh thu hợp nhất VJC năm 2023": {"consolidated"},
    "Doanh thu VJC năm 2023 là bao nhiêu?": set(),
    "LNST thuộc cổ đông công ty mẹ VJC 2023": set(),
    "LNST thuộc cổ đông công ty mẹ VJC năm 2022?": set(),
    "LNST thuộc cổ đông công ty mẹ VJC năm 2023": set(),
    "LNST hợp nhất của VJC năm 2023": set(),
    "Doanh thu VJC 2023 báo cáo riêng": {"separate"},
    "Chênh lệch doanh thu năm 2020 của công ty mẹ CTCP Vincom Retail và công ty mẹ "
    "Tổng Công ty Phát triển Đô thị Kinh Bắc là bao nhiêu triệu đồng?": {"separate"},
    "Tổng tiền trả trước cho người bán ngắn hạn của công ty mẹ PC1 cuối năm 2023 "
    "là bao nhiêu triệu đồng?": {"separate"},
    "Tổng giá trị hàng tồn kho của công ty mẹ HUT vào cuối năm 2024 là bao nhiêu?": {"separate"},
}
# Phrases whose metric mention is an F2 scoped alias: its implied scope joins the facts (I1).
IMPLIED_SCOPES = {"LNST hợp nhất của VJC năm 2023": {"consolidated"}}
SCOPE_COMPARISON = "So sánh LNST hợp nhất với lợi nhuận sau thuế trên báo cáo riêng của VJC năm 2023"
COMPARE_Q1_Q2 = [{"kind": "compare", "subquery_ids": ["q1", "q2"], "description": None}]


def f9_cases():
    """(node id, template, label) for every node whose folded label_vi is none of its aliases."""
    tree = MetricTree.load()
    return [(node.id, template, node.label_vi) for template in TEMPLATES
            for node in tree._nodes(template)
            if fold_text(node.label_vi) not in {fold_text(alias) for alias in node.aliases}]


class SemanticLayerTests(ValidationTestCase):
    """Metric ids, recognition and scopes come from the semantic layer (Task 8)."""
    F2 = "LNST hợp nhất của VJC năm 2023 là bao nhiêu?"
    F2_FIELDS = dict(ticker="VJC", year=2023, metric="profit_after_tax",
                     metric_text="LNST hợp nhất")

    def codes(self, result, subquery_id=None):
        return {issue.code for issue in result.issues
                if subquery_id is None or issue.subquery_id == subquery_id}

    def test_f2_scoped_alias_with_scope_is_valid(self):
        self.assertValid(run(plan(self.F2, sq(scope="consolidated", **self.F2_FIELDS)), self.F2))

    def test_scoped_alias_with_other_scope_conflicts(self):
        result = run(plan(self.F2, sq(scope="separate", **self.F2_FIELDS)), self.F2)
        self.assertInvalid(result, "scope_alias_conflict")
        self.assertIn("q1", {issue.subquery_id for issue in result.issues
                             if issue.code == "scope_alias_conflict"})

    def test_scoped_alias_without_scope_is_missing_scope(self):
        self.assertInvalid(run(plan(self.F2, sq(**self.F2_FIELDS)), self.F2), "missing_scope")

    def test_contradictory_question_needs_clarification(self):
        question = "LNST hợp nhất trên báo cáo riêng của VJC năm 2023?"
        for scope in ("consolidated", "separate", None):
            with self.subTest(scope=scope):
                result = run(plan(question, sq(scope=scope, **self.F2_FIELDS)), question)
                self.assertClarify(result, "conflicting_scope")
                self.assertEqual({i.subquery_id for i in result.issues
                                  if i.code == "conflicting_scope"}, {None})

    def test_two_metric_scope_comparison_is_valid(self):
        fields = dict(ticker="VJC", year=2023, metric="profit_after_tax")
        variants = {
            "a_metric_text": (dict(metric_text="LNST hợp nhất"),
                              dict(metric_text="lợi nhuận sau thuế")),
            "b_own_question": (dict(question="LNST hợp nhất của VJC năm 2023"),
                               dict(question="Lợi nhuận sau thuế trên báo cáo riêng của VJC "
                                             "năm 2023")),
            "c_plain_question": (dict(question="Lợi nhuận sau thuế của VJC năm 2023"),
                                 dict(question="Lợi nhuận sau thuế của VJC năm 2023")),
        }
        for name, (first, second) in variants.items():
            with self.subTest(variant=name):
                payload = plan(SCOPE_COMPARISON,
                               sq("q1", scope="consolidated", **fields, **first),
                               sq("q2", scope="separate", **fields, **second),
                               operation="compare", relationships=COMPARE_Q1_Q2)
                result = run(payload, SCOPE_COMPARISON)
                self.assertValid(result)
                self.assertNotIn("scope_alias_conflict", self.codes(result))

    def test_repeated_metric_does_not_bind_by_id(self):
        fields = dict(ticker="VJC", year=2023, metric="profit_after_tax")
        payload = plan(SCOPE_COMPARISON,
                       sq("q1", scope="consolidated", metric_text="LNST hợp nhất", **fields),
                       sq("q2", scope="separate", question="Lợi nhuận VJC 2023", **fields),
                       operation="compare", relationships=COMPARE_Q1_Q2)
        result = run(payload, SCOPE_COMPARISON)
        self.assertNotIn("scope_alias_conflict", self.codes(result, "q2"))

    def test_single_mention_binds_by_id(self):
        question = "LNST hợp nhất của VJC năm 2023?"
        payload = plan(question, sq(ticker="VJC", year=2023, metric="profit_after_tax",
                                    scope="separate", question="Lợi nhuận VJC 2023"))
        result = run(payload, question)
        self.assertInvalid(result, "scope_alias_conflict")
        self.assertIn("scope_alias_conflict", self.codes(result, "q1"))

    def test_f4_cfo_is_not_unknown_entity(self):
        question = "CFO của VJC năm 2023 là bao nhiêu?"
        result = run(plan(question, sq(ticker="VJC", year=2023, metric="cfo")), question)
        self.assertNotIn("unknown_entity", self.codes(result))
        self.assertValid(result)

    def test_f4_alias_word_is_still_unknown_entity(self):
        # A word inside a metric term ("vốn", "tin") is not a whole term: still an unknown entity.
        for code in ("SAN", "TIN", "VON", "CAP"):
            with self.subTest(code=code):
                self.assertIsNone(REGISTRY.company_name(code))
                self.assertEqual(REGISTRY.resolve(code), set())
                question = f"Doanh thu {code} năm 2023?"
                for ticker in (None, "VJC"):
                    result = run(plan(question, sq(ticker=ticker, year=2023,
                                                   metric="net_revenue")), question)
                    self.assertClarify(result, "unknown_entity")

    def test_f9_label_only_question_is_valid(self):
        cases = f9_cases()
        self.assertEqual(len(cases), 9, cases)
        tickers = {"corporate": "VJC", "bank": "ACB"}
        for node_id, template, label in cases:
            question = f"{label} của {tickers[template]} năm 2023 là bao nhiêu?"
            # "tỷ lệ" in a question is a calculate cue (_OPERATIONS); that rule is unchanged.
            operation = "calculate" if "tỷ lệ" in label.casefold() else "lookup"
            with self.subTest(node=node_id, template=template):
                self.assertEqual(LAYER.find_metrics(question), {node_id})
                result = run(plan(question, sq(ticker=tickers[template], year=2023,
                                               metric=node_id), operation=operation), question)
                self.assertValid(result)

    def test_f7_scope_labels_unchanged(self):
        for phrase, today in TODAY_SCOPES.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(_facts(phrase, REGISTRY, LAYER)["scope"],
                                 today | IMPLIED_SCOPES.get(phrase, set()))


class F10DateTests(ValidationTestCase):
    """Dates are period facts of questions and plan fields (spec 5.5, F10)."""
    QUESTION = "Tổng tài sản của HSG tại ngày 30/09/2017 là bao nhiêu?"
    FIELDS = dict(ticker="HSG", year=2017, metric="total_assets")

    def codes(self, result):
        return {issue.code for issue in result.issues}

    def check(self, question=QUESTION, history=None, **fields):
        return run(plan(question, sq(**dict(self.FIELDS, **fields))), question, history)

    def test_dropped_date_is_missing_period(self):
        self.assertInvalid(self.check(), "missing_period")

    def test_annual_period_for_date_is_missing_period(self):
        self.assertIn("missing_period", self.codes(self.check(period="năm 2017")))

    def test_kept_date_is_valid_without_date_in_search_query(self):
        self.assertValid(self.check(period="30/09/2017", search="Tổng tài sản HSG 2017"))

    def test_plan_date_absent_from_question_is_invented(self):
        self.assertIn("invented_period", self.codes(self.check(period="31/12/2017")))

    def test_inherited_date_differing_from_history(self):
        history = [QATurn(question=self.QUESTION)]
        result = self.check("Còn HPG thì sao?", history, ticker="HPG", period="31/12/2017",
                            refs={"metric": 0, "year": 0, "period": 0})
        self.assertIn("context_value_not_in_history", self.codes(result))

    def test_date_in_search_query_but_not_in_period(self):
        question = "Tổng tài sản của HSG năm 2017 là bao nhiêu?"
        result = self.check(question, search="Tổng tài sản HSG ngày 30/09/2017")
        self.assertIn("search_text_conflict", self.codes(result))

    def test_each_notation_is_missing_period_when_dropped(self):
        for written in ("30/09/2017", "30-09-2017", "30.09.2017", "30 tháng 9 năm 2017"):
            with self.subTest(written=written):
                question = f"Tổng tài sản của HSG tại ngày {written} là bao nhiêu?"
                self.assertIn("missing_period", self.codes(self.check(question)))

    def test_worded_date_day_is_no_duration(self):
        # CP2 review finding 2: "6 tháng 9" is 6 September, not a 6-month period.
        question = "Tổng tài sản của HSG tại ngày 6 tháng 9 năm 2017 là bao nhiêu?"
        self.assertValid(self.check(question, period="06/09/2017",
                                    search="Tổng tài sản HSG 2017"))



KW = dict(registry=REGISTRY, settings=SETTINGS, semantic=LAYER)
FACT_KEYS = {"ticker", "ticker_support", "year", "metric", "scope", "period", "unit"}
INTEREST = dict(metric="interest_expense", metric_text="chi phí lãi vay")


class AcceptedContextTests(ValidationTestCase):
    """S6: the context the validator accepted for a valid plan; no rule of its own."""
    HISTORY = [QATurn(question="Chi phí lãi vay VJC năm 2023 là bao nhiêu?")]

    def accepted(self, question, history, **fields):
        raw = plan(question, sq(**fields))
        self.assertValid(run(raw, question, history))
        ctx = accepted_context(raw, question, history, **KW)
        self.assertIsInstance(ctx, AcceptedContext)
        return ctx

    def test_explicit_context_ref_ticker_is_accepted(self):
        ctx = self.accepted("Còn công ty đó năm 2022 thì sao?", self.HISTORY, ticker="VJC", year=2022,
                            refs={"ticker": 0, "metric": 0}, **INTEREST)
        self.assertEqual(ctx.inherited[("ticker", 0)], frozenset({"VJC"}))
        self.assertEqual(dict(ctx.inherited), {("ticker", 0): frozenset({"VJC"}),
                                               ("metric", 0): frozenset({"interest_expense"})})
        self.assertEqual(ctx.facts["year"], frozenset({2022}))

    def test_bare_follow_up_inherits_the_metric(self):
        ctx = self.accepted("Còn HPG thì sao?", self.HISTORY, ticker="HPG", year=2023,
                            refs={"metric": 0, "year": 0}, **INTEREST)
        self.assertEqual(ctx.inherited[("metric", 0)], frozenset({"interest_expense"}))
        self.assertEqual(dict(ctx.inherited), {("metric", 0): frozenset({"interest_expense"}),
                                               ("year", 0): frozenset({2023})})
        self.assertEqual(ctx.facts["ticker"], frozenset({"HPG"}))

    def test_unsupported_context_returns_none(self):
        question = "Chi phí lãi vay năm 2023 là bao nhiêu?"
        raw = plan(question, sq(ticker="VJC", year=2023, refs={"ticker": 0}, **INTEREST))
        self.assertClarify(run(raw, question, self.HISTORY), "unsupported_context")
        self.assertIsNone(accepted_context(raw, question, self.HISTORY, **KW))

    def test_ambiguous_context_returns_none(self):
        question = "Còn năm 2023 của công ty đó?"
        both = [QATurn(question="Chi phí lãi vay VJC và HPG năm 2022?")]
        raw = plan(question, sq(ticker="VJC", year=2023, refs={"ticker": 0, "metric": 0}, **INTEREST))
        self.assertClarify(run(raw, question, both), "ambiguous_context")
        self.assertIsNone(accepted_context(raw, question, both, **KW))

    def test_invalid_plans_return_none(self):
        question = "Chi phí lãi vay VJC năm 2023 là bao nhiêu?"
        for raw in ("{not json", plan(question, sq(ticker="VJC", year=2022, **INTEREST))):
            with self.subTest(raw=str(raw)[:40]):
                self.assertEqual(run(raw, question, self.HISTORY).status, "invalid")
                self.assertIsNone(accepted_context(raw, question, self.HISTORY, **KW))

    def test_unreferenced_history_contributes_nothing(self):
        question = "Chi phí lãi vay HPG năm 2022 là bao nhiêu?"
        ctx = self.accepted(question, self.HISTORY, ticker="HPG", year=2022, **INTEREST)
        self.assertEqual(dict(ctx.inherited), {})
        self.assertEqual(set(ctx.facts), FACT_KEYS)
        self.assertEqual(dict(ctx.facts),
                         {key: frozenset(value) for key, value in _facts(question, REGISTRY, LAYER).items()})

    def test_context_is_read_only(self):
        ctx = self.accepted("Còn HPG thì sao?", self.HISTORY, ticker="HPG", year=2023,
                            refs={"metric": 0, "year": 0}, **INTEREST)
        with self.assertRaises(TypeError):
            ctx.inherited[("ticker", 0)] = frozenset({"VJC"})
        with self.assertRaises(TypeError):
            ctx.facts["year"] = frozenset()
        self.assertTrue(all(isinstance(v, frozenset) for v in (*ctx.facts.values(), *ctx.inherited.values())))

    def test_caller_errors_still_raise(self):
        raw = plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue"))
        for question, history in (("", None), (Q_VJC, ["Doanh thu?"])):
            with self.subTest(question=question, history=history), self.assertRaises(ValueError):
                accepted_context(raw, question, history, **KW)

    def test_paraphraser_delegates_with_its_own_layer_and_settings(self):
        def no_llm(prompt):
            raise AssertionError("accepted_context makes no LLM call")

        paraphraser = QueryParaphraser(no_llm, semantic=LAYER, settings=SETTINGS)
        question = "Còn HPG thì sao?"
        raw = plan(question, sq(ticker="HPG", year=2023, refs={"metric": 0, "year": 0}, **INTEREST))
        result = run(raw, question, self.HISTORY)
        self.assertValid(result)
        self.assertEqual(paraphraser.accepted_context(question, self.HISTORY, result.plan),
                         accepted_context(raw, question, self.HISTORY, **KW))
        unsupported = "Chi phí lãi vay năm 2023 là bao nhiêu?"
        bad = QueryPlan.model_validate(plan(unsupported, sq(ticker="VJC", year=2023, refs={"ticker": 0},
                                                           **INTEREST)))
        self.assertIsNone(paraphraser.accepted_context(unsupported, self.HISTORY, bad))

    def test_validate_plan_is_the_first_element_of_validated(self):
        previous = [QATurn(question="Doanh thu VJC năm 2022 là bao nhiêu?", answer="Khoảng 40.000 tỷ đồng.")]
        both = [QATurn(question="Doanh thu VJC và HPG năm 2022?")]
        follow, of_that = "Còn năm 2023?", "Còn năm 2023 của công ty đó?"
        stated_only = "Doanh thu năm 2023 là bao nhiêu?"
        unknown = "Doanh thu XYZQ năm 2023?"
        conflict = "Doanh thu hợp nhất VJC năm 2023 theo báo cáo riêng?"
        cases = [
            ("{not json", Q_VJC, None),
            ({"original_question": Q_VJC}, Q_VJC, None),
            (plan(Q_VJC, sq(ticker="VJC", year=2023, metric="net_revenue")), Q_VJC, None),
            (plan(Q_VJC, sq(ticker="VJC", year=2022, metric="net_revenue")), Q_VJC, None),
            (plan(unknown, sq(year=2023, metric="net_revenue")), unknown, None),
            (plan(conflict, sq(ticker="VJC", year=2023, metric="net_revenue", scope="consolidated")),
             conflict, None),
            (plan(follow, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0})),
             follow, previous),
            (plan(follow, sq(ticker="VJC", year=2023, metric="net_revenue")), follow, previous),
            (plan(follow, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 6})),
             follow, previous),
            (plan(of_that, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0})),
             of_that, both),
            (plan(stated_only, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0})),
             stated_only, previous),
        ]
        statuses = set()
        for raw, question, history in cases:
            with self.subTest(question=question, raw=str(raw)[:60]):
                validated = _validated(raw, question, history, **KW)
                self.assertEqual(len(validated), 3)
                self.assertEqual(validate_plan(raw, question, history, **KW), validated[0])
                statuses.add(validated[0].status)
        self.assertEqual(statuses, {"valid", "invalid", "needs_clarification"})


if __name__ == "__main__":
    unittest.main()
