"""Follow-up period preservation, half-year wording and date masking (spec 5.5 R2/R3, T2 P1-P14)."""
from pathlib import Path
import re
import unittest

from config.settings import ParaphraseSettings
from src.preprocess.cleaner import fold_text
from src.query_paraphrase import validator
from src.query_paraphrase.entities import EntityRegistry
from src.query_paraphrase.schemas import QATurn
from src.query_paraphrase.validator import validate_plan
from src.semantic import default_layer


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = EntityRegistry.from_csv(ROOT / "data" / "code_stock.csv")
SETTINGS = ParaphraseSettings()
LAYER = default_layer()
METRIC_LABEL = "Doanh thu thuần"
_HAS_YEAR = re.compile(r"(?:19|20|21)\d{2}")

Q2_TURN = "Doanh thu thuần của VNM quý 2 năm 2023 là bao nhiêu?"
Q3_TURN = "Doanh thu thuần của VNM quý 3 năm 2023 là bao nhiêu?"
H1_TURN = "Doanh thu thuần của VNM nửa đầu năm 2023 là bao nhiêu?"
HPG_ANNUAL_TURN = "Doanh thu thuần của HPG năm 2023?"
BARE = "Còn HPG thì sao?"


def _when(period, year):
    """Period and year as a reader would write them ("quý 2 năm 2023", "nửa đầu năm 2023")."""
    if period is None:
        return f"năm {year}" if year is not None else ""
    if year is None or _HAS_YEAR.search(period):
        return period
    return f"{period} {year}" if fold_text(period).endswith("nam") else f"{period} năm {year}"


def sq(sid="q1", *, ticker=None, year=None, metric="net_revenue", metric_text=None, scope=None,
       period=None, unit=None, company_name=None, refs=None, search=None, question=None):
    """A complete subquery dict; the field names follow tests/test_query_validation.sq()."""
    text = " ".join(part for part in (METRIC_LABEL, "của", ticker, _when(period, year)) if part)
    return {"id": sid, "question": question or text + " là bao nhiêu?",
            "search_query": search or text, "ticker": ticker, "company_name": company_name,
            "year": year, "period": period, "scope": scope, "metric": metric,
            "metric_text": metric_text, "unit": unit, "document_types": [],
            "context_refs": refs or {}}


def full_plan(question, subqueries, operation="lookup"):
    """A complete QueryPlan dict: every field set, no relationships, no document types."""
    return {"original_question": question, "operation": operation,
            "operation_description": None, "subqueries": list(subqueries),
            "relationships": []}


def turn(question):
    return QATurn(question=question, answer="Khoảng 10.000 tỷ đồng.")


def run(payload, question, history=()):
    return validate_plan(payload, question, [turn(q) for q in history], registry=REGISTRY,
                         settings=SETTINGS, semantic=LAYER)


def outcome(result):
    return result.status, {issue.code for issue in result.issues}


class CompletePlanFixtureTests(unittest.TestCase):
    """Spec T2 R3 complete-plan fixtures: exact status and exact set of issue codes."""

    def check(self, history, question, subqueries, status, codes):
        result = run(full_plan(question, subqueries), question, history)
        self.assertEqual(outcome(result), (status, codes), result.issues)
        return result

    def test_p1_half_year_dropped_needs_clarification(self):
        self.check([H1_TURN], BARE, [sq(ticker="HPG", year=2023, refs={"metric": 0, "year": 0})],
                   "needs_clarification", {"unresolved_period_context"})

    def test_p2_half_year_inherited_is_valid(self):
        self.check([H1_TURN], BARE,
                   [sq(ticker="HPG", year=2023, period="nửa đầu năm",
                       refs={"metric": 0, "year": 0, "period": 0})], "valid", set())
        self.assertEqual(default_layer().period_support("nửa đầu năm", "HPG", 2023),
                         "unsupported")

    def test_p3_half_year_question_without_period_is_missing_period(self):
        question = "Doanh thu thuần của VNM nửa cuối năm 2023?"
        self.check([], question, [sq(ticker="VNM", year=2023)], "invalid", {"missing_period"})

    def test_p4_half_year_question_with_period_is_valid(self):
        question = "Doanh thu thuần của VNM nửa cuối năm 2023?"
        self.check([], question, [sq(ticker="VNM", year=2023, period="nửa cuối năm")],
                   "valid", set())
        self.assertEqual(default_layer().period_support("nửa cuối năm", "VNM", 2023),
                         "unsupported")

    def test_p5_explicit_full_year_replaces_quarter(self):
        self.check([Q2_TURN], "Còn cả năm 2023 thì sao?",
                   [sq(ticker="VNM", year=2023, refs={"ticker": 0, "metric": 0})],
                   "valid", set())

    def test_p6_inheriting_quarter_over_full_year_overrides_question(self):
        self.check([Q2_TURN], "Còn cả năm 2023 thì sao?",
                   [sq(ticker="VNM", year=2023, period="quý 2",
                       refs={"ticker": 0, "metric": 0, "period": 0})],
                   "invalid", {"context_overrides_question"})

    def test_p7_later_turn_with_other_period_is_ambiguous(self):
        result = self.check([Q2_TURN, Q3_TURN], BARE,
                            [sq(ticker="HPG", year=2023, period="quý 2",
                                refs={"metric": 0, "year": 0, "period": 0})],
                            "needs_clarification", {"ambiguous_context"})
        self.assertEqual(len(result.issues), 1, result.issues)
        self.assertIn("period", result.issues[0].message)

    def test_p8_period_ref_with_null_period_is_context_ref_unused(self):
        self.check([Q2_TURN], BARE,
                   [sq(ticker="HPG", year=2023, refs={"metric": 0, "year": 0, "period": 0})],
                   "invalid", {"context_ref_unused"})

    def test_p9_bare_year_does_not_state_a_period(self):
        self.check([Q2_TURN], "Còn năm 2024 thì sao?",
                   [sq(ticker="VNM", year=2024, refs={"ticker": 0, "metric": 0})],
                   "needs_clarification", {"unresolved_period_context"})

    def test_p10_unreferenced_period_turn_requires_nothing(self):
        self.check([Q2_TURN, HPG_ANNUAL_TURN], "Còn FPT thì sao?",
                   [sq(ticker="FPT", year=2023, refs={"metric": 1, "year": 1})], "valid", set())

    def test_p11_question_without_follow_up_marker_is_valid(self):
        question = "Doanh thu thuần của HPG năm 2023 là bao nhiêu?"
        self.check([Q2_TURN], question, [sq(ticker="HPG", year=2023)], "valid", set())

    def test_p12_annual_phrase_without_period_ref(self):
        self.check([Q2_TURN], "Còn HPG năm 2023 thì sao?",
                   [sq(ticker="HPG", year=2023, period="năm 2023", refs={"metric": 0})],
                   "needs_clarification", {"unresolved_period_context"})

    def test_p13_annual_phrase_with_period_ref(self):
        self.check([Q2_TURN], BARE,
                   [sq(ticker="HPG", year=2023, period="năm 2023",
                       refs={"metric": 0, "year": 0, "period": 0})],
                   "needs_clarification", {"unresolved_period_context"})

    def test_p14_annual_phrase_after_unreferenced_period_turn_is_valid(self):
        self.check([Q2_TURN, HPG_ANNUAL_TURN], "Còn FPT thì sao?",
                   [sq(ticker="FPT", year=2023, period="năm 2023",
                       refs={"metric": 1, "year": 1, "period": 1})], "valid", set())


# (period text in the referenced turn, the same period as a plan would inherit it)
VARIANTS = (("quý 2/2023", "quý 2"), ("6 tháng đầu năm 2023", "6 tháng đầu năm"),
            ("lũy kế 2023", "lũy kế"), ("nửa đầu năm 2023", "nửa đầu năm"),
            ("nửa cuối năm 2023", "nửa cuối năm"), ("ngày 30/06/2023", "30/06/2023"))


class R2CaseTests(unittest.TestCase):
    """Spec T2 R2 cases 1-12, each run with every referenced-turn period variant."""

    def check(self, history, question, subqueries, status, code=None):
        result = run(full_plan(question, subqueries), question, history)
        self.assertEqual(result.status, status, result.issues)
        if code is not None:
            self.assertIn(code, {issue.code for issue in result.issues}, result.issues)

    def each(self, case):
        for written, inherited in VARIANTS:
            with self.subTest(variant=written):
                case([f"Doanh thu thuần của VNM {written}?"], inherited)

    def test_case_1_inherited_period_is_valid(self):
        self.each(lambda history, inherited: self.check(
            history, BARE, [sq(ticker="HPG", year=2023, period=inherited,
                               refs={"metric": 0, "year": 0, "period": 0})], "valid"))

    def test_case_2_dropped_period_needs_clarification(self):
        self.each(lambda history, inherited: self.check(
            history, BARE, [sq(ticker="HPG", year=2023, refs={"metric": 0, "year": 0})],
            "needs_clarification", "unresolved_period_context"))

    def test_case_3_changed_period_is_not_in_history(self):
        self.each(lambda history, inherited: self.check(
            history, BARE, [sq(ticker="HPG", year=2023, period="quý 3",
                               refs={"metric": 0, "year": 0, "period": 0})],
            "invalid", "context_value_not_in_history"))

    def test_case_4_new_quarter_replaces_old_period(self):
        question = "Còn quý 3 thì sao?"
        refs = {"ticker": 0, "metric": 0, "year": 0}

        def case(history, inherited):
            self.check(history, question, [sq(ticker="VNM", year=2023, period=inherited,
                                              refs=dict(refs, period=0))],
                       "invalid", "context_overrides_question")
            self.check(history, question,
                       [sq(ticker="VNM", year=2023, period="quý 3", refs=refs)], "valid")
        self.each(case)

    def test_case_5_explicit_full_year_replaces_old_period(self):
        question = "Còn cả năm 2023 thì sao?"
        refs = {"ticker": 0, "metric": 0}

        def case(history, inherited):
            self.check(history, question, [sq(ticker="VNM", year=2023, refs=refs)], "valid")
            self.check(history, question, [sq(ticker="VNM", year=2023, period=inherited,
                                              refs=dict(refs, period=0))],
                       "invalid", "context_overrides_question")
        self.each(case)

    def test_case_6_bare_year_does_not_replace_old_period(self):
        self.each(lambda history, inherited: self.check(
            history, "Còn năm 2023 thì sao?",
            [sq(ticker="VNM", year=2023, refs={"ticker": 0, "metric": 0})],
            "needs_clarification", "unresolved_period_context"))

    def test_case_7_partial_drop_needs_clarification(self):
        self.check(["Doanh thu thuần của VNM quý 1 và quý 2 năm 2023?"], BARE,
                   [sq(ticker="HPG", year=2023, period="quý 2",
                       refs={"metric": 0, "year": 0, "period": 0})],
                   "needs_clarification", "unresolved_period_context")

    def test_case_8_two_referenced_periods_inherited_from_neither(self):
        self.each(lambda history, inherited: self.check(
            history + [Q3_TURN], BARE, [sq(ticker="HPG", year=2023, refs={"metric": 0, "year": 1})],
            "needs_clarification", "unresolved_period_context"))

    def test_case_9_follow_up_without_context_refs(self):
        question = "Còn doanh thu thuần của HPG năm 2023 thì sao?"
        self.each(lambda history, inherited: self.check(
            history, question, [sq(ticker="HPG", year=2023)],
            "needs_clarification", "unresolved_period_context"))

    def test_case_10_unreferenced_period_turn_requires_nothing(self):
        self.each(lambda history, inherited: self.check(
            history + [HPG_ANNUAL_TURN], "Còn FPT thì sao?",
            [sq(ticker="FPT", year=2023, refs={"metric": 1, "year": 1})], "valid"))

    def test_case_11_no_follow_up_marker_consults_no_history(self):
        question = "Doanh thu thuần của HPG năm 2023 là bao nhiêu?"
        self.each(lambda history, inherited: self.check(
            history, question, [sq(ticker="HPG", year=2023)], "valid"))

    def test_case_12_referenced_turn_without_period_fact(self):
        self.check(["Doanh thu thuần của VNM cả năm 2022?"], BARE,
                   [sq(ticker="HPG", year=2022, refs={"metric": 0, "year": 0})], "valid")


class HalfYearAndMaskingTests(unittest.TestCase):
    def test_half_year_labels(self):
        cases = {"nửa đầu năm": {"h1"}, "nửa năm đầu": {"h1"}, "nửa cuối năm": {"h2"},
                 "nửa năm cuối": {"h2"}, "Nửa năm sau": set()}
        for phrase, labels in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(validator._labels(fold_text(phrase), validator._PERIODS), labels)

    def test_states_period_masks_half_year(self):
        question = "Còn nửa cuối năm 2023 thì sao?"
        facts = validator._facts(question, REGISTRY, LAYER)
        self.assertEqual(facts["period"], {"h2"})
        self.assertTrue(validator._states_period(question, facts, LAYER))
        self.assertTrue(LAYER.states_annual(question))  # "cuối năm" unmasked
        self.assertFalse(LAYER.states_annual(validator._mask_periods(question)))
        self.assertFalse(validator._states_period(question, dict(facts, period=set()), LAYER))

    def test_dates_are_masked_before_folding(self):
        masked = validator._mask_periods("Còn ngày 30/09/2017 thì sao?")
        self.assertNotIn("30", masked)
        self.assertNotIn("2017", masked)


if __name__ == "__main__":
    unittest.main()
