import tempfile
import unicodedata
import unittest
from pathlib import Path

import yaml

from src.preprocess.cleaner import fold_text
from src.semantic.dimensions import (
    DimensionError,
    date_labels,
    find_dates,
    load_dimensions,
    load_fiscal_year_ends,
    mask_dates,
    period_support,
)

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS_PATH = ROOT / "config" / "semantic" / "dimensions.yaml"
FYE_PATH = ROOT / "config" / "semantic" / "fiscal_year_ends.yaml"
FYE = {"FIT": {2015: (12, 31)}, "HSG": {2017: (9, 30)}}


class SemanticDimensionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.annual = load_dimensions(DIMENSIONS_PATH).annual

    def support(self, period, ticker="HSG", year=2017, fye=FYE):
        return period_support(period, ticker, year, annual=self.annual, fiscal_year_ends=fye)

    def test_annual_equivalence_with_today(self):
        true_phrases = [None, "năm", "cả năm 2023", "Năm tài chính 2023", "FY2023", "12 tháng",
                        "2023", "cuối năm", "Cuối năm 2022", "tại cuối năm"]
        false_phrases = ["quý 2", "Q2/2023", "6 tháng đầu năm", "H1", "nửa đầu năm", "9 tháng",
                         "tháng 12", "bán niên", "lũy kế", "cuối quý 2", "cuối kỳ", "cuối",
                         "cuối tháng 6 năm 2023"]
        for phrase in true_phrases:
            with self.subTest(phrase=phrase):
                self.assertEqual(self.support(phrase, "VNM", 2023, {}), "supported")
        for phrase in false_phrases:
            with self.subTest(phrase=phrase):
                self.assertEqual(self.support(phrase, "VNM", 2023, {}), "unsupported")

    def test_yaml_terms_equal_agent_constants(self):
        # Equals agent._ANNUAL_WORDS as of 2026-11-27 (agent.py:25), frozen as a literal.
        self.assertEqual(set(self.annual.words), {
            "nam", "ca", "tron", "tai", "chinh", "fy", "full", "fiscal", "year", "annual"})
        self.assertEqual(list(self.annual.phrases), ["12 thang", "cuoi nam"])

    def test_half_year_is_unsupported(self):
        for phrase in ["nửa cuối năm", "nửa đầu năm", "nửa năm đầu", "nửa năm cuối"]:
            with self.subTest(phrase=phrase):
                self.assertEqual(self.support(phrase), "unsupported")

    def test_fiscal_year_end_rule(self):
        cases = [("31/12/2015", "FIT", 2015, "supported"),
                 ("30/09/2017", "HSG", 2017, "supported"),
                 ("31/12/2017", "HSG", 2017, "unsupported"),
                 ("31/12/2016", "FIT", 2016, "unverified"),
                 ("vào ngày 31/12/2015", "FIT", 2015, "supported"),
                 ("đến ngày 31/12/2015", "FIT", 2015, "supported"),
                 ("31/12/2015", "FIT", 2016, "unverified")]
        for period, ticker, year, expected in cases:
            with self.subTest(period=period, year=year):
                self.assertEqual(self.support(period, ticker, year), expected)

    def test_date_with_other_text_or_two_dates_is_unsupported(self):
        for period in ["năm 2017 (30/06/2017)", "từ 01/01/2017 đến 31/12/2017",
                       "quý 3 30/09/2017"]:
            with self.subTest(period=period):
                self.assertEqual(self.support(period), "unsupported")

    def test_impossible_date_is_unsupported(self):
        self.assertEqual(find_dates("31/02/2017"), frozenset({(2017, 2, 31)}))
        self.assertEqual(self.support("31/02/2017", "HSG", 2017), "unsupported")
        self.assertEqual(self.support("31/02/2017", "VNM", 2017), "unsupported")

    def test_find_dates_notations(self):
        for text in ["30/09/2017", "30-09-2017", "30.09.2017", "ngày 30 tháng 9 năm 2017",
                     "30 tháng 09 năm 2017"]:
            with self.subTest(text=text):
                self.assertEqual(find_dates(text), frozenset({(2017, 9, 30)}))

    def test_find_dates_ignores_surrounding_punctuation(self):
        for text in ["ngày 30/09/2017?", "(31/12/2015)", "31/12/2015,"]:
            with self.subTest(text=text):
                self.assertEqual(len(find_dates(text)), 1)
        self.assertEqual(self.support("30/09/2017.", "HSG", 2017), "supported")

    def test_non_dates_are_not_dates(self):
        for text in ["Q2/2023", "2019-2020", "6/2023", "12 tháng", "năm 2023"]:
            with self.subTest(text=text):
                self.assertEqual(find_dates(text), frozenset())

    def test_mask_dates_and_labels(self):
        self.assertEqual(date_labels("tại ngày 30/09/2017"), {"date:2017-09-30"})
        self.assertEqual(fold_text(mask_dates("tại ngày 30/09/2017")).split(), ["tai", "ngay"])
        self.assertEqual(fold_text(mask_dates("Ngày 30 Tháng 9 Năm 2017 là")).split(), ["la"])

    def test_dates_need_raw_text(self):
        self.assertEqual(find_dates(fold_text("30/09/2017")), frozenset())

    def test_fold_text_unchanged(self):
        self.assertEqual(fold_text("30/09/2017"), "30 09 2017")
        self.assertEqual(fold_text("Q2/2023"), "q2 2023")

    def test_nfd_input(self):
        text = unicodedata.normalize("NFD", "ngày 30 tháng 9 năm 2017")
        self.assertEqual(find_dates(text), frozenset({(2017, 9, 30)}))

    def test_explicit_mask_boundaries(self):
        self.assertNotIn("ca nam", self.annual.mask_explicit("ca nam 2023"))
        self.assertEqual(self.annual.mask_explicit("ca nam 2023").split(), ["2023"])
        self.assertEqual(self.annual.mask_explicit("fy2023").split(), ["2023"])
        self.assertEqual(self.annual.mask_explicit("annually"), "annually")


class SemanticDimensionsLoadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def good_doc(self):
        return yaml.safe_load(DIMENSIONS_PATH.read_text(encoding="utf-8"))

    def write(self, name, content):
        path = self.tmp / name
        path.write_text(content if isinstance(content, str)
                        else yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")
        return path

    def assert_dim_error(self, loader, path):
        with self.assertRaises(DimensionError) as ctx:
            loader(path)
        self.assertIn(path.name, str(ctx.exception))

    def test_shipped_dimensions_load(self):
        dims = load_dimensions(DIMENSIONS_PATH)
        self.assertEqual([s.id for s in dims.scopes], ["consolidated", "separate"])
        self.assertTrue(dims.fiscal_year_end_dates)

    def test_load_validations(self):
        unknown_top = self.good_doc() | {"extra": 1}
        unknown_annual = self.good_doc()
        unknown_annual["periods"]["annual"]["bogus"] = []
        no_label = self.good_doc()
        del no_label["scopes"]["consolidated"]["label_vi"]
        for name, doc in [("top.yaml", unknown_top), ("annual.yaml", unknown_annual),
                          ("label.yaml", no_label)]:
            with self.subTest(name=name):
                self.assert_dim_error(load_dimensions, self.write(name, doc))
        for name, value in [("bad_format.yaml", "9-30"), ("bad_date.yaml", "02-30")]:
            with self.subTest(name=name):
                self.assert_dim_error(load_fiscal_year_ends,
                                      self.write(name, {"HSG": {2017: value}}))

    def test_fiscal_year_ends_rejects_string_year_and_duplicate_keys(self):
        self.assert_dim_error(load_fiscal_year_ends,
                              self.write("string_year.yaml", {"HSG": {"2017": "09-30"}}))
        self.assert_dim_error(load_fiscal_year_ends, self.write(
            "dup_ticker.yaml", 'HSG:\n  2017: "09-30"\nHSG:\n  2018: "09-30"\n'))
        self.assert_dim_error(load_fiscal_year_ends, self.write(
            "dup_year.yaml", 'HSG:\n  2017: "09-30"\n  2017: "12-31"\n'))

    def test_valid_fiscal_year_ends_load(self):
        path = self.write("ok.yaml", 'HSG:\n  2017: "09-30"\nFIT:\n  2015: "12-31"\n')
        self.assertEqual(load_fiscal_year_ends(path),
                         {"HSG": {2017: (9, 30)}, "FIT": {2015: (12, 31)}})

    def test_empty_fiscal_year_ends_loads(self):
        self.assertEqual(load_fiscal_year_ends(FYE_PATH), {})

    def assert_dim_error_says(self, loader, path, *fragments):
        with self.assertRaises(DimensionError) as ctx:
            loader(path)
        for fragment in (path.name, *fragments):
            self.assertIn(fragment, str(ctx.exception))

    def scopes_doc(self, scopes):
        return self.good_doc() | {"scopes": scopes}

    def test_scope_alias_empty_after_folding_is_rejected(self):
        for alias in ["!!!", "...", " - / "]:
            with self.subTest(alias=alias):
                doc = self.good_doc()
                doc["scopes"]["separate"]["aliases"].append(alias)
                self.assert_dim_error_says(load_dimensions, self.write("punct.yaml", doc),
                                           "scopes.separate.aliases", repr(alias),
                                           "empty after folding")

    def test_scope_ids_must_be_non_empty_strings(self):
        spec = self.good_doc()["scopes"]["consolidated"]
        for scope_id in ["", "   ", 1, 2.5, True, None]:
            with self.subTest(scope_id=scope_id):
                doc = self.scopes_doc({scope_id: spec})
                self.assert_dim_error_says(load_dimensions, self.write("scope_id.yaml", doc),
                                           repr(scope_id), "non-empty string")

    def test_numeric_and_string_scope_ids_do_not_collide(self):
        good = self.good_doc()["scopes"]
        doc = self.scopes_doc({1: good["consolidated"], "1": good["separate"]})
        self.assert_dim_error_says(load_dimensions, self.write("collide.yaml", doc),
                                   "1", "non-empty string")

    def test_valid_scope_aliases_keep_written_form(self):
        dims = load_dimensions(DIMENSIONS_PATH)
        self.assertEqual([(s.id, s.label_vi, s.aliases) for s in dims.scopes], [
            ("consolidated", "Báo cáo hợp nhất", ("hợp nhất",)),
            ("separate", "Báo cáo riêng", ("riêng lẻ", "báo cáo riêng", "công ty mẹ"))])

    def test_unhashable_yaml_key_is_dimension_error(self):
        for loader in (load_dimensions, load_fiscal_year_ends):
            with self.subTest(loader=loader.__name__):
                path = self.write("unhashable.yaml", "? [a, b]\n: 1\n")
                self.assert_dim_error_says(loader, path, "invalid YAML", "unhashable key",
                                           "line 1")

    def test_non_utf8_file_is_dimension_error(self):
        for loader in (load_dimensions, load_fiscal_year_ends):
            with self.subTest(loader=loader.__name__):
                path = self.tmp / "latin1.yaml"
                path.write_bytes("HSG:\n  2017: \"09-30\"  # h\xe9\n".encode("latin-1"))
                self.assert_dim_error_says(loader, path, "not valid UTF-8")


if __name__ == "__main__":
    unittest.main()
