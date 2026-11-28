"""Read-only extraction of verified fiscal year-ends (synthetic SQLite only)."""

import importlib.util
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.semantic.dimensions import load_fiscal_year_ends

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "extract_fiscal_year_ends", PROJECT_ROOT / "scripts" / "extract_fiscal_year_ends.py")
fye = importlib.util.module_from_spec(_spec)
sys.modules["extract_fiscal_year_ends"] = fye
_spec.loader.exec_module(fye)

HSG_TEXT = "Báo cáo tài chính cho năm tài chính kết thúc ngày 30 tháng 9 năm 2017"
FIT_TEXT = "Báo cáo tài chính cho năm tài chính kết thúc ngày 31 tháng 12 năm 2015"
HSG_DEC = "Báo cáo cho năm tài chính kết thúc ngày 31 tháng 12 năm 2017"


class ExtractFiscalYearEndsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.db = self.dir / "corpus.sqlite3"
        self._rows = [
            ("HSG", 2017, HSG_TEXT), ("HSG", 2017, HSG_TEXT),
            ("FIT", 2015, FIT_TEXT), ("AAA", 2016, "Báo cáo không có ngày"),
        ]

    def _build(self, extra=()):
        con = sqlite3.connect(self.db)
        try:
            con.execute("CREATE TABLE documents (doc_id INTEGER PRIMARY KEY, ticker TEXT, "
                        "report_year INTEGER, source_text TEXT)")
            con.executemany("INSERT INTO documents (ticker, report_year, source_text) "
                            "VALUES (?, ?, ?)", [*self._rows, *extra])
            con.commit()
        finally:
            con.close()

    def test_unanimous_entries(self):
        self._build()
        entries, _ = fye.extract(self.db)
        self.assertEqual(entries, {"FIT": {2015: "12-31"}, "HSG": {2017: "09-30"}})

    def test_conflict_goes_to_report(self):
        self._build([("HSG", 2017, HSG_DEC)])
        entries, report = fye.extract(self.db)
        self.assertNotIn("HSG", entries)
        line = next(l for l in report if "HSG" in l and "2017" in l)
        self.assertIn("09-30", line)
        self.assertIn("12-31", line)

    def test_date_without_marker_is_not_a_fiscal_end(self):
        self._build([("BBB", 2015, "Hà Nội, ngày 31 tháng 12 năm 2015")])
        entries, report = fye.extract(self.db)
        self.assertNotIn("BBB", entries)
        self.assertTrue(any("BBB" in l and "no parseable end date" in l for l in report))

    def test_unparseable_goes_to_report(self):
        self._build()
        entries, report = fye.extract(self.db)
        self.assertNotIn("AAA", entries)
        self.assertTrue(any("AAA" in l for l in report))

    def test_report_year_mismatch_goes_to_report(self):
        self._build([("FIT", 2016, FIT_TEXT)])
        entries, report = fye.extract(self.db)
        self.assertEqual(entries["FIT"], {2015: "12-31"})
        self.assertTrue(any("FIT" in l and "report_year" in l for l in report))

    def test_output_loads_with_layer_loader(self):
        self._build()
        out = self.dir / "tmp.yaml"
        with redirect_stdout(io.StringIO()):
            code = fye.main(["--db", str(self.db), "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(load_fiscal_year_ends(out),
                         {"FIT": {2015: (12, 31)}, "HSG": {2017: (9, 30)}})

    def test_leap_year_end_is_valid(self):
        self._build([("LLL", 2016, "cho năm tài chính kết thúc ngày 29 tháng 2 năm 2016")])
        entries, _ = fye.extract(self.db)
        self.assertEqual(entries["LLL"], {2016: "02-29"})

    def test_non_leap_feb_29_is_unparseable(self):
        self._build([("NNN", 2017, "cho năm tài chính kết thúc ngày 29 tháng 2 năm 2017")])
        entries, report = fye.extract(self.db)
        self.assertNotIn("NNN", entries)
        self.assertTrue(any("NNN" in l and "no parseable end date" in l for l in report))

    def test_ordinary_valid_date(self):
        self._build([("OOO", 2018, "cho năm tài chính kết thúc ngày 30 tháng 6 năm 2018")])
        entries, _ = fye.extract(self.db)
        self.assertEqual(entries["OOO"], {2018: "06-30"})

    def test_database_opened_read_only(self):
        self._build()
        before = os.stat(self.db).st_mtime_ns
        fye.extract(self.db)
        self.assertEqual(os.stat(self.db).st_mtime_ns, before)
        con = sqlite3.connect(f"file:{self.db.as_posix()}?mode=ro", uri=True)
        con.close()


if __name__ == "__main__":
    unittest.main()
