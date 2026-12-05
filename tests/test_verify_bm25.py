"""docker/verify_bm25.py: fingerprint and comparison on a synthetic BM25 index (no corpus, no GPU)."""

import copy
import importlib.util
import unittest
from pathlib import Path

from langchain_core.documents import Document

from retrieval.bm25 import build_bm25

_SPEC = importlib.util.spec_from_file_location(
    "verify_bm25", Path(__file__).resolve().parents[1] / "docker" / "verify_bm25.py")
verify_bm25 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify_bm25)


def _doc(chunk_id, text, ticker="AAA", year=2020, scope="consolidated"):
    return Document(page_content=text, metadata={"chunk_id": chunk_id, "ticker": ticker,
                                                 "report_year": year, "scope": scope})


DOCS = [
    _doc("a:table:1", "doanh thu thuần bán hàng 100"),
    _doc("a:table:2", "giá vốn hàng bán 60 doanh thu"),
    _doc("a:table:3", "tiền và các khoản tương đương tiền"),
    _doc("b:table:1", "doanh thu thuần 500", ticker="BBB"),
    _doc("a:table:9", "doanh thu thuần năm trước", year=2019),
]
REQUESTS = [{"ticker": "aaa ", "scope": "consolidated", "report_year": 2020, "leaf_id": "revenue"},
            {"ticker": "CCC", "scope": "consolidated", "report_year": 2020, "leaf_id": "revenue"}]


def _query(request):
    return "doanh thu thuần"


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.reference = verify_bm25.fingerprint(build_bm25(DOCS, k=20), 20, REQUESTS, _query)

    def test_filters_before_scoring_and_ranks_non_zero_scores(self):
        first, missing = self.reference["requests"]
        self.assertEqual(first["candidates"], 3)  # AAA / 2020 / consolidated only
        self.assertEqual(first["ranked"], ["a:table:1", "a:table:2"])  # a:table:3 scores 0
        self.assertTrue(all(score > 0 for score in first["scores"]))
        self.assertEqual((missing["candidates"], missing["ranked"], missing["scores"]), (0, [], []))
        self.assertEqual(self.reference["document_count"], len(DOCS))

    def test_rebuilt_identical_index_passes(self):
        rebuilt = verify_bm25.fingerprint(build_bm25(copy.deepcopy(DOCS), k=20), 20, REQUESTS, _query)
        self.assertEqual(verify_bm25.compare(self.reference, rebuilt), [])

    def test_score_within_tolerance_passes(self):
        observed = copy.deepcopy(self.reference)
        observed["requests"][0]["scores"][0] *= 1 + 1e-12
        self.assertEqual(verify_bm25.compare(self.reference, observed), [])

    def test_score_outside_tolerance_fails(self):
        observed = copy.deepcopy(self.reference)
        observed["requests"][0]["scores"][0] *= 1 + 1e-6
        self.assertEqual(len(verify_bm25.compare(self.reference, observed)), 1)

    def test_non_finite_score_fails(self):
        observed = copy.deepcopy(self.reference)
        observed["requests"][0]["scores"][0] = float("nan")
        self.assertEqual(len(verify_bm25.compare(self.reference, observed)), 1)

    def test_truncated_observed_scores_fail(self):
        observed = copy.deepcopy(self.reference)
        observed["requests"][0]["scores"].pop()
        self.assertEqual(verify_bm25.compare(self.reference, observed),
                         ["aaa /consolidated/2020/revenue: observed has 1 scores for 2 ranked ids"])

    def test_truncated_reference_scores_fail(self):
        reference = copy.deepcopy(self.reference)
        reference["requests"][0]["scores"].pop()
        self.assertEqual(verify_bm25.compare(reference, self.reference),
                         ["aaa /consolidated/2020/revenue: reference has 1 scores for 2 ranked ids"])

    def test_reordered_ids_fail(self):
        observed = copy.deepcopy(self.reference)
        observed["requests"][0]["ranked"].reverse()
        problems = verify_bm25.compare(self.reference, observed)
        self.assertEqual(problems, ["aaa /consolidated/2020/revenue: ranked differs"])

    def test_changed_document_fails(self):
        changed = copy.deepcopy(DOCS)
        changed[2].metadata["scope"] = "separate"
        observed = verify_bm25.fingerprint(build_bm25(changed, k=20), 20, REQUESTS, _query)
        problems = verify_bm25.compare(self.reference, observed)
        self.assertTrue(any(problem.startswith("docs_sha256") for problem in problems))
        self.assertIn("aaa /consolidated/2020/revenue: candidates differs", problems)

    def test_k_and_request_count_differences_fail(self):
        observed = copy.deepcopy(self.reference)
        observed["k"] = 5
        observed["requests"].pop()
        problems = verify_bm25.compare(self.reference, observed)
        self.assertEqual(len(problems), 2)
        self.assertTrue(problems[0].startswith("k:") and problems[1].startswith("request count"))


if __name__ == "__main__":
    unittest.main()
