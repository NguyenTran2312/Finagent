import unittest
from unittest.mock import Mock

from langchain_core.documents import Document

from main.refine_questions import (
    filter_document_indices,
    rank_indices,
    refine_question,
    retrieve_refined,
    year_intervals,
)
from retrieval.bm25 import build_bm25
from retrieval.filters import normalize_metadata_filters


class RefineQuestionsTests(unittest.TestCase):
    def test_extracts_ticker_year_range_and_report_scope(self) -> None:
        filters = refine_question(
            "So sánh doanh thu AAA từ 2022 đến 2024, báo cáo riêng lẻ",
            {"AAA", "BBB"},
        )

        self.assertEqual(filters, {
            "tickers": ["AAA"],
            "years": [2022, 2023, 2024],
            "scopes": ["separate"],
        })

    def test_defaults_unspecified_scope_to_consolidated(self) -> None:
        filters = refine_question("Doanh thu năm 2024", {"AAA"})

        self.assertEqual(filters["scopes"], ["consolidated"])

    def test_extracts_common_vietnamese_year_range_phrasings(self) -> None:
        questions = (
            "Doanh thu từ năm 2020 đến năm 2022",
            "Doanh thu giai đoạn từ năm 2020 tới năm 2022",
            "Doanh thu trong giai đoạn 2020 cho đến 2022",
            "Doanh thu năm 2020 - năm 2022",
        )

        for question in questions:
            with self.subTest(question=question):
                filters = refine_question(question, {"AAA"})
                self.assertEqual(filters["years"], [2020, 2021, 2022])

    def test_retrieves_with_metadata_filters_and_original_filter_question(self) -> None:
        documents = [
            Document(
                page_content="Doanh thu AAA năm 2024 hợp nhất",
                metadata={
                    "ticker": "AAA",
                    "report_year": 2024,
                    "scope": "consolidated",
                },
            ),
            Document(
                page_content="Doanh thu AAA năm 2023 hợp nhất",
                metadata={
                    "ticker": "AAA",
                    "report_year": 2023,
                    "scope": "consolidated",
                },
            ),
            Document(
                page_content="Doanh thu BBB năm 2024 hợp nhất",
                metadata={
                    "ticker": "BBB",
                    "report_year": 2024,
                    "scope": "consolidated",
                },
            ),
        ]
        retriever = build_bm25(documents, k=3)

        result = retrieve_refined(
            retriever,
            "Doanh thu",
            filter_question="Doanh thu AAA năm 2024",
        )

        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(len(result["documents"]), 1)
        self.assertEqual(result["documents"][0].metadata["ticker"], "AAA")
        self.assertEqual(result["documents"][0].metadata["report_year"], 2024)
        self.assertEqual(len(result["scores"]), len(result["documents"]))

    def test_excludes_documents_with_zero_bm25_scores(self) -> None:
        documents = [
            Document(
                page_content="document one",
                metadata={"ticker": "AAA", "report_year": 2024, "scope": "consolidated"},
            ),
            Document(
                page_content="document two",
                metadata={"ticker": "AAA", "report_year": 2024, "scope": "consolidated"},
            ),
        ]
        retriever = Mock(
            docs=documents,
            k=2,
            preprocess_func=lambda query: query.split(),
        )
        retriever.vectorizer.get_batch_scores.return_value = [0.0, 0.0]

        result = retrieve_refined(retriever, "AAA 2024 unknownterm", k=2)

        self.assertEqual(result["documents"], [])
        self.assertEqual(result["scores"], [])

    def test_rank_indices_matches_retrieve_refined(self) -> None:
        documents = [
            Document(page_content=text, metadata={
                "ticker": ticker, "report_year": 2024, "scope": "consolidated"})
            for ticker, text in (
                ("AAA", "doanh thu thuần doanh thu"),
                ("AAA", "doanh thu bán hàng"),
                ("AAA", "lợi nhuận gộp"),
                ("AAA", "doanh thu tài chính doanh thu doanh thu"),
                ("BBB", "doanh thu"),
            )
        ]
        bm25 = build_bm25(documents, k=5)
        filters = normalize_metadata_filters(
            {"tickers": ["AAA"], "years": [2024], "scopes": ["consolidated"]})
        indices = filter_document_indices(bm25.docs, filters)

        docs, scores = rank_indices(bm25, "doanh thu", indices, 4)

        expected = retrieve_refined(bm25, "doanh thu", k=4, metadata_filters=filters)
        self.assertEqual(docs, expected["documents"])
        self.assertEqual(scores, expected["scores"])
        self.assertEqual(len(docs), 3)  # the zero-score "lợi nhuận gộp" is dropped
        self.assertEqual(rank_indices(bm25, "doanh thu", [], 3), ([], []))


# Years refine_question returned at d735b2c, before year_intervals was extracted (plan D1).
KNOWN = {"VJC"}
BASELINE_YEARS = {
    "giai đoạn 2020 đến 2023": [2020, 2021, 2022, 2023],
    "2021-2023": [2021, 2022, 2023],
    "năm 2019 – năm 2020": [2019, 2020],
    "2023-2021": [2021, 2023],
    "2022": [2022],
}


class YearIntervalsTests(unittest.TestCase):
    def test_year_intervals_returns_matched_pairs_in_order(self):
        self.assertEqual(year_intervals("Doanh thu VJC từ năm 2020 đến năm 2022 và 2023-2024"),
                         ((2020, 2022), (2023, 2024)))
        self.assertEqual(year_intervals("Doanh thu VJC năm 2022"), ())

    def test_refine_question_years_unchanged_for_ranges_and_endpoints(self):
        for q in ("giai đoạn 2020 đến 2023", "2021-2023", "năm 2019 – năm 2020", "2023-2021", "2022"):
            with self.subTest(q=q):
                self.assertEqual(refine_question(q, KNOWN)["years"], BASELINE_YEARS[q])

    def test_reversed_range_adds_no_year_beyond_its_endpoints(self):
        self.assertEqual(year_intervals("2023-2021"), ((2023, 2021),))
        self.assertEqual(refine_question("2023-2021", KNOWN)["years"], [2021, 2023])


if __name__ == "__main__":
    unittest.main()
