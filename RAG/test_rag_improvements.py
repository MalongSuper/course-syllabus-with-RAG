import unittest

from config import QueryIntent, RAGSettings
from exhaustive import ExhaustiveRetriever
from metadata import Chunk
from query_understanding import QueryUnderstander
from retrieval import (
    HybridRetriever,
    RetrievalFilters,
    RetrievalResult,
    RetrievalStrategy,
)


class QueryUnderstandingTests(unittest.TestCase):
    def test_numeric_fact_question_is_not_a_literal_mention_count(self):
        analysis = QueryUnderstander._heuristic(
            "How many points do I need to pass?", raw=""
        )

        self.assertNotEqual(analysis.intent, QueryIntent.COUNTING)
        self.assertEqual(analysis.count_terms, [])

    def test_literal_mention_count_extracts_term(self):
        for question in (
            "How many times is Python mentioned?",
            "How many times does the syllabus mention Python?",
            "How many occurrences of Python are there?",
        ):
            with self.subTest(question=question):
                analysis = QueryUnderstander._heuristic(question, raw="")

                self.assertEqual(analysis.intent, QueryIntent.COUNTING)
                self.assertEqual(analysis.count_terms, ["Python"])


class FullDocumentCountingTests(unittest.TestCase):
    def test_counts_repeated_occurrences_without_chunk_overlap_inflation(self):
        chunk = Chunk(
            chunk_id="syllabus.pdf::p1::c0",
            text="Python appears more than once.",
            source="syllabus.pdf",
            page=1,
            course_id=None,
            semester=None,
            doc_type="syllabus",
            chunk_index=0,
        )
        retriever = ExhaustiveRetriever(
            chunks=[chunk],
            full_text_by_page={1: "Python, python, and CPython."},
            embedding_manager=None,
            settings=RAGSettings(),
            full_document_text="Python, python, and CPython.",
        )

        result = retriever.count_keyword("Python")

        self.assertEqual(result.total_matches, 2)
        self.assertEqual(result.pages_covered, [1])
        self.assertEqual([match.source for match in result.matches], ["syllabus.pdf"] * 2)
        self.assertEqual([match.page for match in result.matches], [1, 1])


class HybridRetrievalTests(unittest.TestCase):
    def test_additional_queries_contribute_distinct_pages_and_context(self):
        def result(page, text, score):
            source = {
                "chunk_id": f"syllabus.pdf::p{page}::c0",
                "text": text,
                "source": "syllabus.pdf",
                "page": page,
                "score": score,
                "rects": [],
                "metadata": {},
            }
            return RetrievalResult(
                strategy=RetrievalStrategy.CHUNK,
                chunks=[source],
                document_context=None,
                scores=[score],
                filters_applied=RetrievalFilters(),
                confidence="high",
            )

        class FakeChunkRetriever:
            def retrieve(self, question, top_k, filters):
                return result(1, "Examination schedule", 0.9) if question == "test" else result(
                    3, "Prerequisites", 0.8
                )

        class FakeLongContextRetriever:
            full_text_by_page = {
                1: "Examination schedule on page 1.",
                3: "Prerequisites on page 3.",
            }

            def _summarize_block(self, text, pages):
                return text

        hybrid = HybridRetriever(
            FakeChunkRetriever(),
            FakeLongContextRetriever(),
            RAGSettings(),
        )

        result = hybrid.retrieve(
            "test",
            top_k=2,
            filters=RetrievalFilters(),
            additional_queries=["prerequisites"],
        )

        self.assertEqual([chunk["page"] for chunk in result.chunks], [1, 3])
        self.assertIn("Prerequisites on page 3.", result.document_context)


if __name__ == "__main__":
    unittest.main()
