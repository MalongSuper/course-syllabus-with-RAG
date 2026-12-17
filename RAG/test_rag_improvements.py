import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fitz
from PIL import Image

from config import QueryIntent, RAGSettings
from exhaustive import ExhaustiveRetriever
from metadata import Chunk
from model import SyllabusRAG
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


class ImageOcrTests(unittest.TestCase):
    def test_ocr_preserves_vietnamese_text_in_index_chunks(self):
        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.pdf_path = Path("syllabus.png")
        rag.settings = RAGSettings()
        chunks = []

        rag._chunks_from_ocr_page(
            "Điểm thi cuối kỳ và điều kiện tiên quyết.",
            page_number=1,
            chunks=chunks,
        )

        self.assertTrue(chunks)
        self.assertEqual(chunks[0].page, 1)
        self.assertEqual(chunks[0].source, "syllabus.png")
        self.assertTrue(chunks[0].metadata["ocr"])
        self.assertIn("Điểm thi", chunks[0].text)

    def test_image_ocr_uses_configured_gemini_model(self):
        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.pdf_path = Path("syllabus.jpg")
        rag.config = SimpleNamespace(
            primary_model="gemini-primary",
            fallback_model="gemini-fallback",
            max_retries=0,
            request_timeout=5,
        )
        response = SimpleNamespace(text="Course examination schedule")
        with patch("model.genai.GenerativeModel") as model_factory:
            model_factory.return_value.generate_content.return_value = response
            text = rag._ocr_image(Image.new("RGB", (20, 20)))

        self.assertEqual(text, response.text)
        self.assertEqual(model_factory.call_args.args[0], "gemini-primary")

    def test_scanned_pdf_page_uses_ocr_and_keeps_original_page_number(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (80, 120), color="white").save(image_buffer, format="PNG")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "scanned.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_image(page.rect, stream=image_buffer.getvalue())
            document.save(path)
            document.close()

            rag = SyllabusRAG.__new__(SyllabusRAG)
            rag.pdf_path = path
            rag.settings = RAGSettings()
            rag.full_text_by_page = {}
            rag._ocr_image = Mock(return_value="Final examination: week 14.")

            chunks = rag._extract_chunks()

        self.assertTrue(chunks)
        self.assertEqual(rag.full_text_by_page[1], "Final examination: week 14.")
        self.assertTrue(all(chunk.page == 1 for chunk in chunks))
        rag._ocr_image.assert_called_once()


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
