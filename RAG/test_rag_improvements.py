import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fitz
from PIL import Image

from config import GenerationResult, QueryIntent, RAGSettings
from exhaustive import ExhaustiveRetriever
from metadata import Chunk
from model import SyllabusRAG
from query_understanding import QueryAnalysis, QueryUnderstander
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

    def test_passing_question_expands_to_related_policy_sections(self):
        analysis = QueryUnderstander._heuristic(
            "What are the requirements to pass this course?", raw=""
        )

        self.assertEqual(analysis.intent, QueryIntent.CROSS_SECTION)
        self.assertTrue(analysis.needs_multi_chunk)
        self.assertIn("attendance requirements", analysis.sections_to_search)
        self.assertIn("minimum overall grade", analysis.expanded_queries[0])

    def test_fallback_separates_casual_unrelated_and_ambiguous_questions(self):
        self.assertEqual(
            QueryUnderstander._heuristic("Are we friends?", raw="").intent,
            QueryIntent.CASUAL,
        )
        self.assertEqual(
            QueryUnderstander._heuristic("How to cook a burger?", raw="").intent,
            QueryIntent.UNRELATED,
        )
        ambiguous = QueryUnderstander._heuristic(
            "What do I need to complete?", raw=""
        )
        self.assertEqual(ambiguous.intent, QueryIntent.AMBIGUOUS)
        self.assertTrue(ambiguous.needs_clarification)
        clear_course_completion = QueryUnderstander._heuristic(
            "What do I need to complete for this course?", raw=""
        )
        self.assertNotEqual(clear_course_completion.intent, QueryIntent.AMBIGUOUS)
        self.assertFalse(clear_course_completion.needs_clarification)

    def test_query_analysis_parses_contextual_rewrite_and_clarification(self):
        analysis = QueryUnderstander._parse(
            '{"intent":"ambiguous","confidence":0.9,'
            '"rewritten_query":"course project requirements",'
            '"needs_clarification":true,'
            '"clarification_question":"Do you mean the project or the course?"}'
        )

        self.assertEqual(analysis.rewritten_query, "course project requirements")
        self.assertTrue(analysis.needs_clarification)
        self.assertIn("project", analysis.clarification_question)

    def test_model_failure_rewrites_a_follow_up_with_previous_user_question(self):
        understander = QueryUnderstander()
        history = [{"role": "user", "content": "How do I pass this course?"}]

        with patch.object(
            understander, "_model_instance", side_effect=RuntimeError("offline")
        ):
            analysis = understander.analyze("What about attendance?", history)

        self.assertIn("How do I pass this course?", analysis.rewritten_query)
        self.assertIn("What about attendance?", analysis.rewritten_query)


class ConversationalRoutingTests(unittest.TestCase):
    def test_casual_question_skips_syllabus_retrieval(self):
        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.settings = RAGSettings()
        rag.query_understander = Mock()
        rag.query_understander.analyze.return_value = QueryAnalysis(
            intent=QueryIntent.SPECIFIC,
            confidence=0.9,
        )

        result = rag.ask_full("Are we friends?")

        self.assertIn("study companion", result.answer)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.strategy, "conversation")

    def test_passing_question_uses_multi_section_hybrid_retrieval(self):
        source = {
            "chunk_id": "syllabus.pdf::p1::c0",
            "text": "Assessment and grading requirements.",
            "source": "syllabus.pdf",
            "page": 1,
            "score": 0.72,
        }
        retrieved = RetrievalResult(
            strategy=RetrievalStrategy.HYBRID,
            chunks=[source],
            document_context="=== Page 1 ===\nAssessment and grading requirements.",
            scores=[0.72],
            filters_applied=RetrievalFilters(),
            confidence="high",
            path_used="hybrid",
        )
        hybrid = Mock()
        hybrid.retrieve.return_value = retrieved

        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.settings = RAGSettings()
        rag.query_understander = Mock()
        rag.query_understander.analyze.return_value = QueryAnalysis(
            intent=QueryIntent.SPECIFIC,
            confidence=0.9,
        )
        rag._retrievers = {"hybrid": hybrid}
        with patch.object(
            rag,
            "_generate_cited",
            return_value=GenerationResult(
                text="Check the grading and assessment policies [1].",
                model_used="test-model",
                fallback_activated=False,
                retries=0,
                latency_ms=1.0,
            ),
        ):
            result = rag.ask_full(
                "What are the requirements to pass this course?"
            )

        self.assertEqual(result.strategy, RetrievalStrategy.HYBRID.value)
        self.assertEqual(hybrid.retrieve.call_args.args[1], 8)
        searched_sections = hybrid.retrieve.call_args.kwargs["additional_queries"]
        self.assertIn("attendance requirements", searched_sections)
        self.assertIn("examination policy", searched_sections)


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

    def test_hybrid_filters_low_similarity_expansion_candidates(self):
        def result(chunks):
            scores = [chunk["score"] for chunk in chunks]
            return RetrievalResult(
                strategy=RetrievalStrategy.CHUNK,
                chunks=chunks,
                document_context=None,
                scores=scores,
                filters_applied=RetrievalFilters(),
                confidence="high",
            )

        def source(page, score):
            return {
                "chunk_id": f"syllabus.pdf::p{page}::c0",
                "text": f"Policy on page {page}.",
                "source": "syllabus.pdf",
                "page": page,
                "score": score,
                "rects": [],
                "metadata": {},
            }

        class FakeChunkRetriever:
            def retrieve(self, question, top_k, filters):
                if question == "passing":
                    return result([source(1, 0.82)])
                return result([source(3, 0.71), source(2, 0.39)])

        class FakeLongContextRetriever:
            full_text_by_page = {}

        hybrid = HybridRetriever(
            FakeChunkRetriever(),
            FakeLongContextRetriever(),
            RAGSettings(),
        )

        retrieved = hybrid.retrieve(
            "passing",
            top_k=3,
            filters=RetrievalFilters(),
            additional_queries=["grading policy"],
        )

        self.assertEqual([chunk["page"] for chunk in retrieved.chunks], [1, 3])
        self.assertEqual([chunk["score"] for chunk in retrieved.chunks], [0.82, 0.71])


if __name__ == "__main__":
    unittest.main()
