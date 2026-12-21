import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fitz
from docx import Document as WordDocument
from PIL import Image

from config import (
    ExhaustiveResult,
    GenerationResult,
    MatchResult,
    MatchStrategy,
    QueryIntent,
    RAGSettings,
)
from exhaustive import ExhaustiveRetriever
from metadata import Chunk
from model import SyllabusRAG, clean_response
from query_understanding import QueryAnalysis, QueryUnderstander
from retrieval import (
    HybridRetriever,
    RetrievalFilters,
    RetrievalResult,
    RetrievalStrategy,
)
from runtime_evaluation import RuntimeAnswerEvaluator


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

    def test_item_counting_is_distinct_from_literal_occurrence_counting(self):
        item_count = QueryUnderstander._heuristic(
            "How many learning materials are listed?", raw=""
        )
        literal_count = QueryUnderstander._heuristic(
            "How many times is Python mentioned?", raw=""
        )

        self.assertEqual(item_count.intent, QueryIntent.LISTING)
        self.assertTrue(item_count.is_item_count)
        self.assertEqual(literal_count.intent, QueryIntent.COUNTING)
        self.assertFalse(literal_count.is_item_count)

    def test_unrelated_term_does_not_override_syllabus_keywords(self):
        analysis = QueryUnderstander._heuristic(
            "How do I cook a burger for the course project?", raw=""
        )

        self.assertNotEqual(analysis.intent, QueryIntent.UNRELATED)


class ConversationalRoutingTests(unittest.TestCase):
    def test_clean_response_keeps_only_citations_for_displayed_sources(self):
        answer = "The course list is [1] in the syllabus."

        self.assertEqual(clean_response(answer), answer)
        self.assertEqual(
            clean_response(
                "Supported by [1]. Also [2-3]. Unknown [9].",
                source_count=3,
            ),
            "Supported by [1]. Also [2] [3]. Unknown.",
        )

    def test_generation_prompt_uses_retrieved_chunks_and_question(self):
        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.config = SimpleNamespace(primary_model="test-model", max_retries=1)
        rag._attempt_generation = Mock(
            return_value=GenerationResult(
                text="The course meets weekly.",
                model_used="test-model",
                fallback_activated=False,
                retries=0,
                latency_ms=1.0,
            )
        )
        source = {
            "text": "The course meets every Monday. It has a syllabus reference [1].",
            "page": 2,
        }

        rag._generate_answer(
            "When does the course meet?",
            [source],
            "System instructions.",
            "Answer using the evidence.",
        )

        prompt = rag._attempt_generation.call_args.kwargs["prompt"]
        self.assertIn(
            "Retrieved syllabus passages (use their [N] labels for citations):",
            prompt,
        )
        self.assertIn("[1] (p. 2)", prompt)
        self.assertIn("The course meets every Monday.", prompt)
        self.assertIn("(syllabus reference 1)", prompt)
        self.assertIn("Question: When does the course meet?", prompt)
        self.assertNotIn("Additional document context", prompt)
        self.assertNotIn("Recent conversation", prompt)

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

    def test_missing_syllabus_fact_is_not_guessed(self):
        empty_result = RetrievalResult(
            strategy=RetrievalStrategy.CHUNK,
            chunks=[],
            document_context=None,
            scores=[],
            filters_applied=RetrievalFilters(),
            confidence="low",
        )
        chunk_retriever = Mock()
        chunk_retriever.retrieve.return_value = empty_result
        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.settings = RAGSettings()
        rag.query_understander = Mock()
        rag.query_understander.analyze.return_value = QueryAnalysis(
            intent=QueryIntent.SPECIFIC,
            confidence=0.9,
        )
        rag._retrievers = {"chunk": chunk_retriever}

        result = rag.ask_full("What is the minimum passing grade?")

        self.assertIn("provided syllabus", result.answer)
        self.assertIn("can't verify", result.answer)
        self.assertEqual(result.sources, [])

    def test_passing_question_uses_multi_section_hybrid_retrieval(self):
        source = {
            "chunk_id": "syllabus.pdf::p1::c0",
            "text": "Assessment and grading requirements.",
            "source": "syllabus.pdf",
            "page": 1,
            "score": 0.72,
        }
        source_two = {
            "chunk_id": "syllabus.pdf::p3::c0",
            "text": "Examination policy and attendance details.",
            "source": "syllabus.pdf",
            "page": 3,
            "score": 0.68,
        }
        retrieved = RetrievalResult(
            strategy=RetrievalStrategy.HYBRID,
            chunks=[source, source_two],
            document_context="=== Page 1 ===\nAssessment and grading requirements.",
            scores=[0.72, 0.68],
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
        generate_answer = Mock(
            return_value=GenerationResult(
                text="Check the grading policies [1] and examination policy [2].",
                model_used="test-model",
                fallback_activated=False,
                retries=0,
                latency_ms=1.0,
            )
        )
        with patch.object(rag, "_generate_answer", generate_answer):
            result = rag.ask_full(
                "What are the requirements to pass this course?"
            )

        self.assertEqual(result.strategy, RetrievalStrategy.HYBRID.value)
        self.assertIn("[1]", result.answer)
        self.assertIn("[2]", result.answer)
        self.assertEqual(result.sources[0]["page"], 1)
        self.assertEqual(result.sources[1]["page"], 3)
        self.assertEqual(hybrid.retrieve.call_args.args[1], 8)
        searched_sections = hybrid.retrieve.call_args.kwargs["additional_queries"]
        self.assertIn("attendance requirements", searched_sections)
        self.assertIn("examination policy", searched_sections)
        answer_system_prompt = generate_answer.call_args.args[2]
        self.assertIn("first state the facts explicitly supported", answer_system_prompt)
        self.assertIn("do not use fixed headings", answer_system_prompt)
        self.assertNotIn("Begin every answer with", answer_system_prompt)

    def test_item_count_uses_document_wide_evidence_and_counts_distinct_items(self):
        exhaustive = Mock()
        exhaustive.retrieve.return_value = ExhaustiveResult(
            intent=QueryIntent.LISTING,
            total_matches=2,
            matches=[
                MatchResult(
                    chunk_id="syllabus.pdf::p2::c0",
                    text="Quiz 1 | Midterm exam",
                    source="syllabus.pdf",
                    page=2,
                    match_type="semantic",
                    match_text="assessment methods",
                    score=0.82,
                    metadata={},
                )
            ],
            pages_covered=[2],
            sections=["assessment_policy"],
            deduplicated=True,
            match_strategies_used=["exact", "semantic", "entity"],
            latency_ms=1.0,
        )
        rag = SyllabusRAG.__new__(SyllabusRAG)
        rag.settings = RAGSettings()
        rag.config = SimpleNamespace(primary_model="test-model", max_retries=0)
        rag.query_understander = Mock()
        rag.query_understander.analyze.return_value = QueryAnalysis(
            intent=QueryIntent.SPECIFIC,
            confidence=0.9,
        )
        rag.exhaustive_retriever = exhaustive
        rag._attempt_generation = Mock(
            return_value=GenerationResult(
                text="There are two distinct assessment methods.",
                model_used="test-model",
                fallback_activated=False,
                retries=0,
                latency_ms=1.0,
            )
        )

        result = rag.ask_full("How many assessment methods does this course have?")

        self.assertEqual(result.strategy, RetrievalStrategy.EXHAUSTIVE.value)
        self.assertEqual(
            exhaustive.retrieve.call_args.kwargs["match_strategies"],
            [MatchStrategy.EXACT, MatchStrategy.SEMANTIC, MatchStrategy.ENTITY],
        )
        prompt = rag._attempt_generation.call_args.kwargs["prompt"]
        self.assertIn("distinct items explicitly listed", prompt)
        self.assertIn("Do not count repeated mentions as new items", prompt)
        self.assertIn("first state the facts explicitly supported", prompt)
        self.assertIn("do not use fixed headings", prompt)
        self.assertEqual(result.sources[0]["page"], 2)


class FullDocumentCountingTests(unittest.TestCase):
    def test_literal_count_answer_uses_natural_fact_and_context_without_fixed_headings(self):
        rag = SyllabusRAG.__new__(SyllabusRAG)
        result = ExhaustiveResult(
            intent=QueryIntent.COUNTING,
            total_matches=2,
            matches=[
                MatchResult(
                    chunk_id="syllabus.pdf::p1::count1",
                    text="Python appears here.",
                    source="syllabus.pdf",
                    page=1,
                    match_type="exact",
                    match_text="Python",
                    score=1.0,
                    metadata={"keyword": "Python"},
                ),
                MatchResult(
                    chunk_id="syllabus.pdf::p1::count2",
                    text="Python is used later.",
                    source="syllabus.pdf",
                    page=1,
                    match_type="exact",
                    match_text="Python",
                    score=1.0,
                    metadata={"keyword": "Python"},
                ),
            ],
            pages_covered=[1],
            sections=[],
            deduplicated=True,
            match_strategies_used=["exact"],
            latency_ms=0.0,
        )

        answer = rag._format_counting_answer(
            "How many times is Python mentioned?", result, "en"
        )

        self.assertIn("exact term 'Python' appears 2 times", answer)
        self.assertIn("excludes the same letters inside longer words", answer)
        self.assertNotIn("Documented Facts:", answer)
        self.assertNotIn("Interpretation:", answer)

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

    def test_exhaustive_search_keeps_repeated_word_occurrences_across_overlapping_chunks(self):
        chunks = [
            Chunk(
                chunk_id=f"syllabus.pdf::p1::c{index}",
                text=text,
                source="syllabus.pdf",
                page=1,
                course_id=None,
                semester=None,
                doc_type="syllabus",
                chunk_index=index,
            )
            for index, text in enumerate(("exam schedule", "exam schedule exam"))
        ]
        retriever = ExhaustiveRetriever(
            chunks=chunks,
            full_text_by_page={1: "exam schedule exam"},
            embedding_manager=None,
            settings=RAGSettings(),
            full_document_text="exam schedule exam",
        )

        result = retriever.retrieve(
            "How many exam occurrences?",
            match_strategies=[MatchStrategy.EXACT],
        )
        self.assertEqual(
            sum(match.match_text.casefold() == "exam" for match in result.matches),
            2,
        )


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

    def test_selectable_pdf_text_does_not_trigger_ocr(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "selectable.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text((72, 72), "A sufficiently long selectable syllabus passage.")
            document.save(path)
            document.close()

            rag = SyllabusRAG.__new__(SyllabusRAG)
            rag.pdf_path = path
            rag.settings = RAGSettings()
            rag.full_text_by_page = {}
            rag._ocr_image = Mock(side_effect=AssertionError("OCR should not run"))

            chunks = rag._extract_chunks()

        self.assertTrue(chunks)
        self.assertEqual(
            chunks[0].metadata["extraction_method"],
            "text",
        )
        rag._ocr_image.assert_not_called()

    def test_mixed_pdf_ocr_recovers_missing_page_text_and_preserves_native_text(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (80, 120), color="white").save(image_buffer, format="PNG")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "mixed.pdf"
            document = fitz.open()
            first_page = document.new_page()
            first_page.insert_text(
                (72, 72),
                "Selectable course syllabus content with enough readable text.",
            )
            second_page = document.new_page()
            second_page.insert_text((72, 72), "Table 2")
            second_page.insert_image(second_page.rect, stream=image_buffer.getvalue())
            document.save(path)
            document.close()

            rag = SyllabusRAG.__new__(SyllabusRAG)
            rag.pdf_path = path
            rag.settings = RAGSettings()
            rag.full_text_by_page = {}
            rag._ocr_image = Mock(
                return_value="Table 2\nMinimum passing grade\nĐiều kiện tiên quyết"
            )

            chunks = rag._extract_chunks()

        self.assertTrue(any(chunk.page == 1 for chunk in chunks))
        recovered = [chunk for chunk in chunks if chunk.page == 2]
        self.assertTrue(recovered)
        self.assertIn("Minimum passing grade", "\n".join(chunk.text for chunk in recovered))
        self.assertIn("Điều kiện tiên quyết", "\n".join(chunk.text for chunk in recovered))
        self.assertEqual(recovered[0].metadata["extraction_method"], "text+ocr")
        self.assertEqual(recovered[0].metadata["section_title"], "Table 2")
        rag._ocr_image.assert_called_once()

    def test_image_upload_uses_ocr_and_enters_shared_chunk_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "image.png"
            Image.new("RGB", (40, 40), color="white").save(path)

            rag = SyllabusRAG.__new__(SyllabusRAG)
            rag.pdf_path = path
            rag.settings = RAGSettings()
            rag._ocr_image = Mock(return_value="Điều kiện tiên quyết")
            rag.full_text_by_page = {}

            chunks = rag._extract_chunks()

        self.assertTrue(chunks)
        self.assertEqual(chunks[0].metadata["extraction_method"], "ocr")
        self.assertIn("Điều kiện tiên quyết", chunks[0].text)
        rag._ocr_image.assert_called_once()

    def test_docx_preserves_heading_section_and_table_content(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "syllabus.docx"
            document = WordDocument()
            document.add_heading("Assessment Methods", level=1)
            document.add_paragraph("Complete the final examination.")
            table = document.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Assessment"
            table.cell(0, 1).text = "Weight"
            table.cell(1, 0).text = "Final project"
            table.cell(1, 1).text = "40%"
            document.save(path)

            rag = SyllabusRAG.__new__(SyllabusRAG)
            rag.pdf_path = path
            rag.settings = RAGSettings()

            chunks = rag._extract_chunks()

        self.assertTrue(chunks)
        section_chunks = [
            chunk for chunk in chunks
            if chunk.metadata["section_title"] == "Assessment Methods"
        ]
        self.assertTrue(section_chunks)
        self.assertTrue(all(chunk.metadata["extraction_method"] == "docx" for chunk in chunks))
        self.assertIn("Final project | 40%", "\n".join(chunk.text for chunk in section_chunks))


class RuntimeEvaluationTests(unittest.TestCase):
    def test_evaluator_accepts_structured_passing_result(self):
        payload = (
            '{"status":"passed","criteria":{"faithfulness":{"status":"passed"},'
            '"relevance":{"status":"passed"},"evidence_coverage":{"status":"passed"},'
            '"completeness":{"status":"passed"}},"missing_information":[],' 
            '"weaknesses":[],"recovery_action":"none"}'
        )
        evaluator = RuntimeAnswerEvaluator(lambda prompt: payload)
        result = evaluator.evaluate(
            "What is the final exam weight?",
            "The final exam is 40% [1].",
            [{"text": "Final exam: 40%", "source": "syllabus.pdf", "page": 3}],
        )
        self.assertTrue(result.passed)

    def test_evaluator_marks_malformed_output_as_error(self):
        evaluator = RuntimeAnswerEvaluator(lambda prompt: "not json")
        result = evaluator.evaluate("Question", "Answer", [])
        self.assertEqual(result.status, "error")
        self.assertFalse(result.passed)
        self.assertEqual(
            result.recovery_action,
            "retry_evidence_expansion",
        )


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
