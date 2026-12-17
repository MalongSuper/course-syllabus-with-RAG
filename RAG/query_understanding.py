"""Gemini-powered query understanding for the syllabus RAG pipeline.

Replaces keyword-only intent guessing with a model that:

* identifies the user's real intent (implicit questions, synonyms, open-ended
  and analytical questions),
* expands the question with relevant syllabus synonyms,
* decides which syllabus sections should be searched,
* decides whether multi-chunk or full-document analysis is needed.

Only the *question* is sent to the model -- never the full syllabus -- so this
step adds latency but no long-context cost.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import google.generativeai as genai

from config import QueryIntent, RAGSettings

logger = logging.getLogger(__name__)

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")


@dataclass
class QueryAnalysis:
    """Structured understanding of a user question."""

    intent: QueryIntent
    confidence: float
    expanded_queries: list[str] = field(default_factory=list)
    sections_to_search: list[str] = field(default_factory=list)
    count_terms: list[str] = field(default_factory=list)
    needs_full_document: bool = False
    needs_multi_chunk: bool = False
    is_open_ended: bool = False
    reasoning: str = ""
    raw: str = ""


class QueryUnderstander:
    """Analyzes user questions with the Gemini API.

    Falls back to a lightweight heuristic if the model call fails or returns
    unparsable output, so the chatbot never hard-fails on query understanding.
    """

    _SYSTEM_PROMPT = """You are a query-understanding module for a course syllabus assistant.
Analyze the student's question about a course syllabus and return ONLY a JSON object.

Fields:
- "intent": one of "specific", "cross_section", "counting", "listing", "open_ended", "unknown"
- "confidence": 0.0 to 1.0
- "expanded_queries": up to 3 alternative phrasings that use syllabus synonyms (e.g. "test" -> "examination", "pass" -> "grading/passing criteria", "before" -> "prerequisite")
- "sections_to_search": syllabus sections likely to hold the answer (e.g. ["grading system", "examination schedule", "prerequisites", "assignments", "weekly topics", "learning outcomes", "course overview"])
- "count_terms": for literal mention-count questions only, the exact term(s) whose occurrences should be counted; otherwise []
- "needs_full_document": true if answering requires scanning the whole document (counting occurrences, comparing sections, overall structure, repeated topics)
- "needs_multi_chunk": true if the answer likely combines information from multiple sections or pages
- "is_open_ended": true if the question asks for interpretation/opinion rather than locating a fact (e.g. "Is this course difficult?", "Is the workload too heavy?")
- "reasoning": one short sentence explaining the classification

Only classify a question as "counting" when it asks how many times a term is mentioned or for literal occurrences. Questions asking for syllabus facts such as how many points are needed to pass or how many exams there are are not literal mention-count questions; classify them as "specific", "cross_section", or "listing" as appropriate.

Question: {question}

Return only the JSON object, no markdown fences, no extra text."""

    def __init__(self, settings: RAGSettings | None = None, model_name: str | None = None) -> None:
        self.settings = settings or RAGSettings()
        self.model_name = model_name or "gemini-3.5-flash-lite"
        self._model = None

    def _model_instance(self):
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    def analyze(self, question: str) -> QueryAnalysis:
        """Return a QueryAnalysis for the question, with heuristic fallback."""
        prompt = self._SYSTEM_PROMPT.format(question=question)
        try:
            model = self._model_instance()
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.0,
                    max_output_tokens=400,
                ),
            )
            text = response.text or ""
            analysis = self._parse(text)
            analysis.raw = text
            return analysis
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            logger.warning("Query understanding failed: %s", exc)
            return self._heuristic(question, raw="")

    # ------------------------------------------------------------------ parsing

    @staticmethod
    def _parse(text: str) -> QueryAnalysis:
        data: dict[str, Any] = {}
        match = _JSON_BLOCK.search(text)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = {}

        intent_str = str(data.get("intent", "unknown")).lower()
        try:
            intent = QueryIntent(intent_str)
        except ValueError:
            intent = QueryIntent.UNKNOWN

        def string_list(key: str, limit: int) -> list[str]:
            value = data.get(key)
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list):
                return []
            return [str(item) for item in value[:limit] if str(item).strip()]

        return QueryAnalysis(
            intent=intent,
            confidence=float(data.get("confidence", 0.5) or 0.5),
            expanded_queries=string_list("expanded_queries", 3),
            sections_to_search=string_list("sections_to_search", 6),
            count_terms=string_list("count_terms", 3),
            needs_full_document=bool(data.get("needs_full_document", False)),
            needs_multi_chunk=bool(data.get("needs_multi_chunk", False)),
            is_open_ended=bool(data.get("is_open_ended", False)),
            reasoning=str(data.get("reasoning", "")),
        )

    # ------------------------------------------------------------------ heuristic fallback

    @staticmethod
    def _heuristic(question: str, raw: str) -> QueryAnalysis:
        q = question.lower()
        counting = any(
            p in q
            for p in [
                "how many times",
                "how often",
                "how frequently",
                "count the",
                "count occurrences",
                "number of times",
                "times is",
                "times are",
                "mentioned",
                "mention count",
                "occurrences of",
            ]
        )
        listing = any(p in q for p in ["list all", "every ", "all ", "which weeks", "identify every"])
        cross = any(p in q for p in ["compare", "throughout", "progression", "overview", "overall", "entire", "relationship", "build on", "build upon", "contradict", "consistent"])
        open_ended = any(
            p in q
            for p in [
                "is this course", "do you think", "too heavy", "too many",
                "suitable", "difficult", "easy", "hard", "interest",
                "how could i pass", "how can i pass", "pass this course",
            ]
        )

        if counting:
            intent, confidence = QueryIntent.COUNTING, 0.6
        elif listing:
            intent, confidence = QueryIntent.LISTING, 0.6
        elif cross:
            intent, confidence = QueryIntent.CROSS_SECTION, 0.6
        elif open_ended:
            intent, confidence = QueryIntent.OPEN_ENDED, 0.5
        else:
            intent, confidence = QueryIntent.SPECIFIC, 0.5

        count_terms: list[str] = []
        if counting:
            term_patterns = [
                r"\b(?:mention(?:s|ed)?|occurrences? of)\s+(.+?)(?:\s+(?:in|are there|is there)\b|[?.!]|$)",
                r"\bhow many times\s+(?:(?:is|are|does|do)\s+)?(.+?)\s+(?:(?:is|are)\s+)?(?:mentioned|mention|mentions|appear(?:s)?|occur(?:s)?)\b",
                r"\bhow often\s+(?:(?:does|do|is|are)\s+)?(.+?)\s+(?:appear(?:s)?|occur(?:s)?|mentioned)\b",
                r"\bcount\s+(.+?)\s+occurrences?\b",
            ]
            for pattern in term_patterns:
                match = re.search(pattern, question, re.IGNORECASE)
                if match:
                    count_terms = [
                        term.strip(" \t\r\n.,!?;:\"'")
                        for term in re.split(r"\s+(?:and|or)\s+", match.group(1))
                        if term.strip(" \t\r\n.,!?;:\"'")
                    ][:3]
                    break

        return QueryAnalysis(
            intent=intent,
            confidence=confidence,
            expanded_queries=[],
            sections_to_search=[],
            count_terms=count_terms,
            needs_full_document=counting or cross,
            needs_multi_chunk=cross or open_ended,
            is_open_ended=open_ended,
            reasoning=f"Heuristic fallback: intent={intent.value}",
            raw=raw,
        )
