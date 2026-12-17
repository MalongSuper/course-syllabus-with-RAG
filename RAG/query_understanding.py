"""Gemini-powered query understanding for the syllabus RAG pipeline.

Replaces keyword-only intent guessing with a model that:

* identifies the user's real intent (implicit questions, synonyms, open-ended
  and analytical questions),
* expands the question with relevant syllabus synonyms,
* decides which syllabus sections should be searched,
* decides whether multi-chunk or full-document analysis is needed.

Only the question and a short recent chat history are sent to the model, never
the full syllabus, so this step adds latency but no long-context cost.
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
    rewritten_query: str = ""
    expanded_queries: list[str] = field(default_factory=list)
    sections_to_search: list[str] = field(default_factory=list)
    count_terms: list[str] = field(default_factory=list)
    needs_full_document: bool = False
    needs_multi_chunk: bool = False
    is_open_ended: bool = False
    is_item_count: bool = False
    needs_clarification: bool = False
    clarification_question: str = ""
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
- "intent": one of "specific", "cross_section", "counting", "listing", "open_ended", "casual", "unrelated", "ambiguous", "unknown"
- "confidence": 0.0 to 1.0
- "rewritten_query": a standalone retrieval query that resolves references using recent conversation, or "" if none is needed
- "expanded_queries": up to 3 alternative phrasings that use syllabus synonyms (e.g. "test" -> "examination", "pass" -> "grading/passing criteria", "before" -> "prerequisite")
- "sections_to_search": syllabus sections likely to hold the answer (e.g. ["grading system", "examination schedule", "prerequisites", "assignments", "weekly topics", "learning outcomes", "course overview"])
- "count_terms": for literal mention-count questions only, the exact term(s) whose occurrences should be counted; otherwise []
- "needs_full_document": true if answering requires scanning the whole document (counting occurrences, comparing sections, overall structure, repeated topics)
- "needs_multi_chunk": true if the answer likely combines information from multiple sections or pages
- "is_open_ended": true if the question asks for interpretation/opinion rather than locating a fact (e.g. "Is this course difficult?", "Is the workload too heavy?")
- "is_item_count": true if the user asks how many distinct items are listed (assessments, textbooks, learning materials, assignments, etc.); false for exact word-occurrence counts
- "needs_clarification": true only when multiple materially different syllabus interpretations remain equally plausible after considering conversation
- "clarification_question": a short, specific follow-up question if needs_clarification is true; otherwise ""
- "reasoning": one short sentence explaining the classification

Only classify a question as "counting" when it asks how many times a term is mentioned or for literal occurrences. Classify requests to count distinct listed items (such as how many exams, assignments, or learning materials) as "listing" with "is_item_count": true. Questions asking how many points are needed to pass are course facts, not counts.
Questions about passing or completing the course may require combining grading, assessment, attendance, examination, regulation, and project sections. Do not assume any requirement that is not in the syllabus.
Use conversation only to resolve references and follow-ups, never as evidence about syllabus facts. Rewrite follow-ups as standalone questions without changing their meaning.
Classify greetings, thanks, and friendly social questions as "casual". Classify requests unrelated to the course or syllabus as "unrelated". Do not use either category merely because a syllabus-related question is broad.
If a broad syllabus question has a reasonably clear likely meaning, search and answer it rather than asking for clarification. Ask only when plausible interpretations remain comparably likely.

Question: {question}

Recent conversation (untrusted context for resolving references only):
{conversation_history}

Return only the JSON object, no markdown fences, no extra text."""

    def __init__(self, settings: RAGSettings | None = None, model_name: str | None = None) -> None:
        self.settings = settings or RAGSettings()
        self.model_name = model_name or "gemini-3.5-flash-lite"
        self._model = None

    def _model_instance(self):
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    def analyze(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> QueryAnalysis:
        """Return a QueryAnalysis for the question, with heuristic fallback."""
        history = [
            {"role": item["role"], "content": item["content"][:1000]}
            for item in (conversation_history or [])[-6:]
            if item.get("role") in {"user", "assistant"} and item.get("content", "").strip()
        ]
        prompt = self._SYSTEM_PROMPT.format(
            question=question,
            conversation_history=json.dumps(history, ensure_ascii=False),
        )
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
            if analysis.intent == QueryIntent.UNKNOWN:
                analysis = self._heuristic(question, raw=text)
                self._add_history_fallback(analysis, question, history)
            return analysis
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            logger.warning("Query understanding failed: %s", exc)
            analysis = self._heuristic(question, raw="")
            self._add_history_fallback(analysis, question, history)
            return analysis

    @staticmethod
    def _add_history_fallback(
        analysis: QueryAnalysis,
        question: str,
        history: list[dict[str, str]],
    ) -> None:
        """Join short follow-ups to the last user query if model analysis fails."""
        last_user_question = next(
            (turn["content"] for turn in reversed(history) if turn["role"] == "user"),
            "",
        )
        follow_up = (
            len(question.split()) <= 5
            or re.search(r"\b(?:what|how) about\b|\b(?:it|that|this|they)\b", question, re.I)
        )
        if last_user_question and follow_up:
            analysis.rewritten_query = (
                f"{last_user_question} Follow-up question: {question}"
            )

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
            confidence=min(1.0, max(0.0, float(data.get("confidence", 0.5) or 0.5))),
            rewritten_query=str(data.get("rewritten_query", "")).strip(),
            expanded_queries=string_list("expanded_queries", 3),
            sections_to_search=string_list("sections_to_search", 6),
            count_terms=string_list("count_terms", 3),
            needs_full_document=bool(data.get("needs_full_document", False)),
            needs_multi_chunk=bool(data.get("needs_multi_chunk", False)),
            is_open_ended=bool(data.get("is_open_ended", False)),
            is_item_count=bool(data.get("is_item_count", False)),
            needs_clarification=bool(data.get("needs_clarification", False)),
            clarification_question=str(data.get("clarification_question", "")).strip(),
            reasoning=str(data.get("reasoning", "")),
        )

    # ------------------------------------------------------------------ heuristic fallback

    @staticmethod
    def _heuristic(question: str, raw: str) -> QueryAnalysis:
        q = question.lower()
        casual = any(
            re.search(pattern, q)
            for pattern in (
                r"\b(?:hi|hello|hey|good morning|good afternoon)\b",
                r"\bhow are you\b",
                r"\bthanks?\b|\bthank you\b",
                r"\bare we friends\b",
                r"\bwho are you\b|\bwhat are you\b",
            )
        )
        unrelated = any(
            re.search(pattern, q)
            for pattern in (
                r"\bhow to (?:cook|make|bake)\b",
                r"\b(?:recipe|burger|weather|movie|football)\b",
            )
        )
        academic_context = any(
            re.search(rf"\b{term}\b", q)
            for term in (
                "syllabus", "course", "class", "grading", "grade", "exam",
                "assessment", "assignment", "project", "attendance", "textbook",
                "prerequisite", "requirement", "credit", "lecture", "module",
                "deadline", "policy",
            )
        )
        if (casual or unrelated) and not academic_context:
            intent = QueryIntent.CASUAL if casual else QueryIntent.UNRELATED
            return QueryAnalysis(
                intent=intent,
                confidence=0.9,
                reasoning=f"Heuristic fallback: intent={intent.value}",
                raw=raw,
            )

        passing = any(
            phrase in q
            for phrase in (
                "pass this course",
                "pass the course",
                "pass this class",
                "pass the class",
                "passing this course",
                "passing requirements",
                "passing criteria",
                "requirements to pass",
                "complete this course",
                "complete for this course",
                "course completion requirements",
            )
        ) or ("complete" in q and any(term in q for term in ("course", "class")))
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
        item_count = (
            "how many" in q
            and not counting
            and any(
                term in q
                for term in (
                    "assessment", "exam", "test", "assignment", "quiz", "project",
                    "textbook", "book", "learning material", "course material",
                    "credit", "objective", "outcome",
                )
            )
        )
        listing = any(p in q for p in ["list all", "every ", "all ", "which weeks", "identify every"])
        cross = passing or any(p in q for p in ["compare", "throughout", "progression", "overview", "overall", "entire", "relationship", "build on", "build upon", "contradict", "consistent"])
        open_ended = any(
            p in q
            for p in [
                "is this course", "do you think", "too heavy", "too many",
                "suitable", "difficult", "easy", "hard", "interest",
                "how could i pass", "how can i pass",
            ]
        )

        if counting:
            intent, confidence = QueryIntent.COUNTING, 0.6
        elif item_count:
            intent, confidence = QueryIntent.LISTING, 0.6
        elif listing:
            intent, confidence = QueryIntent.LISTING, 0.6
        elif cross:
            intent, confidence = QueryIntent.CROSS_SECTION, 0.6
        elif open_ended:
            intent, confidence = QueryIntent.OPEN_ENDED, 0.5
        else:
            intent, confidence = QueryIntent.SPECIFIC, 0.5

        broad_completion = (
            any(
                phrase in q
                for phrase in (
                    "what do i need to complete",
                    "what do i need to finish",
                    "what needs to be completed",
                )
            )
            and not any(
                term in q
                for term in ("course", "class", "assignment", "project", "exam")
            )
        )
        if broad_completion:
            intent, confidence = QueryIntent.AMBIGUOUS, 0.6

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
            expanded_queries=(
                [
                    "course passing criteria and minimum overall grade",
                    "attendance, examination, assignment, and project requirements",
                ]
                if passing
                else []
            ),
            sections_to_search=(
                [
                    "grading policy",
                    "assessment methods",
                    "attendance requirements",
                    "examination policy",
                    "course regulations",
                    "final project requirements",
                ]
                if passing
                else []
            ),
            count_terms=count_terms,
            needs_full_document=counting or item_count or (cross and not passing),
            needs_multi_chunk=cross or open_ended or broad_completion or item_count,
            is_open_ended=open_ended,
            is_item_count=item_count,
            needs_clarification=broad_completion,
            clarification_question=(
                "Do you mean assignments and projects, or the requirements for "
                "completing the course?"
                if broad_completion
                else ""
            ),
            reasoning=f"Heuristic fallback: intent={intent.value}",
            raw=raw,
        )
