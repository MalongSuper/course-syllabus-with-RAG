"""Exhaustive document-wide retrieval for counting, listing, and aggregation questions.

This module provides:

* ``IntentClassifier`` -- classifies user questions into intent categories
  (specific, cross-section, counting, listing) so the router can pick the right
  retrieval path.
* ``ExactMatcher`` -- deterministic keyword matching (case-insensitive,
  whole-word, phrase) implemented purely in Python so counts are accurate and
  never estimated by an LLM.
* ``SemanticMatcher`` -- embedding-based similarity matching across all chunks.
* ``EntityMatcher`` -- dictionary/entity-based matching for programming
  languages, assessment types, textbooks, etc.
* ``ExhaustiveRetriever`` -- inspects ALL chunks in document order, deduplicates
  overlapping-chunk matches, and aggregates results with full source attribution.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from config import (
    ExhaustiveResult as _CfgExhaustiveResult,  # noqa: F401  (re-exported below)
    IntentClassification as _CfgIntentClassification,  # noqa: F401
    MatchResult as _CfgMatchResult,  # noqa: F401
    MatchStrategy,
    QueryIntent,
    RAGSettings,
)
from embeddings import EmbeddingManager
from metadata import Chunk
from retrieval import RetrievalFilters

logger = logging.getLogger(__name__)

# Re-export config types so other modules import from here.
IntentClassification = _CfgIntentClassification
MatchResult = _CfgMatchResult
ExhaustiveResult = _CfgExhaustiveResult


class IntentClassifier:
    """Classifies user questions into intent categories for retrieval routing.

    The classification considers question structure and intent rather than
    relying only on keywords, though keyword patterns are the primary signal.
    """

    COUNTING_PATTERNS = [
        r"\bhow many\b", r"\bcount\b", r"\bnumber of\b", r"\btotal\b",
        r"\bfrequency\b", r"\bhow often\b", r"\bhow frequently\b",
    ]
    LISTING_PATTERNS = [
        r"\blist all\b", r"\bidentify every\b", r"\bshow all\b",
        r"\ball (?:weeks|sections|pages|topics|languages|textbooks|assessments|books|topics)\b",
        r"\bwhich weeks\b", r"\bevery section\b", r"\ball sections\b",
        r"\ball (?:programming|assessment|textbook)\b",
    ]
    CROSS_SECTION_PATTERNS = [
        r"\bcompare\b", r"\bthroughout\b", r"\bprogression\b",
        r"\boverview\b", r"\binconsistent\b", r"\bcontradict\b",
        r"\brelationship\b", r"\bbuild (?:on|upon)\b",
    ]
    SPECIFIC_PATTERNS = [
        r"\bwhat (?:is|are)\b", r"\bprerequisite\w*\b", r"\btextbook\w*\b",
        r"\battendance\b", r"\bwhen is\b", r"\bwhere is\b", r"\bwho\b", r"\bwhich\b",
    ]

    def classify(self, question: str) -> IntentClassification:
        q = question.lower()
        keywords_found: list[str] = []

        counting_score = sum(1 for pat in self.COUNTING_PATTERNS if re.search(pat, q))
        listing_score = sum(1 for pat in self.LISTING_PATTERNS if re.search(pat, q))
        cross_score = sum(1 for pat in self.CROSS_SECTION_PATTERNS if re.search(pat, q))
        specific_score = sum(1 for pat in self.SPECIFIC_PATTERNS if re.search(pat, q))

        for pat in self.COUNTING_PATTERNS:
            if re.search(pat, q):
                keywords_found.append(pat)
        for pat in self.LISTING_PATTERNS:
            if re.search(pat, q):
                keywords_found.append(pat)

        scores = {
            QueryIntent.COUNTING: counting_score,
            QueryIntent.LISTING: listing_score,
            QueryIntent.CROSS_SECTION: cross_score,
            QueryIntent.SPECIFIC: specific_score,
        }

        best_intent = max(scores, key=lambda k: scores[k])  # type: ignore[arg-type]
        best_score = scores[best_intent]
        total = sum(scores.values())
        confidence = round(best_score / total, 2) if total > 0 else 0.0

        if best_score == 0:
            # Heuristic fallback: short factual questions are specific;
            # longer open-ended questions are treated as listing.
            if len(q.split()) <= 6:
                best_intent = QueryIntent.SPECIFIC
            else:
                best_intent = QueryIntent.LISTING
            confidence = 0.3

        return IntentClassification(
            intent=best_intent,
            confidence=confidence,
            keywords_found=keywords_found,
            reasoning=f"Intent={best_intent.value} (score={best_score}/{total})",
        )


class ExactMatcher:
    """Deterministic exact keyword matching with configurable options.

    All counting is done in Python so that counts are accurate and never
    estimated by an LLM.
    """

    def __init__(self, case_sensitive: bool = False, whole_word: bool = True) -> None:
        self.case_sensitive = case_sensitive
        self.whole_word = whole_word

    def find_matches(self, text: str, keyword: str) -> list[tuple[int, int, str]]:
        """Find all non-overlapping matches of keyword in text.

        Returns a list of (start, end, matched_text) spans.
        """
        if not keyword or not text:
            return []

        flags = 0 if self.case_sensitive else re.IGNORECASE
        if self.whole_word:
            pattern = r"\b" + re.escape(keyword) + r"\b"
        else:
            pattern = re.escape(keyword)

        return [(m.start(), m.end(), m.group()) for m in re.finditer(pattern, text, flags)]


class SemanticMatcher:
    """Embedding-based semantic matching across document chunks."""

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        threshold: float = 0.55,
        top_n: int = 50,
    ) -> None:
        self.embedding_manager = embedding_manager
        self.threshold = threshold
        self.top_n = top_n

    def find_matches(self, chunks: list[Chunk], query: str) -> list[MatchResult]:
        """Find semantically matching chunks across the full document."""
        if not chunks:
            return []

        query_embedding = self.embedding_manager.verify_compatible(query)
        texts = [c.text for c in chunks]
        chunk_embeddings = self.embedding_manager.embed_chunks(texts)

        scores = chunk_embeddings @ query_embedding
        order = np.argsort(scores)[::-1]

        results: list[MatchResult] = []
        for idx in order[: self.top_n]:
            score = float(scores[idx])
            if score < self.threshold:
                break
            chunk = chunks[int(idx)]
            results.append(MatchResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                source=chunk.source,
                page=chunk.page,
                match_type="semantic",
                match_text=chunk.text[:200],
                score=score,
                metadata={
                    "chunk_index": chunk.chunk_index,
                    "doc_type": chunk.doc_type,
                    "course_id": chunk.course_id,
                    "semester": chunk.semester,
                },
            ))
        return results


class EntityMatcher:
    """Entity-based matching using keyword dictionaries and optional semantic matching."""

    DEFAULT_ENTITIES: dict[str, list[str]] = {
        "programming_languages": [
            "python", "java", "javascript", "c++", "c#", "ruby", "php",
            "swift", "kotlin", "go", "rust", "typescript", "scala",
        ],
        "assessment_types": [
            "assignment", "quiz", "exam", "midterm", "final", "project",
            "lab", "homework", "test", "assessment",
        ],
        "textbooks": ["textbook", "book", "reading", "reference"],
    }

    def __init__(
        self,
        dictionaries: dict[str, list[str]] | None = None,
        semantic_matcher: SemanticMatcher | None = None,
    ) -> None:
        self.dictionaries = dictionaries or self.DEFAULT_ENTITIES
        self.semantic_matcher = semantic_matcher

    def find_matches(
        self, chunks: list[Chunk], entity_type: str
    ) -> list[MatchResult]:
        """Find all chunks mentioning entities of the given type."""
        keywords = self.dictionaries.get(entity_type, [])
        if not keywords:
            return []

        results: list[MatchResult] = []
        for chunk in chunks:
            text_lower = chunk.text.lower()
            matched_keywords = [
                kw for kw in keywords if kw.lower() in text_lower
            ]
            if matched_keywords:
                results.append(MatchResult(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    match_type="entity",
                    match_text=", ".join(matched_keywords),
                    score=1.0,
                    metadata={
                        "entity_type": entity_type,
                        "matched_keywords": matched_keywords,
                        "chunk_index": chunk.chunk_index,
                    },
                ))
        return results


class ExhaustiveRetriever:
    """Exhaustive document-wide retrieval that inspects all chunks.

    Unlike top-K retrieval, this strategy:
    * Accesses all chunks belonging to the selected syllabus.
    * Preserves original document order.
    * Searches across all relevant chunks instead of only top-K.
    * Collects matching occurrences with deterministic counting.
    * Deduplicates overlapping results caused by chunk boundaries.
    * Preserves page numbers and section metadata.
    * Aggregates results before generating the final response.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        full_text_by_page: dict[int, str],
        embedding_manager: EmbeddingManager,
        settings: RAGSettings,
        full_document_text: str = "",
    ) -> None:
        self.chunks = chunks
        self.full_text_by_page = full_text_by_page
        self.full_document_text = full_document_text or "\n".join(
            full_text_by_page[page] for page in sorted(full_text_by_page)
        )
        self.embedding_manager = embedding_manager
        self.settings = settings
        self.exact_matcher = ExactMatcher(
            case_sensitive=settings.exhaustive_exact_case_sensitive,
            whole_word=settings.exhaustive_exact_whole_word,
        )
        self.semantic_matcher = SemanticMatcher(
            embedding_manager,
            threshold=settings.exhaustive_semantic_threshold,
            top_n=settings.exhaustive_semantic_top_n,
        )
        self.entity_matcher = EntityMatcher(
            dictionaries=(
                settings.exhaustive_entity_dictionaries
                or EntityMatcher.DEFAULT_ENTITIES
            ),
            semantic_matcher=self.semantic_matcher,
        )

    def count_keyword(
        self, keyword: str, filters: RetrievalFilters | None = None
    ) -> ExhaustiveResult:
        """Count literal whole-document occurrences without overlapping chunks."""
        start = time.perf_counter()
        source = self.chunks[0].source if self.chunks else ""
        matches: list[MatchResult] = []
        eligible_chunks = self._get_all_chunks(filters or RetrievalFilters())
        if self.full_text_by_page:
            eligible_pages = {chunk.page for chunk in eligible_chunks}
            texts = [
                (page, text)
                for page, text in sorted(self.full_text_by_page.items())
                if page in eligible_pages
            ]
        else:
            texts = [(None, self.full_document_text)] if eligible_chunks else []

        for page, text in texts:
            for match_start, match_end, matched in self.exact_matcher.find_matches(
                text, keyword
            ):
                excerpt_start = max(0, match_start - 90)
                excerpt_end = min(len(text), match_end + 90)
                matches.append(
                    MatchResult(
                        chunk_id=f"{source}::p{page or 'na'}::count{match_start}",
                        text=text[excerpt_start:excerpt_end].strip(),
                        source=source,
                        page=page,
                        match_type="exact",
                        match_text=matched,
                        score=1.0,
                        metadata={
                            "keyword": keyword,
                            "start": match_start,
                            "end": match_end,
                        },
                    )
                )

        return ExhaustiveResult(
            intent=QueryIntent.COUNTING,
            total_matches=len(matches),
            matches=matches,
            pages_covered=sorted(
                {match.page for match in matches if match.page is not None}
            ),
            sections=[],
            deduplicated=True,
            match_strategies_used=["exact"],
            latency_ms=(time.perf_counter() - start) * 1000,
            notes=[f"Counted {keyword!r} directly in extracted document text."],
        )

    # ------------------------------------------------------------------ chunk access

    def _get_all_chunks(self, filters: RetrievalFilters) -> list[Chunk]:
        """Get all chunks in document order, optionally filtered by metadata."""
        if filters.is_empty():
            return list(self.chunks)
        result: list[Chunk] = []
        for c in self.chunks:
            if filters.course_id is not None and c.course_id != filters.course_id:
                continue
            if filters.semester is not None and c.semester != filters.semester:
                continue
            if filters.doc_type is not None and c.doc_type != filters.doc_type:
                continue
            result.append(c)
        return result

    # ------------------------------------------------------------------ deduplication

    def _deduplicate(self, matches: list[MatchResult]) -> list[MatchResult]:
        """Remove duplicate chunks while preserving distinct word occurrences."""
        seen: set[tuple[Any, ...]] = set()
        deduped: list[MatchResult] = []
        for m in matches:
            if m.match_type == "exact":
                key = (
                    "exact",
                    m.page,
                    str(m.metadata.get("keyword", m.match_text)).casefold(),
                    m.metadata.get("start"),
                    m.metadata.get("end"),
                )
            else:
                key = (m.page, m.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(m)
        return deduped

    # ------------------------------------------------------------------ keyword / entity extraction

    @staticmethod
    def _extract_keywords(question: str) -> list[str]:
        """Extract potential keywords from the question for exact matching."""
        stop_words = {
            "how", "many", "count", "number", "of", "the", "is", "are", "in",
            "this", "syllabus", "course", "what", "which", "list", "all",
            "identify", "every", "show", "weeks", "pages", "sections",
            "topics", "languages", "textbooks", "assessments", "books",
            "do", "you", "know", "need", "before", "taking", "study", "learn",
            "will", "i", "me", "my", "a", "an", "and", "or", "for", "to",
            "with", "by", "on", "at", "from",
        }
        words = re.findall(r"[a-zA-Z]+", question.lower())
        keywords = [w for w in words if w not in stop_words and len(w) >= 2]
        return keywords[:10]

    def _detect_entity_types(self, question: str) -> list[str]:
        """Detect which entity types the question is asking about."""
        q = question.lower()
        types: list[str] = []
        if any(w in q for w in ["python", "java", "programming", "language", "code"]):
            types.append("programming_languages")
        if any(
            w in q
            for w in [
                "assignment", "quiz", "exam", "assessment", "project",
                "lab", "homework", "test",
            ]
        ):
            types.append("assessment_types")
        if any(w in q for w in ["textbook", "book", "reading", "reference"]):
            types.append("textbooks")
        return types

    # ------------------------------------------------------------------ main retrieval

    def retrieve(
        self,
        question: str,
        match_strategies: list[MatchStrategy] | None = None,
        filters: RetrievalFilters | None = None,
    ) -> ExhaustiveResult:
        start = time.perf_counter()
        filters = filters or RetrievalFilters()
        strategies = match_strategies or [
            MatchStrategy.EXACT,
            MatchStrategy.SEMANTIC,
        ]
        notes: list[str] = []

        chunks = self._get_all_chunks(filters)
        if not chunks:
            return ExhaustiveResult(
                intent=QueryIntent.COUNTING,
                total_matches=0,
                matches=[],
                pages_covered=[],
                sections=[],
                deduplicated=True,
                match_strategies_used=[],
                latency_ms=0.0,
                notes=["No chunks found for exhaustive search."],
            )

        notes.append(f"Searching {len(chunks)} chunks exhaustively.")

        all_matches: list[MatchResult] = []
        strategies_used: list[str] = []

        keywords = list(dict.fromkeys(self._extract_keywords(question)))

        if MatchStrategy.EXACT in strategies:
            exact_count = 0
            if self.full_text_by_page:
                eligible_pages = {chunk.page for chunk in chunks}
                texts = [
                    (page, text)
                    for page, text in sorted(self.full_text_by_page.items())
                    if page in eligible_pages
                ]
            else:
                texts = [(None, self.full_document_text)]

            for kw in keywords:
                for page, text in texts:
                    spans = self.exact_matcher.find_matches(text, kw)
                    exact_count += len(spans)
                    for start, end, matched in spans:
                        chunk = next(
                            (item for item in chunks if item.page == page),
                            chunks[0],
                        )
                        excerpt_start = max(0, start - 100)
                        excerpt_end = min(len(text), end + 100)
                        all_matches.append(MatchResult(
                            chunk_id=f"{chunk.chunk_id}::exact::{kw}::{start}",
                            text=text[excerpt_start:excerpt_end].strip(),
                            source=chunk.source,
                            page=page,
                            match_type="exact",
                            match_text=matched,
                            score=1.0,
                            metadata={
                                "keyword": kw,
                                "chunk_index": chunk.chunk_index,
                                "start": start,
                                "end": end,
                                "doc_type": chunk.doc_type,
                            },
                        ))
            strategies_used.append("exact")
            notes.append(
                f"Exact matching found {exact_count} raw matches for keywords: {keywords}"
            )

        if MatchStrategy.SEMANTIC in strategies:
            semantic_results = self.semantic_matcher.find_matches(chunks, question)
            all_matches.extend(semantic_results)
            strategies_used.append("semantic")
            notes.append(f"Semantic matching found {len(semantic_results)} matches.")

        if MatchStrategy.ENTITY in strategies:
            entity_types = self._detect_entity_types(question)
            entity_count = 0
            for etype in entity_types:
                entity_results = self.entity_matcher.find_matches(chunks, etype)
                entity_count += len(entity_results)
                all_matches.extend(entity_results)
            strategies_used.append("entity")
            notes.append(
                f"Entity matching found {entity_count} matches for types: {entity_types}"
            )

        # Deduplicate overlapping-chunk matches.
        deduped = self._deduplicate(all_matches)
        notes.append(f"After deduplication: {len(deduped)} unique matches.")

        # Aggregate.
        pages_covered = sorted({m.page for m in deduped if m.page is not None})
        sections = sorted({m.metadata.get("doc_type", "unknown") for m in deduped})

        latency_ms = (time.perf_counter() - start) * 1000

        return ExhaustiveResult(
            intent=QueryIntent.COUNTING,
            total_matches=len(deduped),
            matches=deduped,
            pages_covered=pages_covered,
            sections=sections,
            deduplicated=True,
            match_strategies_used=strategies_used,
            latency_ms=latency_ms,
            notes=notes,
        )
