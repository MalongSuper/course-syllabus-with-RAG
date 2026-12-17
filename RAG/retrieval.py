"""Hybrid retrieval strategies: chunk-based, full-document long-context, and hybrid.

Three retrieval paths are implemented:

* **ChunkRetriever** -- metadata-aware semantic retrieval over document chunks
  (course, semester, doc-type filters + cosine similarity ranking).
* **LongContextRetriever** -- full-document context with page markers, using
  hierarchical summarization when the document exceeds the model context window.
* **HybridRetriever** -- chunk retrieval first, then supplements the relevant
  sections with broader document context.

A :class:`StrategySelector` picks the path from the question wording, and a
:class:`FallbackRetriever` runs the failure-aware retrieval sequence described
in the requirements.
"""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np

from config import QueryIntent, RAGSettings, RetrievalMetadata
from embeddings import EmbeddingManager
from metadata import Chunk

logger = logging.getLogger(__name__)

# Confidence score bands (cosine similarity, -1..1 but typically 0..1 for normalized text).
SCORE_HIGH = 0.60
SCORE_MEDIUM = 0.40

DEFAULT_EXPANSION_SYNONYMS: dict[str, list[str]] = {
    "graded": ["grading", "assessment", "marks", "score", "point"],
    "grade": ["grading", "assessment", "mark", "score", "point"],
    "textbook": ["book", "reading", "material", "reference"],
    "prerequisite": ["prereq", "requirement", "before", "prior knowledge"],
    "attendance": ["presence", "absent", "class participation"],
    "pass": ["passing", "minimum", "threshold", "criterion"],
    "learn": ["learning outcome", "objective", "outcome"],
    "exam": ["examination", "test", "final", "midterm"],
}


class RetrievalStrategy(Enum):
    CHUNK = "chunk"
    LONG_CONTEXT = "long_context"
    HYBRID = "hybrid"
    EXHAUSTIVE = "exhaustive"
    AUTO = "auto"


@dataclass
class RetrievalFilters:
    """Optional metadata filters. A value of None means "no constraint"."""

    course_id: str | None = None
    semester: str | None = None
    doc_type: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {"course_id": self.course_id, "semester": self.semester, "doc_type": self.doc_type}

    def is_empty(self) -> bool:
        return all(v is None for v in (self.course_id, self.semester, self.doc_type))


@dataclass
class RetrievalResult:
    """Outcome of a retrieval run."""

    strategy: RetrievalStrategy
    chunks: list[dict[str, Any]]  # source-shaped dicts: text, source, page, score, rects, metadata
    document_context: str | None  # full-document text for long-context / hybrid paths
    scores: list[float]
    filters_applied: RetrievalFilters
    confidence: str  # "high" | "medium" | "low"
    query_expanded: bool = False
    path_used: str = "chunk"  # "chunk" | "long_context" | "hybrid"
    latency_ms: float = 0.0
    notes: list[str] = field(default_factory=list)

    def top_score(self) -> float | None:
        return max(self.scores) if self.scores else None

    def to_metadata(self) -> RetrievalMetadata:
        return RetrievalMetadata(
            strategy=self.strategy.value,
            chunks_returned=len(self.chunks),
            top_score=self.top_score(),
            confidence=self.confidence,
            filters_applied=self.filters_applied.as_dict(),
            query_expanded=self.query_expanded,
            path_used=self.path_used,
            latency_ms=self.latency_ms,
            notes=list(self.notes),
        )


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters,
    ) -> RetrievalResult:
        ...


def _chunk_to_source(chunk: Chunk, score: float) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "page": chunk.page,
        "score": float(score),
        "rects": chunk.rects,
        "course_id": chunk.course_id,
        "semester": chunk.semester,
        "doc_type": chunk.doc_type,
        "chunk_index": chunk.chunk_index,
        "metadata": dict(chunk.metadata),
    }


def _confidence_from_score(top_score: float | None, settings: RAGSettings) -> str:
    if top_score is None:
        return "low"
    threshold = settings.similarity_threshold
    if threshold is not None:
        return "high" if top_score >= threshold else "low"
    if top_score >= SCORE_HIGH:
        return "high"
    if top_score >= SCORE_MEDIUM:
        return "medium"
    return "low"


class ChunkRetriever(BaseRetriever):
    """Metadata-aware semantic chunk retrieval with cosine-similarity ranking."""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedding_manager: EmbeddingManager,
        settings: RAGSettings,
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedding_manager = embedding_manager
        self.settings = settings

    def _filter_chunks(
        self, filters: RetrievalFilters
    ) -> list[int]:
        if filters.is_empty():
            return list(range(len(self.chunks)))
        indices: list[int] = []
        for index, chunk in enumerate(self.chunks):
            if filters.course_id is not None and chunk.course_id != filters.course_id:
                continue
            if filters.semester is not None and chunk.semester != filters.semester:
                continue
            if filters.doc_type is not None and chunk.doc_type != filters.doc_type:
                continue
            indices.append(index)
        return indices

    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters,
    ) -> RetrievalResult:
        start = time.perf_counter()
        notes: list[str] = []
        query_embedding = self.embedding_manager.verify_compatible(question)

        candidate_indices = self._filter_chunks(filters)
        if not candidate_indices:
            notes.append("No chunks matched the metadata filters.")
            return RetrievalResult(
                strategy=RetrievalStrategy.CHUNK,
                chunks=[],
                document_context=None,
                scores=[],
                filters_applied=filters,
                confidence="low",
                path_used="chunk",
                latency_ms=(time.perf_counter() - start) * 1000,
                notes=notes,
            )

        if len(candidate_indices) != len(self.chunks):
            notes.append(
                f"Metadata filters applied: {len(candidate_indices)}/{len(self.chunks)} chunks eligible"
            )

        candidate_embeddings = self.embeddings[candidate_indices]
        scores = candidate_embeddings @ query_embedding
        order = np.argsort(scores)[::-1]
        count = min(max(top_k, 1), len(order))

        chunks_out: list[dict[str, Any]] = []
        scores_out: list[float] = []
        for position in order[:count]:
            idx = int(candidate_indices[position])
            chunks_out.append(_chunk_to_source(self.chunks[idx], float(scores[position])))
            scores_out.append(float(scores[position]))

        confidence = _confidence_from_score(scores_out[0] if scores_out else None, self.settings)
        if scores_out and scores_out[0] < (self.settings.similarity_threshold or SCORE_MEDIUM):
            notes.append("Top similarity below confidence band; consider broadening the search.")

        latency_ms = (time.perf_counter() - start) * 1000
        return RetrievalResult(
            strategy=RetrievalStrategy.CHUNK,
            chunks=chunks_out,
            document_context=None,
            scores=scores_out,
            filters_applied=filters,
            confidence=confidence,
            path_used="chunk",
            latency_ms=latency_ms,
            notes=notes,
        )


class LongContextRetriever(BaseRetriever):
    """Full-document retrieval preserving order, page numbers, and headings.

    When the document fits in the context window the complete text is provided.
    Otherwise a hierarchical multi-stage summarization compresses the document
    while keeping page references, instead of silently truncating content.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        full_text_by_page: dict[int, str],
        settings: RAGSettings,
        generate_fn: Callable[[str], str],
        full_document_text: str = "",
    ) -> None:
        self.chunks = chunks
        self.full_text_by_page = full_text_by_page
        self.settings = settings
        self.generate_fn = generate_fn
        self.full_document_text = full_document_text

    def _full_document_text(self) -> str:
        if not self.full_text_by_page:
            return self.full_document_text.strip()
        parts: list[str] = []
        for page_number in sorted(self.full_text_by_page):
            text = self.full_text_by_page[page_number].strip()
            if not text:
                continue
            parts.append(f"=== Page {page_number} ===\n{text}")
        return "\n\n".join(parts)

    def _summarize_block(self, block_text: str, page_numbers: list[int]) -> str:
        pages_ref = ", ".join(str(p) for p in page_numbers)
        prompt = (
            "Summarize the following syllabus pages for a student question. "
            "Preserve all facts, dates, requirements, grading rules, weekly topics, "
            "and page references. Do not invent information. "
            f"Source pages: {pages_ref}.\n\nText:\n{block_text}\n\n"
            "Write a concise summary in the same language as the text, keeping page "
            "references like [Page X] for every claim."
        )
        try:
            return self.generate_fn(prompt)
        except Exception as exc:  # noqa: BLE001 - fall back to extractive text
            logger.warning("Summarization failed for pages %s: %s", page_numbers, exc)
            return f"[Pages {pages_ref}] Summary unavailable; raw excerpt:\n{block_text[:1500]}..."

    def _hierarchical_summary(self, full_text: str) -> str:
        pages = sorted(self.full_text_by_page)
        if not pages:
            block_size = max(4_000, self.settings.long_context_target_chars // 4)
            summaries: list[str] = []
            for start in range(0, len(full_text), block_size):
                block = full_text[start : start + block_size]
                prompt = (
                    "Summarize this syllabus excerpt for a student question. "
                    "Preserve the factual details, dates, requirements, grading "
                    "rules, topics, and outcomes that appear in the text. Do not "
                    "invent information or claim page numbers that are absent.\n\n"
                    f"Text:\n{block}"
                )
                try:
                    summaries.append(self.generate_fn(prompt))
                except Exception as exc:  # noqa: BLE001 - fall back to extractive text
                    logger.warning("Document excerpt summarization failed: %s", exc)
                    summaries.append(block)
            stage1 = "\n\n".join(summaries)
            if len(stage1) <= self.settings.long_context_target_chars:
                return stage1
            prompt = (
                "Combine these summaries into a concise syllabus overview. "
                "Preserve all supported factual details and do not invent "
                "information.\n\n" + stage1
            )
            try:
                return self.generate_fn(prompt)
            except Exception as exc:  # noqa: BLE001 - retain extractive summaries
                logger.warning("Document summary combination failed: %s", exc)
                return stage1[: self.settings.long_context_target_chars]

        block_size = max(1, self.settings.long_context_pages_per_summary)
        blocks: list[tuple[list[int], str]] = []
        for start in range(0, len(pages), block_size):
            group = pages[start : start + block_size]
            block_text = "\n\n".join(
                f"=== Page {p} ===\n{self.full_text_by_page.get(p, '').strip()}" for p in group
            )
            blocks.append((group, block_text))

        stage1 = "\n\n".join(
            self._summarize_block(text, group) for group, text in blocks
        )

        if len(stage1) <= self.settings.long_context_target_chars:
            return stage1

        # Stage 2: summarize the stage-1 summaries recursively.
        prompt = (
            "Combine the following per-page syllabus summaries into one concise "
            "document overview. Keep every factual claim with its page reference "
            "(e.g. [Page 3]). Do not invent information.\n\n" + stage1
        )
        try:
            combined = self.generate_fn(prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Second-stage summarization failed: %s", exc)
            combined = stage1[: self.settings.long_context_target_chars]

        if len(combined) > self.settings.long_context_target_chars:
            combined = combined[: self.settings.long_context_target_chars]
            combined += "\n... [document truncated to fit context; page references preserved above]"
        return combined

    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters,
    ) -> RetrievalResult:
        start = time.perf_counter()
        notes: list[str] = []
        full_text = self._full_document_text()

        if not full_text.strip():
            return RetrievalResult(
                strategy=RetrievalStrategy.LONG_CONTEXT,
                chunks=[],
                document_context=None,
                scores=[],
                filters_applied=filters,
                confidence="low",
                path_used="long_context",
                latency_ms=(time.perf_counter() - start) * 1000,
                notes=["Document contains no extractable text."],
            )

        if len(full_text) <= self.settings.long_context_max_chars:
            context = full_text
            notes.append("Full document context provided (fits in context window).")
        else:
            context = self._hierarchical_summary(full_text)
            notes.append(
                "Document exceeded context window; hierarchical summarization applied "
                "with page references preserved."
            )

        # Expose one pseudo-chunk per page so sources/citations still work.
        chunks_out: list[dict[str, Any]] = []
        scores_out: list[float] = []
        for page_number in sorted(self.full_text_by_page):
            text = self.full_text_by_page[page_number].strip()
            if not text:
                continue
            page_chunks = [c for c in self.chunks if c.page == page_number]
            chunk = page_chunks[0] if page_chunks else None
            if chunk is None:
                continue
            chunks_out.append(_chunk_to_source(chunk, 1.0))
            scores_out.append(1.0)
            if len(chunks_out) >= top_k:
                break

        latency_ms = (time.perf_counter() - start) * 1000
        return RetrievalResult(
            strategy=RetrievalStrategy.LONG_CONTEXT,
            chunks=chunks_out,
            document_context=context,
            scores=scores_out,
            filters_applied=filters,
            confidence="high",
            path_used="long_context",
            latency_ms=latency_ms,
            notes=notes,
        )


class HybridRetriever(BaseRetriever):
    """Chunk retrieval first, then supplement with document context for the
    sections that contain the retrieved chunks."""

    def __init__(
        self,
        chunk_retriever: ChunkRetriever,
        long_context_retriever: LongContextRetriever,
        settings: RAGSettings,
    ) -> None:
        self.chunk_retriever = chunk_retriever
        self.long_context_retriever = long_context_retriever
        self.settings = settings

    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters,
        additional_queries: list[str] | None = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        queries = [question]
        for query in additional_queries or []:
            normalized = query.strip()
            if normalized and normalized.casefold() not in {
                existing.casefold() for existing in queries
            }:
                queries.append(normalized)
            if len(queries) >= 7:
                break

        query_results = [
            self.chunk_retriever.retrieve(query, top_k, filters)
            for query in queries
        ]
        chunk_result = query_results[0]
        notes = list(chunk_result.notes)

        combined_chunks: list[dict[str, Any]] = []
        seen_chunk_ids: set[str] = set()
        minimum_expanded_score = (
            self.settings.similarity_threshold
            if self.settings.similarity_threshold is not None
            else SCORE_MEDIUM
        )
        rejected_expanded = 0
        for rank in range(top_k):
            for result_index, result in enumerate(query_results):
                if rank >= len(result.chunks):
                    continue
                chunk = result.chunks[rank]
                if (
                    result_index > 0
                    and float(chunk.get("score", 0.0)) < minimum_expanded_score
                ):
                    rejected_expanded += 1
                    continue
                chunk_id = str(chunk["chunk_id"])
                if chunk_id not in seen_chunk_ids:
                    combined_chunks.append(chunk)
                    seen_chunk_ids.add(chunk_id)
                    if len(combined_chunks) >= top_k:
                        break
            if len(combined_chunks) >= top_k:
                break
        notes.extend(
            f"Additional retrieval query searched: {query!r}"
            for query in queries[1:]
        )
        if rejected_expanded:
            notes.append(
                f"Filtered {rejected_expanded} low-similarity expanded-query results."
            )

        relevant_pages: set[int] = set()
        for chunk in combined_chunks:
            page = chunk.get("page")
            if page is not None:
                relevant_pages.add(page)

        document_context: str | None = None
        if relevant_pages:
            pages_sorted = sorted(relevant_pages)
            block_text = "\n\n".join(
                f"=== Page {p} ===\n{self.long_context_retriever.full_text_by_page.get(p, '').strip()}"
                for p in pages_sorted
            )
            if len(block_text) > self.settings.long_context_max_chars:
                document_context = self.long_context_retriever._summarize_block(
                    block_text, pages_sorted
                )
                notes.append("Relevant document sections summarized for hybrid context.")
            else:
                document_context = block_text
                notes.append("Relevant document sections added to hybrid context.")

        combined_scores = [float(chunk.get("score", 0.0)) for chunk in combined_chunks]

        latency_ms = (time.perf_counter() - start) * 1000
        confidence = _confidence_from_score(
            max(combined_scores) if combined_scores else None, self.settings
        )
        if document_context and confidence == "low":
            confidence = "medium"  # broader context improves answerability

        return RetrievalResult(
            strategy=RetrievalStrategy.HYBRID,
            chunks=combined_chunks,
            document_context=document_context,
            scores=combined_scores,
            filters_applied=filters,
            confidence=confidence,
            query_expanded=len(queries) > 1,
            path_used="hybrid",
            latency_ms=latency_ms,
            notes=notes,
        )


class StrategySelector:
    """Rule-based selection of the retrieval path from question wording.

    No extra LLM call is made, so selection adds no latency or cost.
    """

    LONG_CONTEXT_PATTERNS = [
        r"\bcompare\b", r"\bcomparison\b", r"\bcontrast\b",
        r"\bthroughout\b", r"\bprogression\b", r"\bprogressive\b",
        r"\boverview\b", r"\boverall\b", r"\bentire\b",
        r"\ball (?:sections|pages|weeks|topics)\b",
        r"\bcontradict\w*\b", r"\binconsistent\w*\b", r"\bconsistenc\w*\b",
        r"\bstructure(d)?\b", r"\brelationship\b", r"\bbuild (?:on|upon)\b",
        r"\bsummar\w*\b", r"\bsynthesis\b",
    ]

    CHUNK_PATTERNS = [
        r"\bwhat (?:is|are)\b", r"\bprerequisite\w*\b", r"\btextbook\w*\b",
        r"\battendance\b", r"\bhow many\b", r"\bhow much\b",
        r"\bwhen is\b", r"\bwhere is\b", r"\bwho\b", r"\bwhich\b",
    ]

    @classmethod
    def select(cls, question: str) -> RetrievalStrategy:
        q = question.lower()
        long_hits = sum(1 for pat in cls.LONG_CONTEXT_PATTERNS if re.search(pat, q))
        chunk_hits = sum(1 for pat in cls.CHUNK_PATTERNS if re.search(pat, q))

        if long_hits and chunk_hits:
            return RetrievalStrategy.HYBRID
        if long_hits:
            return RetrievalStrategy.LONG_CONTEXT
        if chunk_hits:
            return RetrievalStrategy.CHUNK
        # Default for ordinary factoid questions: chunk-based RAG.
        return RetrievalStrategy.CHUNK

    @classmethod
    def classify_intent(cls, question: str) -> tuple[QueryIntent, float, list[str]]:
        """Classify a question's intent for retrieval routing.

        Returns (intent, confidence, keywords_found). Uses a lazy import to
        avoid a circular dependency with exhaustive.py.
        """
        from exhaustive import IntentClassifier

        classification = IntentClassifier().classify(question)
        return classification.intent, classification.confidence, classification.keywords_found


def expand_query(question: str, max_expansions: int = 2) -> list[str]:
    """Generate alternative query formulations using synonym expansion."""
    expansions: list[str] = []
    q_lower = question.lower()
    for term, synonyms in DEFAULT_EXPANSION_SYNONYMS.items():
        if term in q_lower:
            for syn in synonyms[:2]:
                expansions.append(question.lower().replace(term, syn))
    return expansions[:max_expansions]


class FallbackRetriever:
    """Failure-aware retrieval sequence:

    1. Metadata-aware semantic retrieval with the user's filters.
    2. Evaluate confidence; if insufficient, broaden within course/semester.
    3. Query expansion for synonyms.
    4. If broader context is needed, activate long-context / hybrid path.
    5. Otherwise report that the syllabus does not contain enough information.
    """

    def __init__(
        self,
        chunk_retriever: ChunkRetriever,
        long_context_retriever: LongContextRetriever,
        hybrid_retriever: HybridRetriever,
        selector: StrategySelector,
        settings: RAGSettings,
    ) -> None:
        self.chunk_retriever = chunk_retriever
        self.long_context_retriever = long_context_retriever
        self.hybrid_retriever = hybrid_retriever
        self.selector = selector
        self.settings = settings

    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters,
        force_strategy: RetrievalStrategy | None = None,
    ) -> RetrievalResult:
        strategy = force_strategy or self.selector.select(question)
        notes: list[str] = [f"Selected retrieval path: {strategy.value}"]

        # Path 1 / 3: chunk-based (with metadata filters).
        result = self.chunk_retriever.retrieve(question, top_k, filters)

        if strategy == RetrievalStrategy.CHUNK:
            if result.confidence == "low":
                # Step 3: broaden search within the document (drop filters).
                broadened = self.chunk_retriever.retrieve(question, top_k, RetrievalFilters())
                result_score = result.top_score()
                broadened_score = broadened.top_score()
                if broadened.chunks and (
                    result_score is None
                    or (
                        broadened_score is not None
                        and broadened_score > (result_score if result_score is not None else 0.0)
                    )
                ):
                    notes.append("Broadened search after low-confidence retrieval.")
                    result = broadened
                    result.notes = notes + result.notes
                # Step 4: query expansion.
                if result.confidence == "low" and self.settings.enable_query_expansion:
                    for expanded in expand_query(question, self.settings.max_expansion_queries):
                        expanded_result = self.chunk_retriever.retrieve(
                            expanded, top_k, RetrievalFilters()
                        )
                        result_score = result.top_score()
                        expanded_score = expanded_result.top_score()
                        if expanded_result.chunks and (
                            result_score is None
                            or (
                                expanded_score is not None
                                and expanded_score > (result_score if result_score is not None else 0.0)
                            )
                        ):
                            notes.append(f"Query expansion used: {expanded!r}")
                            result = expanded_result
                            result.query_expanded = True
                            result.notes = notes + result.notes
                            break
            return result

        # Path 2: full-document long-context.
        if strategy == RetrievalStrategy.LONG_CONTEXT:
            lc_result = self.long_context_retriever.retrieve(question, top_k, filters)
            lc_result.notes = notes + lc_result.notes
            return lc_result

        # Path 3: hybrid.
        hy_result = self.hybrid_retriever.retrieve(question, top_k, filters)
        hy_result.notes = notes + hy_result.notes
        return hy_result
