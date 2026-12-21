"""Configuration management for Gemini models, embedding providers, and RAG retrieval."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class GeminiConfig:
    """Centralized configuration for Gemini API models (unchanged generation settings)."""

    api_key: str
    embedding_model: str = "gemini-embedding-2"
    primary_model: str = "gemini-3.5-flash-lite"
    fallback_model: str = "gemini-3.8-flash"
    max_retries: int = 2
    request_timeout: float = 60.0
    max_evaluation_attempts: int = 2

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "GeminiConfig":
        """Load configuration from environment variables and .env file."""
        if env_path is None:
            # Try to find .env in project root or current directory
            for path in [Path.cwd() / ".env", Path(__file__).parent.parent / ".env"]:
                if path.exists():
                    env_path = path
                    break

        if env_path:
            load_dotenv(env_path, override=False)
        else:
            load_dotenv(override=False)

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is required. "
                "Set it in your .env file or environment."
            )

        return cls(
            api_key=api_key,
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
            primary_model=os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite"),
            fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash"),
            max_retries=int(os.getenv("GEMINI_MAX_RETRIES", "2")),
            request_timeout=float(os.getenv("GEMINI_REQUEST_TIMEOUT", "60.0")),
            max_evaluation_attempts=max(
                1,
                int(os.getenv("RAG_MAX_EVALUATION_ATTEMPTS", "2")),
            ),
        )


@dataclass(frozen=True)
class GenerationResult:
    """Result of a generation attempt."""

    text: str
    model_used: str
    fallback_activated: bool
    retries: int
    latency_ms: float
    error: Optional[str] = None


class GenerationError(Exception):
    """Raised when both primary and fallback models fail."""

    def __init__(self, primary_error: str, fallback_error: str) -> None:
        self.primary_error = primary_error
        self.fallback_error = fallback_error
        super().__init__(
            f"Primary model failed: {primary_error}. Fallback model failed: {fallback_error}"
        )


@dataclass(frozen=True)
class RAGSettings:
    """Retrieval, embedding, and long-context settings.

    All fields have defaults so existing constructions of GeminiConfig keep working.
    The settings are deliberately separate from GeminiConfig so generation and
    retrieval concerns stay independent while sharing the same .env file.
    """

    # --- Embedding provider selection ---
    # "auto" (default): prefer Gemini embeddings, fall back to local SentenceTransformer
    # on auth/API failure. "gemini": force Gemini. "local": force local model.
    embedding_provider: str = "auto"
    local_embedding_model: str = "all-MiniLM-L6-v2"

    # --- Chunking (reused by the extractor) ---
    chunk_size: int = 180
    chunk_overlap: int = 40

    # --- Chunk-based retrieval ---
    top_k: int = 5
    similarity_threshold: Optional[float] = None  # None => no hard cutoff, rank only
    max_chunks_for_context: int = 6

    # --- Long-context processing ---
    long_context_max_chars: int = 90_000  # approx. chars that fit in one model prompt
    long_context_target_chars: int = 25_000  # target size after hierarchical summarization
    long_context_pages_per_summary: int = 4  # pages grouped per summary stage

    # --- Fallback / query expansion ---
    enable_query_expansion: bool = True
    max_expansion_queries: int = 2

    # --- Embedding cache (avoid repeated embedding calculations) ---
    cache_enabled: bool = True
    cache_dir: str = ".rag_cache"

    # --- Exhaustive retrieval settings ---
    exhaustive_exact_case_sensitive: bool = False
    exhaustive_exact_whole_word: bool = True
    exhaustive_semantic_threshold: float = 0.55
    exhaustive_semantic_top_n: int = 50
    exhaustive_entity_dictionaries: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "RAGSettings":
        """Load retrieval settings from environment variables with sensible defaults."""
        if env_path is None:
            for path in [Path.cwd() / ".env", Path(__file__).parent.parent / ".env"]:
                if path.exists():
                    env_path = path
                    break
        if env_path:
            load_dotenv(env_path, override=False)
        else:
            load_dotenv(override=False)

        _sim_threshold_raw = os.getenv("RAG_SIMILARITY_THRESHOLD")
        similarity_threshold: float | None = (
            float(_sim_threshold_raw)
            if _sim_threshold_raw not in (None, "")
            else None
        )

        return cls(
            embedding_provider=os.getenv("RAG_EMBEDDING_PROVIDER", "auto"),
            local_embedding_model=os.getenv("RAG_LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "180")),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "40")),
            top_k=int(os.getenv("RAG_TOP_K", "5")),
            similarity_threshold=similarity_threshold,
            max_chunks_for_context=int(os.getenv("RAG_MAX_CHUNKS_FOR_CONTEXT", "6")),
            long_context_max_chars=int(os.getenv("RAG_LONG_CONTEXT_MAX_CHARS", "90000")),
            long_context_target_chars=int(
                os.getenv("RAG_LONG_CONTEXT_TARGET_CHARS", "25000")
            ),
            long_context_pages_per_summary=int(
                os.getenv("RAG_LONG_CONTEXT_PAGES_PER_SUMMARY", "4")
            ),
            enable_query_expansion=os.getenv("RAG_ENABLE_QUERY_EXPANSION", "true").lower()
            == "true",
            max_expansion_queries=int(os.getenv("RAG_MAX_EXPANSION_QUERIES", "2")),
            cache_enabled=os.getenv("RAG_CACHE_ENABLED", "true").lower() == "true",
            cache_dir=os.getenv("RAG_CACHE_DIR", ".rag_cache"),
            exhaustive_exact_case_sensitive=os.getenv("RAG_EXHAUSTIVE_CASE_SENSITIVE", "false").lower()
            == "true",
            exhaustive_exact_whole_word=os.getenv("RAG_EXHAUSTIVE_WHOLE_WORD", "true").lower()
            == "true",
            exhaustive_semantic_threshold=float(os.getenv("RAG_EXHAUSTIVE_SEMANTIC_THRESHOLD", "0.55")),
            exhaustive_semantic_top_n=int(os.getenv("RAG_EXHAUSTIVE_SEMANTIC_TOP_N", "50")),
            exhaustive_entity_dictionaries={},
        )


@dataclass(frozen=True)
class RetrievalMetadata:
    """Describes how a retrieval was performed (for API responses and evaluation)."""

    strategy: str
    chunks_returned: int
    top_score: Optional[float]
    confidence: str  # "high" | "medium" | "low"
    filters_applied: dict[str, Optional[str]]
    query_expanded: bool
    path_used: str  # "chunk" | "long_context" | "hybrid"
    latency_ms: float
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AskResult:
    """Rich result of asking a question through the live RAG pipeline."""

    answer: str
    sources: list[dict[str, object]]
    strategy: str
    retrieval_metadata: RetrievalMetadata
    generation_result: GenerationResult
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    evaluation: Optional[dict[str, Any]] = None
    evaluation_latency_ms: float = 0.0


# ============================================================================
# Exhaustive retrieval types
# ============================================================================

class QueryIntent(Enum):
    """User question intent categories for retrieval routing."""

    SPECIFIC = "specific"          # Single fact -> chunk-based retrieval
    CROSS_SECTION = "cross_section"  # Multi-section reasoning -> long-context/hybrid
    COUNTING = "counting"          # How many -> exhaustive retrieval
    LISTING = "listing"            # List all -> exhaustive retrieval
    OPEN_ENDED = "open_ended"      # Interpretation/analysis -> evidence + reasoning
    CASUAL = "casual"              # Social exchange -> conversational response
    UNRELATED = "unrelated"        # Outside syllabus scope -> gentle redirect
    AMBIGUOUS = "ambiguous"        # Clarification needed before answering
    UNKNOWN = "unknown"            # Cannot determine -> default to chunk


class MatchStrategy(Enum):
    """Matching strategies used by exhaustive retrieval."""

    EXACT = "exact"       # Deterministic keyword matching (Python)
    SEMANTIC = "semantic" # Embedding-based similarity matching
    ENTITY = "entity"     # Dictionary/entity-based matching
    HYBRID_MATCH = "hybrid_match"  # Combination of above


@dataclass
class MatchSpan:
    """A span of matched text within a chunk."""

    start: int
    end: int
    matched_text: str
    strategy: MatchStrategy


@dataclass
class MatchResult:
    """A single match found during exhaustive retrieval."""

    chunk_id: str
    text: str
    source: str
    page: int | None
    match_type: str  # "exact" | "semantic" | "entity"
    match_text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExhaustiveResult:
    """Result of exhaustive document-wide retrieval."""

    intent: QueryIntent
    total_matches: int
    matches: list[MatchResult]
    pages_covered: list[int]
    sections: list[str]
    deduplicated: bool
    match_strategies_used: list[str]
    latency_ms: float
    notes: list[str] = field(default_factory=list)


@dataclass
class IntentClassification:
    """Result of classifying a user question's intent."""

    intent: QueryIntent
    confidence: float
    keywords_found: list[str]
    reasoning: str
