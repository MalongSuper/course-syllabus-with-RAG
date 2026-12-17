"""Embedding providers with caching and model-mismatch guards.

Two providers are supported:

* ``GeminiEmbeddingProvider`` -- Google Gemini embeddings (primary when an API key
  is available).
* ``LocalEmbeddingProvider`` -- SentenceTransformer embeddings (fully local fallback
  when Gemini is unavailable, the API key is missing, or authentication fails).

Query and document embeddings always come from the same provider/model, and vectors
produced by different models are never mixed in a single similarity search. The
active provider/model/dimension is recorded in index metadata and re-embedding is
triggered automatically when the configuration changes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

import google.generativeai as genai

logger = logging.getLogger(__name__)

CACHE_VERSION = 1


class EmbeddingProvider(Protocol):
    """Interface for embedding text documents and queries."""

    @property
    def model_name(self) -> str:
        ...

    @property
    def provider_type(self) -> str:
        """Either ``"gemini"`` or ``"local"``."""

    @property
    def dimension(self) -> int | None:
        """Vector dimension, or ``None`` until the first embedding is computed."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of documents. Returns shape ``(len(texts), dimension)``."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query. Returns shape ``(dimension,)``."""


@dataclass(frozen=True)
class EmbeddingModelInfo:
    """Recorded embedding model metadata stored alongside the vector index."""

    provider: str
    model_name: str
    dimension: int
    chunk_count: int
    cache_version: int = CACHE_VERSION


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so dot product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def _text_key(text: str, model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\x00")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


class GeminiEmbeddingProvider:
    """Gemini embedding provider (gemini-embedding-2 by default)."""

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-2") -> None:
        genai.configure(api_key=api_key)
        self._model_name = model_name
        self._dimension: int | None = None
        self._memory_cache: dict[str, np.ndarray] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_type(self) -> str:
        return "gemini"

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def _embed_one(self, text: str, task_type: str) -> np.ndarray:
        result = genai.embed_content(
            model=self._model_name,
            content=text,
            task_type=task_type,
        )
        vector = np.asarray(result["embedding"], dtype=np.float32)
        if self._dimension is None:
            self._dimension = int(vector.shape[0])
        return vector

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for text in texts:
            key = _text_key(text, self._model_name)
            if key in self._memory_cache:
                vectors.append(self._memory_cache[key])
                continue
            vector = self._embed_one(text, "retrieval_document")
            self._memory_cache[key] = vector
            vectors.append(vector)
        return _normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        key = _text_key(text, self._model_name)
        if key in self._memory_cache:
            return self._memory_cache[key]
        vector = self._embed_one(text, "retrieval_query")
        self._memory_cache[key] = vector
        return vector


class LocalEmbeddingProvider:
    """SentenceTransformer embedding provider (fully local)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on optional dep
            raise ImportError(
                "sentence-transformers is required for the local embedding provider. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._model_name = model_name
        self._dimension: int | None = None
        self._memory_cache: dict[str, np.ndarray] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_type(self) -> str:
        return "local"

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if self._dimension is None:
            self._dimension = int(vectors.shape[1])
        # Cache individually for query reuse.
        for text, vector in zip(texts, vectors):
            self._memory_cache[_text_key(text, self._model_name)] = vector
        return _normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        key = _text_key(text, self._model_name)
        if key in self._memory_cache:
            return self._memory_cache[key]
        vector = self._model.encode(
            text, convert_to_numpy=True, normalize_embeddings=True
        )
        vector = np.asarray(vector, dtype=np.float32)
        if self._dimension is None:
            self._dimension = int(vector.shape[0])
        self._memory_cache[key] = vector
        return _normalize(vector.reshape(1, -1))[0]


class DiskEmbeddingCache:
    """Optional on-disk cache for chunk embeddings keyed by provider, model, and text."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self.dir = Path(cache_dir)
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.npy"

    def _meta_path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str, expected_model: str) -> np.ndarray | None:
        if not self.enabled:
            return None
        npy_path = self._path(key)
        meta_path = self._meta_path(key)
        if not npy_path.exists() or not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if meta.get("model_name") != expected_model:
            return None
        try:
            return np.load(npy_path)
        except Exception:
            return None

    def put(self, key: str, vector: np.ndarray, model_name: str) -> None:
        if not self.enabled:
            return
        try:
            np.save(self._path(key), vector)
            self._meta_path(key).write_text(
                json.dumps({"model_name": model_name, "version": CACHE_VERSION})
            )
        except OSError as exc:
            logger.warning("Failed to write embedding cache entry %s: %s", key, exc)


class EmbeddingManager:
    """Manages the active embedding provider, caching, and index-model consistency.

    Responsibilities:
    * Select Gemini (primary) with automatic local fallback.
    * Cache embeddings in memory and on disk so unchanged documents are not
      re-embedded.
    * Record provider/model/dimension in index metadata.
    * Guard against comparing vectors from different models.
    """

    def __init__(
        self,
        settings: Any,
        gemini_config: Any,
        cache: DiskEmbeddingCache | None = None,
    ) -> None:
        self.settings = settings
        self.gemini_config = gemini_config
        self.cache = cache or DiskEmbeddingCache(settings.cache_dir, settings.cache_enabled)
        self.provider: EmbeddingProvider | None = None
        self.model_info: EmbeddingModelInfo | None = None
        self._memory_chunk_cache: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ setup

    def _build_gemini_provider(self) -> GeminiEmbeddingProvider:
        return GeminiEmbeddingProvider(
            api_key=self.gemini_config.api_key,
            model_name=self.gemini_config.embedding_model,
        )

    def _build_local_provider(self) -> LocalEmbeddingProvider:
        return LocalEmbeddingProvider(model_name=self.settings.local_embedding_model)

    def initialize(self, prefer_gemini: bool = True) -> str:
        """Select and initialize the embedding provider.

        Returns the provider type in use (``"gemini"`` or ``"local"``).
        Raises ``RuntimeError`` if no provider can be initialized.
        """
        last_error: str | None = None

        if prefer_gemini or self.settings.embedding_provider == "gemini":
            try:
                self.provider = self._build_gemini_provider()
                # Touch the API to fail fast on invalid credentials.
                self.provider.embed_query("connection check")
                logger.info(
                    "Using Gemini embedding provider: %s",
                    self.provider.model_name,
                )
                return "gemini"
            except Exception as exc:  # noqa: BLE001 - fallback path below
                last_error = str(exc)
                logger.warning("Gemini embedding unavailable: %s", last_error)
                self.provider = None

        if self.settings.embedding_provider in {"local", "auto"}:
            try:
                self.provider = self._build_local_provider()
                self.provider.embed_query("connection check")
                logger.info(
                    "Using local embedding provider: %s",
                    self.provider.model_name,
                )
                return "local"
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                logger.warning("Local embedding unavailable: %s", last_error)
                self.provider = None

        if self.settings.embedding_provider == "gemini":
            raise RuntimeError(
                f"Gemini embedding provider failed and local fallback is disabled: {last_error}"
            )
        raise RuntimeError(
            "No embedding provider could be initialized. "
            f"Gemini error: {last_error}. Set GEMINI_API_KEY or install "
            "sentence-transformers for a local fallback."
        )

    # ------------------------------------------------------------------ caching

    def _cache_key(self, text: str) -> str:
        assert self.provider is not None
        return _text_key(text, self.provider.model_name)

    def _cached_chunk_vector(self, key: str) -> np.ndarray | None:
        if key in self._memory_chunk_cache:
            return self._memory_chunk_cache[key]
        vector = self.cache.get(key, self.provider.model_name if self.provider else "")  # type: ignore[arg-type]
        if vector is not None:
            self._memory_chunk_cache[key] = vector
        return vector

    # ------------------------------------------------------------------ index embedding

    def embed_chunks(
        self, texts: list[str], chunk_keys: list[str] | None = None
    ) -> np.ndarray:
        """Embed document chunks, reusing cached vectors when possible.

        ``chunk_keys`` are optional precomputed cache keys (e.g. derived from
        chunk content + file hash) used to persist reuse across runs.
        """
        if self.provider is None:
            raise RuntimeError("Embedding provider is not initialized")

        vectors: list[np.ndarray] = []
        to_embed: list[tuple[int, str]] = []

        for index, text in enumerate(texts):
            key = chunk_keys[index] if chunk_keys else self._cache_key(text)
            cached = self._cached_chunk_vector(key)
            if cached is not None:
                vectors.append(cached)
            else:
                vectors.append(np.zeros(0, dtype=np.float32))  # placeholder
                to_embed.append((index, text))

        if to_embed:
            fresh = self.provider.embed_texts([text for _, text in to_embed])
            for (index, _), vector in zip(to_embed, fresh):
                key = (
                    chunk_keys[index] if chunk_keys else self._cache_key(texts[index])
                )
                self.cache.put(key, vector, self.provider.model_name)
                self._memory_chunk_cache[key] = vector
                vectors[index] = vector

        return _normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, question: str) -> np.ndarray:
        if self.provider is None:
            raise RuntimeError("Embedding provider is not initialized")
        key = self._cache_key(question)
        cached = self._cached_chunk_vector(key)
        if cached is not None:
            return cached
        vector = self.provider.embed_query(question)
        self.cache.put(key, vector, self.provider.model_name)
        self._memory_chunk_cache[key] = vector
        return vector

    def record_index(
        self, chunk_count: int
    ) -> EmbeddingModelInfo:
        """Record the model used to build the current index."""
        if self.provider is None or self.provider.dimension is None:
            raise RuntimeError("Embedding provider is not initialized")
        self.model_info = EmbeddingModelInfo(
            provider=self.provider.provider_type,
            model_name=self.provider.model_name,
            dimension=self.provider.dimension,
            chunk_count=chunk_count,
        )
        return self.model_info

    def verify_compatible(self, question: str) -> np.ndarray:
        """Embed a query and verify it matches the indexed model.

        Raises ``ValueError`` with a re-index hint if the query model differs from
        the index model, so vectors from different models are never compared.
        """
        if self.model_info is None:
            raise RuntimeError("Index has not been built yet")
        assert self.provider is not None
        if (
            self.provider.provider_type != self.model_info.provider
            or self.provider.model_name != self.model_info.model_name
        ):
            raise ValueError(
                "Embedding model changed since index was built "
                f"({self.model_info.provider}/{self.model_info.model_name} -> "
                f"{self.provider.provider_type}/{self.provider.model_name}). "
                "Re-ingest the syllabus to rebuild the index."
            )
        query_vector = self.embed_query(question)
        if int(query_vector.shape[0]) != int(self.model_info.dimension):
            raise ValueError(
                f"Query embedding dimension {query_vector.shape[0]} does not match "
                f"index dimension {self.model_info.dimension}. Re-ingest the syllabus."
            )
        return query_vector
