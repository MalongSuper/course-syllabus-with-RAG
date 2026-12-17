"""RAG evaluation module.

Measures whether the hybrid architecture improves retrieval and generation
quality. Computes, per retrieval strategy:

* Retrieval metrics: cosine similarity, precision@K, recall@K, MRR, nDCG@K.
* Generation metrics (LLM-as-judge): faithfulness, answer relevancy,
  answer correctness, context precision, context recall.
* Latency: retrieval latency, generation latency, total response time.

Strategies compared:
1. Existing chunk-based RAG
2. Metadata-aware semantic RAG
3. Full-document long-context processing
4. Hybrid retrieval

Relevance judgments come from the evaluation dataset
(RAG/eval_dataset.json): a retrieved chunk counts as relevant when its page is
listed in ``relevant_pages`` or its text contains one of ``relevant_keywords``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from config import AskResult, RAGSettings
from metadata import Chunk
from retrieval import RetrievalFilters, StrategySelector

logger = logging.getLogger(__name__)

SCORE_RE = re.compile(r"0?\.\d+|1\.0|1|0")
JSON_CODE_RE = re.compile(r"\{[\s\S]*\}")


# --------------------------------------------------------------------------- #
# Retrieval metrics
# --------------------------------------------------------------------------- #

def _is_relevant(chunk: dict[str, Any], case: dict[str, Any]) -> bool:
    page = chunk.get("page")
    relevant_pages = case.get("relevant_pages") or []
    if page is not None and page in relevant_pages:
        return True
    text = (chunk.get("text") or "").lower()
    return any(kw.lower() in text for kw in (case.get("relevant_keywords") or []))


def precision_at_k(chunks: list[dict[str, Any]], case: dict[str, Any], k: int) -> float:
    k = max(1, k)
    top = chunks[:k]
    if not top:
        return 0.0
    return sum(1 for c in top if _is_relevant(c, case)) / len(top)


def recall_at_k(chunks: list[dict[str, Any]], case: dict[str, Any], k: int) -> float:
    relevant_pages = case.get("relevant_pages") or []
    keywords = case.get("relevant_keywords") or []
    if not relevant_pages and not keywords:
        return 0.0
    found_pages: set[int] = set()
    found_keywords: set[str] = set()
    for c in chunks[:k]:
        if _is_relevant(c, case):
            page = c.get("page")
            if page is not None and page in relevant_pages:
                found_pages.add(page)
            text = (c.get("text") or "").lower()
            for kw in keywords:
                if kw.lower() in text:
                    found_keywords.add(kw.lower())
    expected = len(set(relevant_pages)) + len(set(keywords))
    if expected == 0:
        return 0.0
    return (len(found_pages) + len(found_keywords)) / expected


def mrr(chunks: list[dict[str, Any]], case: dict[str, Any]) -> float:
    for rank, c in enumerate(chunks, start=1):
        if _is_relevant(c, case):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(chunks: list[dict[str, Any]], case: dict[str, Any], k: int) -> float:
    k = max(1, k)
    gains = [1.0 if _is_relevant(c, case) else 0.0 for c in chunks[:k]]
    if not any(gains):
        return 0.0
    dcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mean_cosine_similarity(scores: list[float]) -> float:
    return float(np.mean(scores)) if scores else 0.0


# --------------------------------------------------------------------------- #
# Exhaustive retrieval metrics
# --------------------------------------------------------------------------- #

def counting_accuracy(
    predicted_count: int, ground_truth_count: int
) -> float:
    """Accuracy of a count prediction: 1.0 if exact, partial if close."""
    if ground_truth_count == 0:
        return 1.0 if predicted_count == 0 else 0.0
    if predicted_count == ground_truth_count:
        return 1.0
    # Partial credit for close counts (within 20%)
    diff = abs(predicted_count - ground_truth_count)
    ratio = diff / ground_truth_count
    return max(0.0, 1.0 - ratio)


def entity_extraction_precision(
    extracted: list[str], ground_truth: list[str]
) -> float:
    """Precision of entity extraction."""
    if not extracted:
        return 0.0
    gt_set = {e.lower() for e in ground_truth}
    correct = sum(1 for e in extracted if e.lower() in gt_set)
    return correct / len(extracted)


def entity_extraction_recall(
    extracted: list[str], ground_truth: list[str]
) -> float:
    """Recall of entity extraction."""
    if not ground_truth:
        return 0.0
    ext_set = {e.lower() for e in extracted}
    correct = sum(1 for e in ground_truth if e.lower() in ext_set)
    return correct / len(ground_truth)


def completeness_of_evidence(
    retrieved_pages: list[int], relevant_pages: list[int]
) -> float:
    """Fraction of relevant pages covered by retrieved evidence."""
    if not relevant_pages:
        return 0.0
    retrieved_set = set(retrieved_pages)
    relevant_set = set(relevant_pages)
    covered = retrieved_set & relevant_set
    return len(covered) / len(relevant_set)


def citation_accuracy(
    sources: list[dict[str, Any]], case: dict[str, Any]
) -> float:
    """Accuracy of page citations: fraction of sources citing a relevant page."""
    if not sources:
        return 0.0
    relevant_pages = set(case.get("relevant_pages") or [])
    if not relevant_pages:
        return 0.0
    correct = sum(
        1 for s in sources if s.get("page") in relevant_pages
    )
    return correct / len(sources)


# --------------------------------------------------------------------------- #
# LLM-as-judge generation metrics
# --------------------------------------------------------------------------- #

def _judge_score(generate_fn, prompt: str) -> float:
    try:
        response = generate_fn(prompt)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        logger.warning("LLM judge call failed: %s", exc)
        return 0.0
    numbers = SCORE_RE.findall(response or "")
    for token in numbers:
        try:
            value = float(token)
        except ValueError:
            continue
        if 0.0 <= value <= 1.0:
            return value
    return 0.0


def faithfulness(generate_fn, answer: str, context: str) -> float:
    prompt = (
        "You are a strict evaluator. Score whether every claim in the ANSWER is "
        "supported by the CONTEXT. Return only a number between 0 and 1.\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nScore:"
    )
    return _judge_score(generate_fn, prompt)


def answer_relevancy(generate_fn, question: str, answer: str) -> float:
    prompt = (
        "Score how relevant the ANSWER is to the QUESTION (0 = not relevant, "
        "1 = fully answers). Return only a number between 0 and 1.\n"
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nScore:"
    )
    return _judge_score(generate_fn, prompt)


def answer_correctness(generate_fn, question: str, answer: str, reference: str) -> float:
    prompt = (
        "Score the correctness of the ANSWER compared to the REFERENCE answer "
        "(0 = incorrect, 1 = fully correct). Return only a number between 0 and 1.\n"
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nREFERENCE:\n{reference}\n\nScore:"
    )
    return _judge_score(generate_fn, prompt)


def context_precision(generate_fn, question: str, chunks: list[dict[str, Any]]) -> float:
    context = "\n\n".join(c.get("text", "") for c in chunks)
    prompt = (
        "Score the precision of the retrieved CONTEXT for the QUESTION: what "
        "fraction of the context is relevant and useful (0 = none, 1 = all). "
        "Return only a number between 0 and 1.\n"
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nScore:"
    )
    return _judge_score(generate_fn, prompt)


def context_recall(generate_fn, question: str, reference: str, chunks: list[dict[str, Any]]) -> float:
    context = "\n\n".join(c.get("text", "") for c in chunks)
    prompt = (
        "Score the recall of the retrieved CONTEXT: does it contain all "
        "information needed to answer the QUESTION given the REFERENCE answer "
        "(0 = missing everything, 1 = contains everything needed). "
        "Return only a number between 0 and 1.\n"
        f"QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nCONTEXT:\n{context}\n\nScore:"
    )
    return _judge_score(generate_fn, prompt)


# --------------------------------------------------------------------------- #
# Per-case evaluation
# --------------------------------------------------------------------------- #

@dataclass
class CaseResult:
    case_id: str
    question: str
    case_type: str
    strategy: str
    answer: str
    sources: list[dict[str, Any]]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    retrieval_metrics: dict[str, float] = field(default_factory=dict)
    generation_metrics: dict[str, float] = field(default_factory=dict)
    exhaustive_metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class StrategyReport:
    strategy: str
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def averages(self) -> dict[str, float]:
        if not self.cases:
            return {}
        keys = [
            "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
            "mean_cosine", "faithfulness", "answer_relevancy", "answer_correctness",
            "context_precision", "context_recall",
            "counting_accuracy", "entity_precision", "entity_recall",
            "completeness", "citation_accuracy",
            "retrieval_latency_ms", "generation_latency_ms", "total_latency_ms",
        ]
        out: dict[str, float] = {}
        for key in keys:
            values = []
            for c in self.cases:
                if key in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "mean_cosine"):
                    values.append(c.retrieval_metrics.get(key, 0.0))
                elif key in ("faithfulness", "answer_relevancy", "answer_correctness",
                             "context_precision", "context_recall"):
                    values.append(c.generation_metrics.get(key, 0.0))
                elif key in ("counting_accuracy", "entity_precision", "entity_recall",
                             "completeness", "citation_accuracy"):
                    values.append(c.exhaustive_metrics.get(key, 0.0))
                elif key == "retrieval_latency_ms":
                    values.append(c.retrieval_latency_ms)
                elif key == "generation_latency_ms":
                    values.append(c.generation_latency_ms)
                else:
                    values.append(c.total_latency_ms)
            out[key] = float(np.mean(values)) if values else 0.0
        return out


class RAGEvaluator:
    def __init__(
        self,
        rag_factory: Callable[[str | Path], Any],
        settings: RAGSettings,
        dataset_path: str | Path = "RAG/eval_dataset.json",
        top_k: int = 5,
    ) -> None:
        self.rag_factory = rag_factory
        self.settings = settings
        self.dataset_path = Path(dataset_path)
        self.top_k = top_k
        self.dataset: list[dict[str, Any]] = []
        self.reports: dict[str, StrategyReport] = {
            "chunk": StrategyReport("chunk"),
            "long_context": StrategyReport("long_context"),
            "hybrid": StrategyReport("hybrid"),
            "auto": StrategyReport("auto"),
        }

    def load_dataset(self) -> list[dict[str, Any]]:
        with self.dataset_path.open(encoding="utf-8") as f:
            self.dataset = json.load(f)
        return self.dataset

    def _relevance_flags(self, chunks: list[dict[str, Any]], case: dict[str, Any]) -> list[bool]:
        return [_is_relevant(c, case) for c in chunks]

    def _retrieval_metrics(self, chunks: list[dict[str, Any]], case: dict[str, Any]) -> dict[str, float]:
        scores = [float(c.get("score", 0.0)) for c in chunks]
        k = self.top_k
        return {
            "precision_at_k": precision_at_k(chunks, case, k),
            "recall_at_k": recall_at_k(chunks, case, k),
            "mrr": mrr(chunks, case),
            "ndcg_at_k": ndcg_at_k(chunks, case, k),
            "mean_cosine": mean_cosine_similarity(scores),
        }

    def _generation_metrics(
        self,
        generate_fn,
        question: str,
        answer: str,
        reference: str,
        chunks: list[dict[str, Any]],
    ) -> dict[str, float]:
        context = "\n\n".join(c.get("text", "") for c in chunks)
        return {
            "faithfulness": faithfulness(generate_fn, answer, context),
            "answer_relevancy": answer_relevancy(generate_fn, question, answer),
            "answer_correctness": answer_correctness(generate_fn, question, answer, reference),
            "context_precision": context_precision(generate_fn, question, chunks),
            "context_recall": context_recall(generate_fn, question, reference, chunks),
        }

    def _run_case(self, rag, case: dict[str, Any], strategy: str) -> CaseResult:
        question = case["question"]
        reference = case.get("expected_answer", "")
        filters = RetrievalFilters(**case.get("filters", {})) if case.get("filters") else RetrievalFilters()

        t0 = time.perf_counter()
        result: AskResult = rag.ask_full(
            question,
            top_k=self.top_k,
            strategy=strategy,
            filters=filters,
        )
        t1 = time.perf_counter()

        retrieval_metrics = self._retrieval_metrics(result.sources, case)
        generation_metrics = self._generation_metrics(
            rag.generate_text, question, result.answer, reference, result.sources
        )

        # Exhaustive metrics for counting/listing questions.
        exhaustive_metrics: dict[str, float] = {}
        case_type = case.get("type", "simple")

        if case_type in ("counting", "listing") and result.sources:
            # Counting accuracy
            gt_count = case.get("ground_truth_count")
            if gt_count is not None:
                # Try to extract predicted count from answer text.
                predicted_count = self._extract_count_from_answer(result.answer)
                exhaustive_metrics["counting_accuracy"] = counting_accuracy(
                    predicted_count, gt_count
                )

            # Entity extraction precision/recall
            gt_entities = case.get("ground_truth_entities", [])
            if gt_entities:
                extracted_entities = self._extract_entities_from_answer(
                    result.answer, gt_entities
                )
                exhaustive_metrics["entity_precision"] = entity_extraction_precision(
                    extracted_entities, gt_entities
                )
                exhaustive_metrics["entity_recall"] = entity_extraction_recall(
                    extracted_entities, gt_entities
                )

            # Completeness of evidence (page coverage)
            gt_pages = case.get("relevant_pages", [])
            if gt_pages:
                retrieved_pages: list[int] = []
                for s in result.sources:
                    p = s.get("page")
                    if isinstance(p, int):
                        retrieved_pages.append(p)
                exhaustive_metrics["completeness"] = completeness_of_evidence(
                    retrieved_pages, gt_pages
                )

            # Citation accuracy
            exhaustive_metrics["citation_accuracy"] = citation_accuracy(
                result.sources, case
            )

        return CaseResult(
            case_id=case["id"],
            question=question,
            case_type=case.get("type", "simple"),
            strategy=strategy,
            answer=result.answer,
            sources=result.sources,
            retrieval_latency_ms=result.retrieval_latency_ms,
            generation_latency_ms=result.generation_latency_ms,
            total_latency_ms=result.total_latency_ms,
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            exhaustive_metrics=exhaustive_metrics,
            notes=list(result.retrieval_metadata.notes),
        )

    def _extract_count_from_answer(self, answer: str) -> int:
        """Extract a count number from an answer string."""
        match = re.search(r"(?:total|count|occurrences?)\s*:?\s*(\d+)", answer, re.IGNORECASE)
        if match:
            return int(match.group(1))
        # Fallback: find first standalone number
        match = re.search(r"\b(\d+)\b", answer)
        return int(match.group(1)) if match else 0

    def _extract_entities_from_answer(
        self, answer: str, ground_truth: list[str]
    ) -> list[str]:
        """Extract mentioned entities from an answer by matching against ground truth."""
        answer_lower = answer.lower()
        found: list[str] = []
        for entity in ground_truth:
            if entity.lower() in answer_lower:
                found.append(entity)
        return found

    def run(self, syllabus_paths: list[str | Path]) -> dict[str, Any]:
        """Evaluate every strategy on every question for every syllabus."""
        self.load_dataset()
        for path in syllabus_paths:
            path = Path(path)
            logger.info("Evaluating syllabus: %s", path.name)
            rag = self.rag_factory(path)
            for case in self.dataset:
                for strategy in self.reports:
                    try:
                        case_result = self._run_case(rag, case, strategy)
                        self.reports[strategy].cases.append(case_result)
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("Strategy %s failed on case %s: %s", strategy, case["id"], exc)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "strategies": {},
            "n_cases": len(self.dataset),
        }
        for name, report in self.reports.items():
            out["strategies"][name] = report.averages
        return out

    def print_report(self) -> None:
        summary = self.summary()
        header = (
            f"{'strategy':<14} {'P@K':>6} {'R@K':>6} {'MRR':>6} {'nDCG':>6} "
            f"{'cosSim':>7} {'faith.':>7} {'rel.':>6} {'corr.':>6} "
            f"{'ctxP':>6} {'ctxR':>6} {'retrLat':>8} {'genLat':>8} {'totLat':>8}"
        )
        print("\nRAG Evaluation Report")
        print("=" * len(header))
        print(header)
        print("-" * len(header))
        for name, data in summary["strategies"].items():
            print(
                f"{name:<14} "
                f"{data.get('precision_at_k', 0):>6.3f} "
                f"{data.get('recall_at_k', 0):>6.3f} "
                f"{data.get('mrr', 0):>6.3f} "
                f"{data.get('ndcg_at_k', 0):>6.3f} "
                f"{data.get('mean_cosine', 0):>7.3f} "
                f"{data.get('faithfulness', 0):>7.3f} "
                f"{data.get('answer_relevancy', 0):>6.3f} "
                f"{data.get('answer_correctness', 0):>6.3f} "
                f"{data.get('context_precision', 0):>6.3f} "
                f"{data.get('context_recall', 0):>6.3f} "
                f"{data.get('retrieval_latency_ms', 0):>8.1f} "
                f"{data.get('generation_latency_ms', 0):>8.1f} "
                f"{data.get('total_latency_ms', 0):>8.1f}"
            )
        print()

    def save(self, path: str | Path = "RAG/eval_results.json") -> None:
        payload = {
            "summary": self.summary(),
            "cases": {
                name: [asdict(c) for c in report.cases]
                for name, report in self.reports.items()
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Evaluation results saved to %s", path)
