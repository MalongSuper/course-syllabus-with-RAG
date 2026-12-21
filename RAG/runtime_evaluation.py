"""Real-time answer evaluation for normal syllabus chat requests."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable


JSON_RE = re.compile(r"\{[\s\S]*\}")


@dataclass(frozen=True)
class CriterionResult:
    status: str
    reasoning: str = ""
    weaknesses: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationResult:
    status: str
    criteria: dict[str, CriterionResult]
    missing_information: list[str]
    weaknesses: list[str]
    recovery_action: str

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class RuntimeAnswerEvaluator:
    """Evaluates an answer against the evidence that was actually retrieved."""

    CRITERIA = ("faithfulness", "relevance", "evidence_coverage", "completeness")

    def __init__(self, generate_fn: Callable[[str], str]) -> None:
        self.generate_fn = generate_fn

    def evaluate(
        self,
        question: str,
        answer: str,
        evidence: list[dict[str, Any]],
        query_understanding: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        context = "\n\n".join(
            f"[{index}] (source: {item.get('source', 'unknown')}"
            f"{', p. ' + str(item['page']) if item.get('page') is not None else ''}) "
            f"{item.get('text', '')}"
            for index, item in enumerate(evidence, start=1)
        )
        prompt = (
            "You are a strict evidence evaluator for a course-syllabus chatbot. "
            "Evaluate the answer using only the retrieved evidence. Do not use "
            "outside knowledge. Return a single valid JSON object with this shape:\n"
            '{"status":"passed|failed|error",'
            '"criteria":{"faithfulness":{"status":"passed|failed",'
            '"reasoning":"...","weaknesses":["..."]},'
            '"relevance":{"status":"passed|failed","reasoning":"...","weaknesses":["..."]},'
            '"evidence_coverage":{"status":"passed|failed","reasoning":"...","weaknesses":["..."]},'
            '"completeness":{"status":"passed|failed","reasoning":"...","weaknesses":["..."]}},'
            '"missing_information":["..."],"weaknesses":["..."],'
            '"recovery_action":"retry_evidence_expansion|reinterpret_question|'
            'remove_unsupported_claims|broaden_exhaustive_retrieval|'
            'deterministic_counting|qualified_answer"}\n\n'
            "Faithfulness: every important claim must be supported and citations must "
            "match retrieved evidence.\n"
            "Relevance: the answer must address the original question and requested scope.\n"
            "Evidence coverage: determine whether all relevant sections/pages needed by "
            "the question appear in the evidence.\n"
            "Completeness: all requested items, comparisons, or listings must be addressed.\n"
            "Mark the overall status failed if any criterion fails.\n\n"
            f"QUERY UNDERSTANDING:\n{json.dumps(query_understanding or {}, ensure_ascii=False)}\n\n"
            f"ORIGINAL QUESTION:\n{question}\n\n"
            f"GENERATED ANSWER:\n{answer}\n\n"
            f"RETRIEVED EVIDENCE:\n{context or '[No evidence retrieved]'}"
        )

        try:
            raw = self.generate_fn(prompt)
        except Exception as exc:
            return self._error_result(f"Evaluator call failed: {exc}")

        match = JSON_RE.search(raw or "")
        if not match:
            return self._error_result("Evaluator returned no JSON.")
        try:
            payload = json.loads(match.group(0))
            return self._parse_result(payload)
        except (json.JSONDecodeError, TypeError, AttributeError):
            return self._error_result("Evaluator returned malformed JSON.")

    def _parse_result(self, payload: dict[str, Any]) -> EvaluationResult:
        criteria: dict[str, CriterionResult] = {}
        for name in self.CRITERIA:
            raw = payload.get("criteria", {}).get(name, {})
            status = "passed" if isinstance(raw, dict) and raw.get("status") == "passed" else "failed"
            weaknesses = raw.get("weaknesses", []) if isinstance(raw, dict) else []
            criteria[name] = CriterionResult(
                status=status,
                reasoning=str(raw.get("reasoning", "")) if isinstance(raw, dict) else "",
                weaknesses=[str(item) for item in weaknesses]
                if isinstance(weaknesses, list)
                else [],
            )

        failed = any(result.status == "failed" for result in criteria.values())
        status = "failed" if failed or payload.get("status") != "passed" else "passed"
        missing = payload.get("missing_information", [])
        weaknesses = payload.get("weaknesses", [])
        return EvaluationResult(
            status=status,
            criteria=criteria,
            missing_information=[str(item) for item in missing]
            if isinstance(missing, list)
            else [],
            weaknesses=[str(item) for item in weaknesses]
            if isinstance(weaknesses, list)
            else [],
            recovery_action=str(
                payload.get("recovery_action", "retry_evidence_expansion")
            ),
        )

    @staticmethod
    def _error_result(reason: str) -> EvaluationResult:
        criteria = {
            name: CriterionResult(status="failed", reasoning=reason)
            for name in RuntimeAnswerEvaluator.CRITERIA
        }
        return EvaluationResult(
            status="error",
            criteria=criteria,
            missing_information=[],
            weaknesses=[reason],
            recovery_action="retry_evidence_expansion",
        )
