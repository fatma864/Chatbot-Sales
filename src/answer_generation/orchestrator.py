"""Orchestrate customer-facing responses from handler results."""

from __future__ import annotations

import logging
from typing import Any

from src.agent_router.contracts import HandlerResult
from src.answer_generation.generator import AnswerGenerator

logger = logging.getLogger(__name__)


def _has_greeting(understanding: dict[str, Any] | None) -> bool:
    """Whether query understanding found a greeting in the message."""
    if not isinstance(understanding, dict):
        return False

    secondary = understanding.get("secondary_intents") or []

    return any(
        str(intent).strip().lower() == "greeting"
        for intent in secondary
    )


class ResponseOrchestrator:
    """Convert handler outputs into safe customer-facing responses."""

    def __init__(
        self,
        answer_generator: AnswerGenerator | None = None,
    ) -> None:
        self._answer_generator = (
            answer_generator or AnswerGenerator()
        )

    def process(
        self,
        result: HandlerResult,
        original_query: str,
        understanding_metadata: dict[str, Any] | None = None,
    ) -> HandlerResult:
        """Prepare the final response without rerouting the request."""

        metadata = dict(result.metadata)

        if understanding_metadata is not None:
            metadata["understanding"] = understanding_metadata

        # Process compound results before checking result.success.
        # Partial compound failures may still contain useful evidence.
        if result.handler_name == "compound_orchestrator":
            return self._process_compound(
                result=result,
                query=metadata.get("parent_query") or original_query,
                metadata=metadata,
            )

        # Do not attempt generation after a failed single handler.
        if not result.success:
            return result.model_copy(
                update={"metadata": metadata}
            )

        output_type = metadata.get("output_type")

        # RAG returned evidence, not a polished customer response.
        if output_type == "retrieved_evidence":
            return self._generate_from_evidence(
                result=result,
                query=original_query,
                evidence=metadata.get("evidence", []),
                metadata=metadata,
            )

        # Other handlers may already return customer-facing text.
        # Do not send every response through an LLM automatically.
        return result.model_copy(
            update={"metadata": metadata}
        )

    def _generate_from_evidence(
        self,
        result: HandlerResult,
        query: str,
        evidence: Any,
        metadata: dict[str, Any],
    ) -> HandlerResult:
        """Generate an answer from one query's evidence."""

        if not isinstance(evidence, list) or not evidence:
            return self._generation_failure(
                result=result,
                metadata=metadata,
                error_code="NO_ANSWER_EVIDENCE",
            )

        # CHANGED: the generator now also receives the understanding,
        # so it knows about a greeting, the product, and general questions.
        understanding = metadata.get("understanding")

        try:
            answer = self._answer_generator.generate(
                query=query,
                evidence=evidence,
                understanding=understanding,
            )
        except Exception:
            logger.exception("Answer generation failed.")

            return self._generation_failure(
                result=result,
                metadata=metadata,
                error_code="ANSWER_GENERATION_FAILED",
            )

        return HandlerResult(
            response_text=answer,
            handler_name="answer_generation",
            success=True,
            handoff_required=result.handoff_required,
            metadata={
                **metadata,
                "output_type": "final_answer",
                "answer_source_handler": result.handler_name,
                "answer_generation_succeeded": True,
                # CHANGED: tells the pipeline not to prepend its own greeting.
                "greeting_handled_by_generator": _has_greeting(
                    understanding
                ),
            },
        )

    def _process_compound(
        self,
        result: HandlerResult,
        query: str,
        metadata: dict[str, Any],
    ) -> HandlerResult:
        """Synthesize evidence from compound subqueries."""

        task_results = metadata.get("task_results", [])

        if not isinstance(task_results, list) or not task_results:
            return self._generation_failure(
                result=result,
                metadata=metadata,
                error_code="MISSING_COMPOUND_TASK_RESULTS",
            )

        combined_evidence: list[dict[str, Any]] = []
        failed_queries: list[str] = []

        for task in task_results:
            if not isinstance(task, dict):
                continue

            task_query = str(task.get("query", "")).strip()

            if not task.get("success"):
                if task_query:
                    failed_queries.append(task_query)
                continue

            # graph.py must preserve each handler's metadata here.
            task_metadata = task.get("metadata", {})

            if not isinstance(task_metadata, dict):
                continue

            task_evidence = task_metadata.get("evidence", [])

            if not isinstance(task_evidence, list):
                continue

            for item in task_evidence:
                if not isinstance(item, dict):
                    continue

                content = item.get("content")

                if not isinstance(content, str) or not content.strip():
                    continue

                combined_evidence.append(
                    {
                        "content": (
                            f"السؤال الفرعي: {task_query}\n"
                            f"المعلومة المرجعية: {content.strip()}"
                        )
                    }
                )

        # Never generate a compound answer without evidence.
        if not combined_evidence:
            return self._generation_failure(
                result=result,
                metadata=metadata,
                error_code="NO_COMPOUND_EVIDENCE",
            )

        generation_query = query

        if failed_queries:
            generation_query += (
                "\n\nملاحظة: لم تتوفر نتيجة ناجحة للأسئلة الفرعية "
                "التالية. لا تجب عنها ولا تستنتج إجابتها:\n- "
                + "\n- ".join(failed_queries)
            )

        # CHANGED: for compound questions pass only the greeting signal.
        # The product/domain of the parent query would be misleading
        # because each sub-query can be about something different.
        parent_understanding = metadata.get("understanding")
        has_greeting = _has_greeting(parent_understanding)
        compound_understanding = (
            {"secondary_intents": ["greeting"]} if has_greeting else None
        )

        try:
            answer = self._answer_generator.generate(
                query=generation_query,
                evidence=combined_evidence,
                understanding=compound_understanding,
            )
        except Exception:
            logger.exception(
                "Compound answer generation failed."
            )

            return self._generation_failure(
                result=result,
                metadata=metadata,
                error_code="ANSWER_GENERATION_FAILED",
            )

        return HandlerResult(
            response_text=answer,
            handler_name="answer_generation",
            success=True,
            handoff_required=result.handoff_required,
            metadata={
                **metadata,
                "output_type": "final_answer",
                "answer_source_handler": "compound_orchestrator",
                "answer_generation_succeeded": True,
                "compound_answer_partial": bool(failed_queries),
                "failed_subqueries": failed_queries,
                "evidence_count": len(combined_evidence),
                "greeting_handled_by_generator": has_greeting,
            },
            error_code=(
                "PARTIAL_COMPOUND_FAILURE"
                if failed_queries
                else None
            ),
        )

    @staticmethod
    def _generation_failure(
        result: HandlerResult,
        metadata: dict[str, Any],
        error_code: str,
    ) -> HandlerResult:
        """Return a safe fallback without exposing raw evidence."""

        return HandlerResult(
            response_text=(
                "معلش، مش قادر أأكد الإجابة من المعلومات المتاحة "
                "دلوقتي. ممكن نراجع النقطة دي مع فريق المبيعات."
            ),
            handler_name="answer_generation",
            success=False,
            handoff_required=result.handoff_required,
            metadata={
                **metadata,
                "output_type": "generation_fallback",
                "answer_generation_succeeded": False,
            },
            error_code=error_code,
        )