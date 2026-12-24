"""Injectable query paraphrasing service: one LLM call, then deterministic validation.

Only a ``valid`` ParaphraseResult may reach retrieval. Each ``paraphrase`` call makes exactly
one LLM call and never retries by itself; a caller may run one repair round by calling again
with ``feedback`` (the previous attempt's validator messages). There is no fallback: provider
failures (an explicit exception tuple) become ``unavailable`` with a sanitized message; every
other exception from the LLM or reviewer propagates unchanged.
"""
from collections.abc import Callable, Mapping, Sequence

from pydantic import BaseModel, ValidationError

from config.settings import ParaphraseSettings, load_paraphrase_settings
from src.query_paraphrase.entities import EntityRegistry
from src.query_paraphrase.prompts import build_paraphrase_prompt
from src.query_paraphrase.schemas import (ParaphraseResult, QATurn, QueryPlan, SemanticReview,
                                          ValidationIssue)
from src.query_paraphrase.validator import (AcceptedContext, _check_text, accepted_context,
                                            prepare_history, validate_plan)
from src.semantic import SemanticLayer, default_layer

DEFAULT_PROVIDER_ERRORS = (TimeoutError, ConnectionError)


def _issue(code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, subquery_id=None)


def _unavailable(code: str, error: Exception, subject: str, semantic_status: str):
    # Only the class name is reported: str(exc) and args may carry keys or payloads.
    return ParaphraseResult(status="unavailable", plan=None, semantic_status=semantic_status,
                            issues=[_issue(code, f"{subject} unavailable: {type(error).__name__}")])


def _check_callable(value, name: str) -> None:
    if not callable(value):
        raise TypeError(f"{name} must be callable")


def _check_provider_errors(value) -> tuple:
    if not isinstance(value, tuple) or not value:
        raise TypeError("provider_errors must be a non-empty tuple of exception classes")
    if not all(isinstance(item, type) and issubclass(item, Exception) for item in value):
        raise TypeError("provider_errors must contain only Exception subclasses")
    return value


class QueryParaphraser:
    """Build a Vietnamese prompt, call ``llm(prompt)`` once and validate the output.

    ``llm`` may return JSON text, a mapping or a Pydantic model; whatever it returns is
    re-validated strictly by validate_plan. Defaults for settings and the semantic layer are
    resolved once at construction. One layer reaches both the prompt and the validator:
    ``semantic`` if given (its ``entities`` is the registry); else, with ``registry`` only,
    ``SemanticLayer.load(registry=registry)``; else the process-cached ``default_layer()``.
    Giving both requires ``semantic.entities is registry``.

    ``semantic_reviewer(question=, qa_history=, plan=)`` runs only for a valid plan and gets
    qa_history as the retained (original_index, QATurn) pairs, matching plan context_refs.
    """

    def __init__(self, llm: Callable, *, registry: EntityRegistry | None = None,
                 settings: ParaphraseSettings | None = None,
                 semantic_reviewer: Callable | None = None,
                 provider_errors: tuple[type[Exception], ...] = DEFAULT_PROVIDER_ERRORS,
                 semantic: SemanticLayer | None = None):
        _check_callable(llm, "llm")
        if semantic_reviewer is not None:
            _check_callable(semantic_reviewer, "semantic_reviewer")
        self._provider_errors = _check_provider_errors(provider_errors)
        self._llm = llm
        self._reviewer = semantic_reviewer
        self._settings = settings if settings is not None else load_paraphrase_settings()
        if semantic is not None:
            if registry is not None and semantic.entities is not registry:
                raise ValueError("registry and semantic disagree: semantic.entities must be "
                                 "the given registry")
        elif registry is not None:
            semantic = SemanticLayer.load(registry=registry)
        else:
            semantic = default_layer()
        self._semantic = semantic
        self._registry = semantic.entities

    def paraphrase(self, question: str, qa_history=None, *,
                   feedback: Sequence[str] | None = None) -> ParaphraseResult:
        """Plan ``question``; ``feedback`` lists a previous attempt's problems to repair."""
        _check_text(question, "question", self._settings.max_input_chars)
        history = prepare_history(qa_history, self._settings)  # raises before any LLM call
        if feedback is not None and (not isinstance(feedback, (list, tuple)) or not all(
                isinstance(problem, str) for problem in feedback)):
            raise ValueError("feedback must be a list or tuple of strings")
        prompt = build_paraphrase_prompt(question, history, settings=self._settings,
                                         feedback=feedback, semantic=self._semantic)
        try:
            raw = self._llm(prompt)
        except self._provider_errors as error:
            return _unavailable("llm_unavailable", error, "LLM", "not_run")
        result = validate_plan(raw, question, qa_history, registry=self._registry,
                               settings=self._settings, semantic=self._semantic)
        if result.status != "valid" or self._reviewer is None:
            return result
        return self._review(question, history, result)

    def accepted_context(self, question: str, qa_history, plan: QueryPlan) -> AcceptedContext | None:
        """The context the validator accepts for ``plan`` (spec S6), with this paraphraser's own
        registry, settings and layer; None unless ``plan`` validates. No LLM or reviewer call."""
        return accepted_context(plan, question, qa_history, registry=self._registry,
                                settings=self._settings, semantic=self._semantic)

    def _review(self, question: str, history: list[tuple[int, QATurn]],
                result: ParaphraseResult):
        """Call the reviewer with (original_index, QATurn) pairs, the indexes context_refs use."""
        try:
            # A deep copy, so reviewer mutation can never reach the plan used for retrieval.
            raw = self._reviewer(question=question, qa_history=history,
                                 plan=result.plan.model_copy(deep=True))
        except self._provider_errors as error:
            return _unavailable("semantic_reviewer_unavailable", error, "semantic reviewer",
                                "unknown")
        try:
            if isinstance(raw, BaseModel):
                raw = raw.model_dump()
            review = SemanticReview.model_validate(raw, strict=True)
        except ValidationError:
            review = None
        if review is None or review.status == "unknown":
            reason = ("semantic review result was malformed" if review is None
                      else "semantic reviewer could not decide")
            return ParaphraseResult(status="needs_clarification", plan=None,
                                    semantic_status="unknown",
                                    issues=[_issue("semantic_review_unknown", reason)])
        if review.status == "failed":
            return ParaphraseResult(status="invalid", plan=None, semantic_status="failed",
                                    issues=[_issue("semantic_review_failed", review.reason)])
        return result.model_copy(update={"semantic_status": "passed"})


def structured_llm_adapter(client) -> Callable[[str], object]:
    """Adapt a LangChain-style chat model to the ``llm(prompt)`` callable.

    Calls ``client.with_structured_output(QueryPlan, include_raw=True)`` once, here; nothing
    from langchain is imported. Each call returns ``parsed`` only when ``parsing_error`` is
    None and ``parsed`` is set; otherwise it returns None, which validate_plan reports as
    ``invalid`` (unsupported_output). The raw model text is never returned. The parsed
    model is still re-validated by validate_plan. Provider strict-mode compatibility of the
    QueryPlan schema is NOT verified against any live provider; only that
    QueryPlan.model_json_schema() builds is tested.
    """
    binder = getattr(client, "with_structured_output", None)
    if not callable(binder):
        raise TypeError("client must provide with_structured_output")
    structured = binder(QueryPlan, include_raw=True)

    def invoke(prompt):
        response = structured.invoke(prompt)
        if not isinstance(response, Mapping) or response.get("parsing_error") is not None:
            return None
        return response.get("parsed")
    return invoke
