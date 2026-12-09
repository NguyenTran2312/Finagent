"""Policies over the orchestrator's legal actions, and the O1 observation (spec §4.3, §5.5, §9.2).

A policy only chooses among the legal actions Python computed (``orchestrator.legal_actions``). The Fixed policy
is the deterministic Python default of §9.2. The Dynamic policy (``LlmPolicy``) asks the injected LLM to choose,
showing it the O1 observation only, and validates every reply in Python. The observation exposes exactly the §4.3
fields, built from shared components; it never carries values, row labels, candidates, raw text, gate messages,
code or claims.

Only ``LlmPolicy.choose`` makes LLM calls (decision calls, through the LLM it is given). Nothing here changes any
state of the run: the agent (``src.agent.adaptive``) logs, spends and executes the choice.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, get_args, get_type_hints, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from src.agent.authorization import EffectiveContext
from src.agent.evidence import Classification, InvalidCheck
from src.agent.gather import Key
from src.agent.guard import Element
from src.agent.llm import LlmMalformedOutput, StructuredLlm
from src.agent.metrics import MetricMapping
from src.agent.orchestrator import (
    ACTIONS,
    Budget,
    _canonical,
    _count,
    _flag,
    _fork,
    check_key,
    check_legal,
    check_targets,
)
from src.agent.solver import Execution
from src.agent.types import DataNeed, LeafLog, Scope
from src.calculation.metric_tree import MetricTree
from src.extraction.templates import TickerTemplates
from src.query_paraphrase import QueryPlan

# §9.2: Fixed takes the first legal action in this order. It never replans; refuse is always last.
PREFERENCE = MappingProxyType({
    "F0": ("repair_plan", "refuse"),
    "F1": ("refuse",),
    "F2": ("locate", "solve", "refuse"),
    "F3": ("gather", "repair", "refuse"),
    "F4": ("repair", "refuse"),
    "F5": ("refuse",),
    "F6": ("repair", "refuse"),
})
PLAN_STATUSES = ("active", "superseded", "rejected")
# An attempt's outcome: no parsed draft, a draft blocked before execution (unknown node ids), or the kind of
# its execution (``solver.Execution``).
ATTEMPT_OUTCOMES = ("malformed", "blocked", "data_failure", "failure", "no_claim", "gates_failed", "passed")
# Need metadata is written by the solver, which sees fact values in its prompt, so a node id, ticker, year, scope or
# helper can carry a value. O1 shows such a field only when a registry recognizes it, else this fixed marker.
UNRECOGNIZED = "<unrecognized>"
_SCOPES = get_args(Scope)
_HELPERS = get_args(get_type_hints(DataNeed)["helper"])
_CHECKS = get_args(InvalidCheck)


@dataclass(frozen=True)
class Choice:
    """A policy's choice: an action and, for ``locate`` only, its non-empty target subset.

    ``reasks``: the re-asks (§5.5) the decider needed before this valid reply, so the decision took
    ``1 + reasks`` decision calls and its first reply was valid exactly when ``reasks`` is 0 (P6 ``valid``).
    Always 0 for a Python decider."""

    action: str
    targets: tuple[Key, ...] | None = None
    reasks: int = 0

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {self.action!r}")
        check_targets(self.action, self.targets)
        _count(self.reasks, "reasks")


class OrchestratorInvalid(Exception):
    """§5.5: the decider's output stayed invalid after its last re-ask. ``calls`` is the number of decision calls
    it made at the fork (the first reply and every re-ask). The agent logs the fork, ends the run with
    ``refuse(orchestrator_invalid)`` and never substitutes the default action."""

    def __init__(self, calls: int):
        if _count(calls, "calls") < 1:
            raise ValueError("an invalid output needs at least one decision call")
        super().__init__(f"invalid orchestrator output after {calls} decision call(s)")
        self.calls = calls


@runtime_checkable
class Policy(Protocol):
    """``choose`` returns a legal ``Choice`` or raises ``OrchestratorInvalid``; it never substitutes a default.

    An ``llm`` decider also exposes ``calls: int``, its running count of decision calls, incremented when each call
    starts (a call that fails, e.g. with ``LlmUnavailable``, included). The agent reads it around every ``choose``,
    so calls and re-asks made before an exception propagates stay accounted (P7). A returned ``Choice`` must agree
    with it (``1 + reasks`` calls), as must ``OrchestratorInvalid.calls``. A provider failure propagates unchanged;
    it is never reported as ``OrchestratorInvalid``."""

    decider: str

    def choose(self, fork: str, legal: tuple[str, ...], observation: dict, eligible: tuple[Key, ...]) -> Choice: ...


def default_choice(fork: str, legal: tuple[str, ...], eligible: tuple[Key, ...]) -> Choice:
    """The first legal action of ``PREFERENCE[fork]``; ``locate`` takes every eligible target, in order."""
    preference = PREFERENCE[_fork(fork)]
    legal = check_legal(legal)
    action = next(a for a in preference if a in legal)  # refuse is in both
    return Choice(action, tuple(eligible) if action == "locate" else None)


class FixedPolicy:
    """§9.2: the Python default policy of the Fixed arm. The observation is not consulted."""

    decider = "python_default"

    def choose(self, fork: str, legal: tuple[str, ...], observation: dict, eligible: tuple[Key, ...]) -> Choice:
        return default_choice(fork, legal, eligible)


# --- the Dynamic policy (§5.5, §9.1 E2) ------------------------------------------------------------------------
class OrchestratorDecision(BaseModel):
    """The orchestrator's reply. Strict fields: a lax ``int`` would turn ``True``, ``1.0`` and ``"1"`` into ``1``
    when LangChain validates the tool-call arguments; strict ones raise ``ValidationError``, which ``openai_llm``
    reports as ``LlmMalformedOutput`` (an invalid output). Range, duplicate, targets-only-for-``locate`` and
    legality checks are ``LlmPolicy``'s; strictness replaces none of them."""

    model_config = ConfigDict(extra="forbid")

    action: StrictStr
    targets: list[StrictInt] = Field(default_factory=list)


_INSTRUCTIONS = """\
You are the orchestrator of a financial question-answering agent. The agent stopped at a decision point (a fork)
and computed the actions that are legal there. Choose exactly one of them.

Actions:
- repair_plan: ask the planner for a corrected plan, with the validator's feedback.
- replan: ask the planner for a new plan, with feedback built from the observation.
- gather: retrieve the evidence the latest attempt declared and the cache lacks, then re-run its calculation.
- locate: run the cell locator on some of the locator targets.
- solve: write the first calculation of the active plan.
- repair: write a new calculation for the active plan.
- refuse: end the run without an answer; the agent states the reason.

Reply with `action`, one of the legal actions spelled exactly as listed. For `locate` only, also reply with
`targets`: a non-empty list of distinct `index` values of the observation's locator targets. For every other
action, `targets` is empty. The observation below is the agent's state at this fork."""

# §5.5: the Python-built notice of a re-ask. It names the problem class only and never echoes the reply.
_NOTICES = MappingProxyType({
    "malformed": "Your previous reply could not be parsed as a decision.",
    "illegal": "Your previous reply chose an action that is not one of the legal actions.",
    "no_targets": "Your previous reply chose locate without targets.",
    "bad_targets": "Your previous reply gave target indices that are repeated or not in the locator targets.",
    "extra_targets": "Your previous reply gave targets for an action other than locate.",
})


def decision_prompt(observation: dict, notice: str | None) -> str:
    """The fixed instructions, the legal actions, then ``render(observation)`` between the lines
    ``<observation>`` and ``</observation>`` (P12), then the notice when re-asking."""
    if notice is not None and type(notice) is not str:
        raise TypeError("notice must be a str or None")
    legal = ", ".join(observation["legal"])
    prompt = f"{_INSTRUCTIONS}\n\nLegal actions: {legal}\n\n<observation>\n{render(observation)}\n</observation>"
    return prompt if notice is None else f"{prompt}\n\n{notice}"


def _notice(problem: str) -> str:
    return f"{_NOTICES[problem]} Reply again with exactly one of the legal actions."


class LlmPolicy:
    """§9.1 E2: the LLM chooses among the legal actions at a fork; Python validates the reply (§5.5).

    A reply is valid only if ``action`` is exactly one of ``legal``, and ``targets`` is non-empty, duplicate-free
    and in range of the eligible targets for ``locate``, empty otherwise. ``LlmMalformedOutput`` (or a reply that
    is not an ``OrchestratorDecision``) is an invalid output. An invalid output is re-asked with a Python-built
    notice, at most ``max_reasks`` times; then ``OrchestratorInvalid(1 + max_reasks)`` is raised, which the agent
    turns into ``refuse(orchestrator_invalid)``. The default action is never substituted.

    ``calls`` counts every decision call, incremented before the call starts, so a failed call counts. A provider
    failure (``LlmUnavailable`` other than ``LlmMalformedOutput``) and any unexpected exception propagate
    unchanged. A returned ``Choice`` carries ``reasks``, the re-asks this decision needed (``1 + reasks`` calls).
    """

    decider = "llm"

    def __init__(self, llm: StructuredLlm, max_reasks: int):
        if not callable(llm):
            raise TypeError("llm must be a structured LLM callable")
        if _count(max_reasks, "max_reasks") > 1:
            raise ValueError(f"max_reasks must be 0 or 1 (§5.5), got {max_reasks}")
        self._llm = llm
        self._max_reasks = max_reasks
        self.calls = 0

    def choose(self, fork: str, legal: tuple[str, ...], observation: dict, eligible: tuple[Key, ...]) -> Choice:
        _check_question(fork, legal, observation, eligible)
        notice = None
        for reasks in range(self._max_reasks + 1):
            prompt = decision_prompt(observation, notice)
            self.calls += 1
            try:
                reply = self._llm(prompt, OrchestratorDecision)
            except LlmMalformedOutput:
                problem, choice = "malformed", None
            else:
                problem, choice = _validate(reply, legal, eligible)
            if problem is None:
                return Choice(choice.action, choice.targets, reasks)
            notice = _notice(problem)
        raise OrchestratorInvalid(self._max_reasks + 1)


def _check_question(fork: str, legal: tuple[str, ...], observation: dict, eligible: tuple[Key, ...]) -> None:
    """The fork is one the agent consults a policy at, and the observation shows the same fork, legal actions and
    (when ``locate`` is legal) the eligible targets in the same order, so a target index names ``eligible[i]``."""
    _fork(fork)
    if len(check_legal(legal)) < 2:
        raise ValueError("a policy is consulted only at a fork with two or more legal actions (§5.1)")
    if type(eligible) is not tuple:
        raise TypeError("eligible must be a tuple of keys")
    if len(set(map(check_key, eligible))) != len(eligible):
        raise ValueError("eligible targets must be distinct")
    if not isinstance(observation, dict) or observation.get("fork") != fork \
            or observation.get("legal") != list(legal):
        raise ValueError("the observation must show this fork and its legal actions")
    if "locate" in legal:
        shown = [(t["leaf"], t["ticker"], t["year"], t["scope"]) for t in observation["locator"]["targets"]]
        if not eligible or shown != list(eligible):
            raise ValueError("locate needs the eligible targets, shown in the observation in the same order")


def _validate(reply: object, legal: tuple[str, ...], eligible: tuple[Key, ...]) -> tuple[str | None, Choice | None]:
    """``(None, choice)`` for a valid reply, else ``(problem, None)``. Nothing is coerced."""
    if not isinstance(reply, OrchestratorDecision):
        return "malformed", None
    if reply.action not in legal:
        return "illegal", None
    if reply.action != "locate":
        return ("extra_targets", None) if reply.targets else (None, Choice(reply.action))
    if not reply.targets:
        return "no_targets", None
    indices = reply.targets
    if len(set(indices)) != len(indices) or not all(0 <= i < len(eligible) for i in indices):
        return "bad_targets", None
    return None, Choice("locate", tuple(eligible[i] for i in sorted(indices)))  # canonical order (§5.1)


# --- observation (O1, §4.3)-----------------------------------------------------------------------------------
@dataclass(frozen=True)
class PlanView:
    """A plan version as O1 shows it: its status, the reason it was superseded or rejected, ``no_progress``."""

    status: str
    reason: str | None
    no_progress: bool

    def __post_init__(self) -> None:
        if self.status not in PLAN_STATUSES:
            raise ValueError(f"status must be one of {PLAN_STATUSES}, got {self.status!r}")
        if self.reason is not None and type(self.reason) is not str:
            raise TypeError("reason must be a str or None")
        _flag(self.no_progress, "no_progress")


@dataclass(frozen=True)
class AttemptView:
    """An attempt of the active plan as O1 shows it. ``execution`` is its latest execution (None when the draft
    was malformed or blocked); ``classification`` its §4.2 classification, when one was made."""

    number: int
    outcome: str
    execution: Execution | None
    classification: Classification | None
    repeated: bool

    def __post_init__(self) -> None:
        if _count(self.number, "number") < 1:
            raise ValueError("attempt numbers start at 1")
        if self.outcome not in ATTEMPT_OUTCOMES:
            raise ValueError(f"outcome must be one of {ATTEMPT_OUTCOMES}, got {self.outcome!r}")
        if self.outcome in ("malformed", "blocked"):
            if self.execution is not None:
                raise ValueError(f"a {self.outcome} attempt has no execution")
        elif not isinstance(self.execution, Execution) or self.execution.kind != self.outcome:
            raise ValueError(f"outcome {self.outcome!r} must be its execution's kind")
        if self.classification is not None and not isinstance(self.classification, Classification):
            raise TypeError("classification must be an evidence.Classification")
        _flag(self.repeated, "repeated")


def observation(*, question: str, plans: Sequence[PlanView], plan: QueryPlan | None,
                mappings: Sequence[MetricMapping], named_metrics: frozenset[str],
                unmet: Sequence[tuple[str | None, LeafLog]], targets: Sequence[tuple[Key, int]], remaining: int,
                attempts: Sequence[AttemptView], g1_dropped: Sequence[Element], fork: str,
                legal: tuple[str, ...], budget: Budget, tree: MetricTree, templates: TickerTemplates,
                authorized: frozenset[Key], context: EffectiveContext) -> dict:
    """The O1 observation (§4.3) as a JSON-able dict with exactly its fields.

    ``plans``: every plan version in order, at most one active. ``plan``: the active plan (None when there is
    none, e.g. at F0), with its ``mappings``. ``unmet``: ``(subquery id or None, log)`` for each unsatisfiable
    need's non-Found log. ``targets``: the eligible locator targets in canonical order, each with its invocation
    count; ``remaining``: the remaining cap. ``attempts``: the active plan's attempts. Only identifiers, codes,
    counts and flags are read from the inputs: never a value, row label, candidate, raw text, gate message, code
    or claim.

    Need identifiers (the attempts' invalid, ungathered and unauthorized needs, ``named_metrics``,
    ``metrics_used`` and the unmet logs' leaf, ticker, year and scope) are projected through the registries: a node
    the ``tree`` knows, a ticker in ``templates`` (normalized as the registry normalizes it), a year of an
    ``authorized`` key or stated in ``context`` (its years and intervals), a schema scope or helper. Anything else
    is ``UNRECOGNIZED``. The inputs themselves are not changed.
    """
    if type(question) is not str:
        raise TypeError("question must be a str")
    plans = [_plan_view(p) for p in plans]
    if [p["status"] for p in plans].count("active") != (plan is not None):
        raise ValueError("plans must list exactly one active version when an active plan is given, else none")
    if not isinstance(budget, Budget):
        raise TypeError(f"budget must be a Budget, got {type(budget).__name__}")
    if not isinstance(tree, MetricTree) or not isinstance(templates, TickerTemplates) \
            or not isinstance(context, EffectiveContext):
        raise TypeError("observation needs the MetricTree, the TickerTemplates and the EffectiveContext")
    if type(authorized) is not frozenset:
        raise TypeError("authorized must be a frozenset of keys")
    for key in authorized:
        check_key(key)
    targets = [(check_key(key), _count(n, "invocations")) for key, n in targets]
    if any(n < 1 for _, n in targets) or len({key for key, _ in targets}) != len(targets):
        raise ValueError("locator targets must be distinct, each with at least one invocation")
    known = _Recognized(tree, templates, frozenset(k[2] for k in authorized) | context.years, context.intervals)
    names = sorted(known.node(n) for n in named_metrics)
    return {
        "question": question,
        "plans": [{"version": i, **p} for i, p in enumerate(plans)],
        "subqueries": _subqueries(plan, mappings),
        "unmet": [_unmet(subquery, log, known) for subquery, log in unmet],
        "locator": {"targets": [{"index": i, **_key(key), "invocations": n} for i, (key, n) in enumerate(targets)],
                    "demand": sum(n for _, n in targets), "remaining": _count(remaining, "remaining")},
        "attempts": [_attempt(a, names, known) for a in attempts],
        "g1_dropped": [dict(zip(("node", "ticker", "year", "scope"), check_key(el))) for el in g1_dropped],
        "fork": _fork(fork),
        "legal": list(check_legal(legal)),
        "budgets": {"used": budget.used(), "left": budget.left()},
    }


def render(observation: dict) -> str:
    """Canonical JSON (P12): sorted keys, ``ensure_ascii=False``, compact separators."""
    return _canonical(observation)


def digest(observation: dict) -> str:
    """SHA-256 of ``render(observation)``, logged with each decision (P6)."""
    return hashlib.sha256(render(observation).encode("utf-8")).hexdigest()


def _plan_view(view: PlanView) -> dict[str, object]:
    if not isinstance(view, PlanView):
        raise TypeError("plans must be PlanView entries")
    return {"status": view.status, "reason": view.reason, "no_progress": view.no_progress}


def _subqueries(plan: QueryPlan | None, mappings: Sequence[MetricMapping]) -> list[dict[str, object]]:
    if plan is None:
        if mappings:
            raise ValueError("mappings need their plan")
        return []
    if not isinstance(plan, QueryPlan):
        raise TypeError(f"plan must be a QueryPlan, got {type(plan).__name__}")
    ids = [sub.id for sub in plan.subqueries]
    by_id: dict[str, MetricMapping] = {}
    for mapping in mappings:
        if mapping.subquery_id not in ids or mapping.subquery_id in by_id:
            raise ValueError(f"mapping for an unknown or repeated subquery: {mapping.subquery_id!r}")
        by_id[mapping.subquery_id] = mapping
    return [{"id": sub.id, "ticker": sub.ticker, "year": sub.year, "scope": sub.scope, "period": sub.period,
             "node": by_id[sub.id].node_id if sub.id in by_id else None,
             "how": by_id[sub.id].how if sub.id in by_id else None} for sub in plan.subqueries]


def _unmet(subquery: str | None, log: LeafLog, known: _Recognized) -> dict[str, object]:
    if not isinstance(log, LeafLog):
        raise TypeError("unmet entries must carry a LeafLog")
    return {"subquery": subquery, "leaf": known.node(log.leaf_id), "ticker": known.ticker(log.ticker),
            "year": known.year(log.year), "scope": known.scope(log.scope), "outcome": log.outcome,
            "reason": log.reason, "warnings": list(log.warnings), "tool": log.tool}


def _key(key: Key) -> dict[str, object]:
    return dict(zip(("leaf", "ticker", "year", "scope"), key))


@dataclass(frozen=True)
class _Recognized:
    """The registries O1 projects need identifiers against (see ``observation``)."""

    tree: MetricTree
    templates: TickerTemplates
    years: frozenset[int]
    intervals: tuple[tuple[int, int], ...]

    def node(self, node_id: object) -> object:
        if type(node_id) is not str:
            return UNRECOGNIZED
        try:
            self.tree.kind(node_id)
        except KeyError:
            return UNRECOGNIZED
        return node_id

    def ticker(self, ticker: object) -> object:
        return ticker.strip().upper() if type(ticker) is str and ticker in self.templates else UNRECOGNIZED

    def year(self, year: object) -> object:
        recognized = type(year) is int and (year in self.years or any(a <= year <= b for a, b in self.intervals))
        return year if recognized else UNRECOGNIZED

    def scope(self, scope: object) -> object:
        return scope if scope is None or (type(scope) is str and scope in _SCOPES) else UNRECOGNIZED

    def helper(self, helper: object) -> object:
        return helper if type(helper) is str and helper in _HELPERS else UNRECOGNIZED


def _need(need: DataNeed, known: _Recognized) -> dict[str, object]:
    if not isinstance(need, DataNeed):
        raise TypeError("needs must be DataNeed entries")
    return {"node": known.node(need.node_id), "ticker": known.ticker(need.ticker), "year": known.year(need.year),
            "scope": known.scope(need.scope), "helper": known.helper(need.helper)}


def _invalid(need: DataNeed, check: object, known: _Recognized) -> dict[str, object]:
    if type(check) is not str or check not in _CHECKS:
        raise ValueError(f"an invalid need's check must be one of {_CHECKS}, got {check!r}")
    return {**_need(need, known), "check": check}


def _attempt(attempt: AttemptView, named_metrics: list[object], known: _Recognized) -> dict[str, object]:
    if not isinstance(attempt, AttemptView):
        raise TypeError("attempts must be AttemptView entries")
    execution, classification = attempt.execution, attempt.classification
    return {
        "number": attempt.number,
        "outcome": attempt.outcome,
        "gate_codes": list(execution.gate_codes) if execution else [],
        "named_metrics": named_metrics,
        "metrics_used": sorted(known.node(m) for m in execution.metrics_used) if execution else [],
        "invalid": [_invalid(n, check, known) for n, check in classification.invalid] if classification else [],
        "ungathered": [_need(n, known) for n in classification.ungathered] if classification else [],
        "unauthorized": [_need(n, known) for n in classification.unauthorized] if classification else [],
        "repeated": attempt.repeated,
    }
