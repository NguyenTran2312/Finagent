"""The adaptive arms' agent: shared stages driven through forks F0-F6 by a policy (spec §4-§9, plan Task 11).

Python computes every fork, legal action, budget, authorization and refusal code (``orchestrator``,
``authorization``, ``evidence``, ``guard``); the policy only chooses among the legal actions at a fork with two
or more of them (§5.1). The Fixed policy (``policy.FixedPolicy``) and the Dynamic policy share this controller.

Termination at run time does not rest on the abstract proof alone (§8.2): every action spends through
``Budget.spend`` at the fork where it is taken, a same-draft re-run needs newly activated keys or a spent
``Q_g``, ``locate`` is taken once per plan version, and the number of decisions is checked against
``fork_bound``. Advanced and legacy ``agentic_rag`` never use this module.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

from config.settings import OrchestratorConfig
from src.agent.agent import ReasoningAgent, _missing_fields, _refuse, _unmapped_lines
from src.agent.answer import leaf_detail, need_detail
from src.agent.authorization import EffectiveContext, authorized_keys, dropped_inherited, effective_context, obligations
from src.agent.evidence import Classification, classify, need_validity, satisfiable
from src.agent.gather import Gatherer, Key
from src.agent.guard import baseline, g1_applies, g1_dropped
from src.agent.llm import LlmUnavailable
from src.agent.metrics import MetricMapping, map_metrics
from src.agent.orchestrator import (
    FIRST_ATTEMPT,
    REFUSALS,
    Budget,
    Decision,
    code_key,
    fork_bound,
    legal_actions,
    locate_open,
    plan_fingerprint,
)
from src.agent.policy import AttemptView, Choice, OrchestratorInvalid, PlanView, Policy, digest, observation
from src.agent.present import gather_data, metrics_data, plan_data, solve_data
from src.agent.solver import (
    MALFORMED_DRAFT,
    Attempt,
    Execution,
    build_context,
    data_failure_fields,
    declared_needs,
    draft_solution,
    execute,
    precheck,
)
from src.agent.types import AgentRun, DataNeed, LeafLog
from src.calculation import Answer, FactSource
from src.calculation.facts import FactSet
from src.calculation.helpers import ExecutionContext
from src.extraction.llm_fallback import LlmCellLocator, PointerAnswer
from src.query_paraphrase.schemas import QueryPlan
from src.query_paraphrase.validator import AcceptedContext

_NO_CONTEXT = EffectiveContext(frozenset(), frozenset(), (), frozenset(), frozenset(), frozenset())


class _Replanned(Exception):
    """An accepted replan: the run continues with ``version`` (internal control flow only)."""

    def __init__(self, version: _Version):
        super().__init__("replanned")
        self.version = version


@dataclasses.dataclass
class _Version:
    """One accepted plan version: its plan, mappings, ``C``, ``A`` and its own active keys and attempts."""

    index: int
    plan: QueryPlan
    mappings: tuple[MetricMapping, ...]
    context: EffectiveContext
    authorized: frozenset[Key]
    fingerprint: str
    after_replan: bool
    execution: ExecutionContext
    unmapped: list[str]
    active: set[Key] = dataclasses.field(default_factory=set)
    located: bool = False
    raw: list[Attempt] = dataclasses.field(default_factory=list)
    views: list[AttemptView] = dataclasses.field(default_factory=list)

    def needs(self) -> list[DataNeed]:
        nodes = {m.subquery_id: m.node_id for m in self.mappings}
        return [DataNeed(nodes[sq.id], sq.ticker, sq.year, sq.scope) for sq in self.plan.subqueries]

    def lines(self) -> list[tuple[str | None, str]]:
        nodes = {m.subquery_id: m.node_id for m in self.mappings}
        return [(nodes[sq.id], sq.question) for sq in self.plan.subqueries]

    def view(self, attempt: AttemptView) -> None:
        """The latest execution of each attempt number (a same-draft re-run replaces its attempt's view)."""
        if self.views and self.views[-1].number == attempt.number:
            self.views[-1] = attempt
        else:
            self.views.append(attempt)


@dataclasses.dataclass
class _State:
    """One question's run: budgets, decisions, plan versions and the question-scoped cache."""

    question: str
    qa_history: object
    emit: Callable
    budget: Budget
    bound: int
    start: int | None
    gatherer: Gatherer | None = None
    decisions: list[Decision] = dataclasses.field(default_factory=list)
    records: list[dict] = dataclasses.field(default_factory=list)
    plans: list[PlanView] = dataclasses.field(default_factory=list)
    fingerprints: set[str] = dataclasses.field(default_factory=set)
    declared: list[tuple[DataNeed, ...]] = dataclasses.field(default_factory=list)  # per attempt number
    seen: set[tuple] = dataclasses.field(default_factory=set)
    calls: int = 0  # decision calls of an ``llm`` decider, re-asks included
    reasks: int = 0  # §5.5 re-asks across the run's forks
    boundary: int | None = None
    obligations: object = None

    def record(self) -> dict[str, object]:
        return {"decisions": [d.to_record() for d in self.decisions], "plans": [dict(r) for r in self.records],
                "used": self.budget.used(), "reasks": self.reasks, "initial_retrieval_calls": self.boundary}


@dataclasses.dataclass(frozen=True)
class _Fork:
    """What a fork shows and how it refuses: its O1 unmet entries, G1 elements and refusal details."""

    fork: str
    failure_observed: bool
    details: Sequence[str]
    gather_needs: bool = False
    unmet: Sequence[tuple[str | None, LeafLog]] = ()
    g1: Sequence[tuple] = ()


class AdaptiveAgent(ReasoningAgent):
    def __init__(self, paraphraser, tree, templates, extractor_factory, llm, config, orchestrator: OrchestratorConfig,
                 *, semantic, policy: Policy, retrieval_calls: Callable[[], int] | None = None):
        if not isinstance(orchestrator, OrchestratorConfig):
            raise TypeError(f"orchestrator must be an OrchestratorConfig, got {type(orchestrator).__name__}")
        if not isinstance(policy, Policy):
            raise TypeError(f"policy must implement Policy, got {type(policy).__name__}")
        if policy.decider != orchestrator.policy:
            raise ValueError(f"policy decider {policy.decider!r} does not match the orchestrator's "
                             f"{orchestrator.policy!r}")
        if policy.decider == "llm" and type(getattr(policy, "calls", None)) is not int:
            raise TypeError("an llm policy must expose its decision-call counter `calls` (an int)")
        if retrieval_calls is not None and not callable(retrieval_calls):
            raise TypeError("retrieval_calls must be a callable or None")
        super().__init__(paraphraser, tree, templates, extractor_factory, llm, config, semantic=semantic)
        self._orchestrator = orchestrator
        self._policy = policy
        self._retrieval_calls = retrieval_calls
        self._orchestration: dict | None = None
        self._locator_calls: int | None = None

    @property
    def locator_calls(self) -> int | None:
        """Locator invocations of the latest ``run`` (``CappedLocator.calls``, the authoritative counter, never
        ``LeafLog.tool``), invocations that made no provider call included. Reset to 0 when a run starts and set
        on every exit path, a propagated exception included, so a runner can read it after ``run`` returns or
        raises. None before the first run."""
        return self._locator_calls

    @property
    def orchestration(self) -> dict | None:
        """The P7 orchestration record of the latest ``run``: the question snapshot ``AgentRun.orchestration``
        carries, set when the controller's question state ends in every terminal state, a propagated exception
        included, so a runner can read it after ``run`` raises. Reset to None when a run starts; None before the
        first run and when a run raised before the question state existed (nothing is substituted)."""
        return self._orchestration

    def run(self, question, qa_history=(), on_event=None) -> AgentRun:
        """``ReasoningAgent.run`` with the P7 orchestration record (runs are sequential, as for ``llm.calls``)."""
        self._orchestration = None
        self._locator_calls = 0
        result = super().run(question, qa_history, on_event)
        return dataclasses.replace(result, orchestration=self._orchestration)

    # --- the run ----------------------------------------------------------------------------------------------
    def _answer(self, question: str, qa_history, emit,
                evidence: list[LeafLog]) -> tuple[Answer, tuple[FactSource, ...]]:
        s = _State(question, qa_history, emit, Budget.initial(self._config, self._orchestrator),
                   fork_bound(self._config, self._orchestrator),
                   self._retrieval_calls() if self._retrieval_calls is not None else None)
        try:
            version = self._first_version(s)
            while True:
                try:
                    return self._run_version(s, version)
                except _Replanned as replanned:
                    version = replanned.version
        finally:  # every terminal state (§5.1 snapshot lifetime), unexpected exceptions included
            if s.gatherer is not None:
                s.gatherer.discard_deferred()
                evidence[:] = s.gatherer.log
                if self._config.locator_enabled:  # remaining = cap − CappedLocator.calls; no locator: none
                    self._locator_calls = self._config.max_locator_calls - s.gatherer.locator_remaining()
            self._orchestration = s.record()

    def _first_version(self, s: _State) -> _Version:
        """F0, then the legacy terminal checks; the first validated plan fixes ``C_q⁰`` and the obligations."""
        result = self._paraphraser.paraphrase(s.question, s.qa_history)
        while result.status == "invalid":
            messages = [issue.message for issue in result.issues]
            self._choose(s, None, _Fork("F0", True, messages))  # refuse raises; repair_plan is spent
            feedback = [f"{issue.subquery_id}: {issue.message}" if issue.subquery_id else issue.message
                        for issue in result.issues]
            result = self._paraphraser.paraphrase(s.question, s.qa_history, feedback=feedback)
        messages = [issue.message for issue in result.issues]
        if result.status == "unavailable":
            raise _refuse("llm_unavailable", messages, status="error")
        if result.status == "needs_clarification":
            raise _refuse("clarify", messages, status="clarify")
        if result.status != "valid" or result.plan is None:
            raise _refuse("plan_invalid", messages)
        plan = result.plan
        s.emit("plan", plan_data(plan))
        missing = [line for sq in plan.subqueries for line in _missing_fields(sq, self._semantic)]
        if missing:
            raise _refuse("plan_invalid", missing)
        first = self._accepted(s, plan)
        scope = self._config.default_scope
        s.obligations = obligations(effective_context(s.question, first, scope), first)
        mappings = self._map(s, plan)
        return self._version(s, plan, mappings, first, plan_fingerprint(plan), after_replan=False)

    def _run_version(self, s: _State, v: _Version) -> tuple[Answer, tuple[FactSource, ...]]:
        if v.unmapped:
            self._choose(s, v, _Fork("F1", True, v.unmapped))  # legal: replan, refuse; neither returns
            raise RuntimeError("F1 offers no action that continues the plan")
        self._initial_gather(s, v)
        attempt_action = FIRST_ATTEMPT
        while True:  # F2 (§5.2): re-evaluated after locate (P11)
            g = s.gatherer
            eligible = self._eligible(s, v)
            demand, remaining = g.demand(eligible), g.locator_remaining()
            unsatisfied = self._unsatisfied(s, v, v.needs())
            if not (demand > remaining or unsatisfied):
                break
            unmet = self._unmet(s, v, unsatisfied)
            choice = self._choose(s, v, _Fork("F2", bool(unsatisfied), [leaf_detail(log) for _, log in unmet],
                                              unmet=unmet), locate=locate_open(demand, remaining, v.located))
            if choice.action != "locate":
                attempt_action = choice.action  # solve, already spent
                break
            v.located = True
            located = g.locate(choice.targets)
            s.emit("gather", gather_data(located))
        if attempt_action == FIRST_ATTEMPT:
            s.budget.spend(FIRST_ATTEMPT)
        while True:  # one SolutionDraft per iteration; its quota is already spent
            outcome = self._attempt(s, v)
            if outcome is not None:
                return outcome

    # --- attempts ---------------------------------------------------------------------------------------------
    def _attempt(self, s: _State, v: _Version) -> tuple[Answer, tuple[FactSource, ...]] | None:
        """One attempt and its same-draft re-runs. Returns the answer at ``finalize``; None after ``repair``."""
        tree, templates, g = self._semantic.tree, self._templates, s.gatherer
        number = len(s.declared) + 1
        draft = draft_solution(s.question, v.plan, v.mappings, tree, self._visible(s, v), v.execution, self._llm,
                               v.raw[-1] if v.raw else None)
        s.declared.append(declared_needs(draft) if draft is not None else ())
        if draft is None:  # a reply that does not parse is repaired like a bad draft
            self._settle(s, v, Attempt(number, "", (), (), (MALFORMED_DRAFT,), "repair"),
                         AttemptView(number, "malformed", None, None, False))
            self._choose(s, v, _Fork("F4", True, (MALFORMED_DRAFT,)))
            return None
        needs = declared_needs(draft)
        claimed, claim_problems, blocking = precheck(draft, tree)
        if blocking:
            repeated = self._executed(s, v, draft)
            self._settle(s, v, Attempt(number, draft.code, needs, (), blocking, "repair"),
                         AttemptView(number, "blocked", None, None, repeated))
            self._choose(s, v, _Fork("F4", True, blocking))
            return None
        gathered: tuple[LeafLog, ...] = ()
        while True:  # executions of this draft: the first, then re-runs after activation or gather (no Q_s)
            repeated = self._executed(s, v, draft)  # this execution's own identity: the active keys changed
            visible = self._visible(s, v)
            run = execute(draft, claimed, claim_problems, tree, visible, v.execution)
            if run.kind != "data_failure":
                passed = run.kind == "passed"
                self._settle(s, v, Attempt(number, draft.code, needs, gathered, run.problems,
                                           "passed" if passed else "repair"),
                             AttemptView(number, run.kind, run, None, repeated))
                if not passed:
                    self._choose(s, v, _Fork("F4", True, run.problems))
                    return None
                dropped = self._g1(s, v, number, run)
                if dropped:
                    scopes = {"consolidated": "hợp nhất", "separate": "riêng"}
                    details = [f"{node} {ticker} {year} ({scopes[scope]})" for node, ticker, year, scope in dropped]
                    self._choose(s, v, _Fork("F6", True, details, g1=dropped))
                    return None
                keys = run.result.trace.facts_used()
                return run.result.answer, tuple(dict.fromkeys(visible.get(key).source for key in keys))
            failed, problems, ungathered = data_failure_fields(needs, g, claim_problems)
            raw = Attempt(number, draft.code, needs, gathered, problems, "facts_missing" if failed else "repair",
                          ungathered)
            cls = classify(needs, g, frozenset(v.active), v.authorized, tree, templates, v.execution)
            self._settle(s, v, raw, AttemptView(number, "data_failure", run, cls, repeated))
            before = frozenset(v.active)
            v.active |= cls.activate  # §4.2 step 1: cached keys of authorized needs, no quota
            if cls.rerun:
                if v.active == before:  # a re-run spends nothing, so it must make progress
                    raise RuntimeError("a re-run needs newly activated keys")
                gathered = ()
                continue
            choice = self._choose(s, v, self._data_fork(s, v, cls, raw))
            if choice.action != "gather":
                return None  # repair, already spent
            gathered = self._gather(s, v, cls.ungathered)

    @staticmethod
    def _executed(s: _State, v: _Version, draft) -> bool:
        """§5.4: record this execution's code key and return whether an earlier execution had it (``repeated``)."""
        key = code_key(v.fingerprint, frozenset(v.active), draft)
        repeated = key in s.seen
        s.seen.add(key)
        return repeated

    def _data_fork(self, s: _State, v: _Version, cls: Classification, raw: Attempt) -> _Fork:
        unmet = self._unmet(s, v, (*cls.unmet, *cls.ungathered))
        if cls.fork == "F5":
            details = [leaf_detail(log) for log in cls.unmet_logs]
        elif cls.fork == "F3":
            details = [need_detail(need, self._config.default_scope) for need in cls.ungathered]
        else:
            details = raw.problems
        return _Fork(cls.fork, True, details, gather_needs=bool(cls.ungathered), unmet=unmet)

    def _settle(self, s: _State, v: _Version, raw: Attempt, view: AttemptView) -> None:
        v.raw.append(raw)
        v.view(view)
        s.emit("solve", solve_data(raw), f"Lập trình tính toán — lần {raw.number}")

    def _g1(self, s: _State, v: _Version, number: int, run: Execution) -> tuple:
        """§7.2: at ``finalize``, when G1 applies, the elements of ``B`` the final trace drops."""
        if not g1_applies(number, v.after_replan):
            return ()
        earlier = [need for needs in s.declared[:number - 1] for need in needs]
        b = baseline(earlier, s.obligations, self._config.default_scope)
        return g1_dropped(b, run.result.trace, self._semantic.tree, self._templates, s.obligations)

    # --- evidence ---------------------------------------------------------------------------------------------
    def _initial_gather(self, s: _State, v: _Version) -> None:
        """Initial requests of a version: extract what is absent (deferred locator), activate the keys in ``A``,
        and locate every eligible target when the demand fits the remaining cap (§4.2, §5.1)."""
        if s.gatherer is None:
            config, llm = self._config, self._llm
            locator = (LlmCellLocator(lambda p: llm(p, PointerAnswer), llm_errors=(LlmUnavailable,))
                       if config.locator_enabled else None)
            s.gatherer = Gatherer(self._semantic.tree, self._templates, self._extractor_factory, locator,
                                  config.max_locator_calls, config.default_scope, defer_locator=True)
        g, needs = s.gatherer, v.needs()
        g.gather(needs)
        if v.index == 0 and s.start is not None:  # P13: the first accepted plan's initial gather
            s.boundary = self._retrieval_calls() - s.start
        keys = {k for need in needs for k in g.need_keys(need)}
        v.active |= {k for k in keys if k in v.authorized}
        eligible = self._eligible(s, v)
        if eligible and g.demand(eligible) <= g.locator_remaining():
            g.locate(eligible)  # within the cap: no fork
        s.emit("gather", gather_data([log for log in g.log if (log.leaf_id, log.ticker, log.year, log.scope) in keys]))

    def _gather(self, s: _State, v: _Version, needs: Sequence[DataNeed]) -> tuple[LeafLog, ...]:
        """The ``gather`` action: extract, activate every key of the needs, locate the new targets (§5.3)."""
        g = s.gatherer
        added = [(log.leaf_id, log.ticker, log.year, log.scope) for log in g.gather(needs)]
        for need in needs:
            v.active.update(g.need_keys(need))
        targets = [k for k in self._eligible(s, v) if k in added]
        if targets:
            g.locate(targets)  # under the remaining cap, the rest locator_skipped; no fork
        logs = tuple(g.cached(k) for k in added)
        s.emit("gather", gather_data(logs))
        return logs

    def _eligible(self, s: _State, v: _Version) -> tuple[Key, ...]:
        """Deferred ∩ active ∩ ``A`` with at least one locator document, in canonical order (§5.1)."""
        g = s.gatherer
        if g is None:
            return ()
        return tuple(k for k in g.deferred_keys() if k in v.active and k in v.authorized and g.demand([k]) >= 1)

    def _visible(self, s: _State, v: _Version) -> FactSet:
        """The Found facts of the active keys, in log order (S4)."""
        return s.gatherer.facts_for(k for log in s.gatherer.log
                                    if (k := (log.leaf_id, log.ticker, log.year, log.scope)) in v.active)

    def _unsatisfied(self, s: _State, v: _Version, needs: Sequence[DataNeed]) -> list[DataNeed]:
        facts = s.gatherer.facts_for(sorted(v.active))
        tree, templates = self._semantic.tree, self._templates
        return [n for n in dict.fromkeys(needs) if need_validity(n, tree, templates) is not None
                or not satisfiable(n, facts, tree, templates, v.execution)]

    def _unmet(self, s: _State, v: _Version, needs: Sequence[DataNeed]) -> list[tuple[str | None, LeafLog]]:
        """O1 unmet entries: each need's non-Found logs on active keys, with its subquery id when it is one."""
        subqueries = {need: sq.id for sq, need in zip(v.plan.subqueries, v.needs())}
        entries: dict[LeafLog, str | None] = {}
        for need in needs:
            for log in s.gatherer.failures(need):
                if (log.leaf_id, log.ticker, log.year, log.scope) in v.active and log not in entries:
                    entries[log] = subqueries.get(need)
        return [(sid, log) for log, sid in entries.items()]

    # --- forks ------------------------------------------------------------------------------------------------
    def _choose(self, s: _State, v: _Version | None, fork: _Fork, *, locate: bool = False) -> Choice:
        """Open ``fork``: log the decision and spend its action. ``refuse`` raises; an accepted ``replan`` raises
        ``_Replanned``; a rejected one re-opens the fork with its legal actions recomputed (§5.3)."""
        while True:
            if len(s.decisions) >= s.bound:
                raise RuntimeError(f"fork bound {s.bound} reached: the controller spent no quota")
            legal = legal_actions(fork.fork, s.budget, gather_needs=fork.gather_needs, locate_open=locate,
                                  failure_observed=fork.failure_observed)
            eligible = self._eligible(s, v) if v is not None and fork.fork == "F2" else ()
            obs = self._observe(s, v, fork, legal)
            if len(legal) == 1:
                choice, decider, call, valid = Choice(legal[0]), "python_default", None, True
            else:
                decider = self._policy.decider
                before = self._policy.calls if decider == "llm" else None
                try:
                    choice = self._policy.choose(fork.fork, legal, obs, eligible)
                except OrchestratorInvalid as invalid:  # §5.5: logged, then refused; no default substituted
                    if decider != "llm":
                        raise RuntimeError("only an llm decider makes decision calls") from invalid
                    calls = self._consumed(before)
                    if not invalid.calls == calls == 1 + self._orchestrator.max_reasks:
                        raise RuntimeError(f"an invalid output ends the run after exactly "
                                           f"{1 + self._orchestrator.max_reasks} decision calls, "
                                           f"got {invalid.calls} (counter {calls})") from invalid
                    call = self._decision_calls(s, calls)
                    s.decisions.append(Decision(fork.fork, legal, "refuse", None, decider, False, call,
                                                digest(obs)))
                    raise _refuse("orchestrator_invalid", ()) from None
                except BaseException:  # LlmUnavailable included: propagates unchanged, no decision is logged,
                    if decider == "llm":  # but the decision calls already made (re-asks included) stay counted
                        calls = self._consumed(before)
                        if calls:
                            self._decision_calls(s, calls)
                    raise
                if not isinstance(choice, Choice):
                    raise TypeError(f"the policy must return a Choice, got {type(choice).__name__}")
                if choice.action not in legal:
                    raise ValueError(f"{choice.action!r} is not legal at {fork.fork}: {legal}")
                if choice.action == "locate" and not set(choice.targets) <= set(eligible):
                    raise ValueError(f"locate targets must be eligible: {choice.targets}")
                if choice.reasks > self._orchestrator.max_reasks:
                    raise RuntimeError(f"{choice.reasks} re-asks exceed max_reasks "
                                       f"{self._orchestrator.max_reasks}")
                call = None
                if decider == "llm":
                    calls = self._consumed(before)
                    if calls != 1 + choice.reasks:
                        raise RuntimeError(f"the decider made {calls} decision calls for a reply after "
                                           f"{choice.reasks} re-asks")
                    call = self._decision_calls(s, calls)
                valid = choice.reasks == 0
                if decider != "llm" and not valid:
                    raise RuntimeError("a python_default decider makes no decision call and never re-asks")
            s.decisions.append(Decision(fork.fork, legal, choice.action, choice.targets, decider, valid, call,
                                        digest(obs)))
            s.budget.spend(choice.action)
            if choice.action == "refuse":
                raise _refuse(REFUSALS[fork.fork], fork.details)
            if choice.action != "replan":
                return choice
            accepted = self._replan(s, v, fork.fork, obs)
            if accepted is not None:
                raise _Replanned(accepted)

    def _consumed(self, before: int) -> int:
        """Decision calls the ``llm`` decider started since its counter read ``before`` (one ``choose``), failed
        ones included; at most ``1 + max_reasks`` (§5.5)."""
        after = self._policy.calls
        if type(after) is not int or not 0 <= after - before <= 1 + self._orchestrator.max_reasks:
            raise RuntimeError(f"decision-call counter moved from {before!r} to {after!r} in one decision; "
                               f"at most {1 + self._orchestrator.max_reasks} calls are allowed")
        return after - before

    def _decision_calls(self, s: _State, calls: int) -> int:
        """Account ``calls`` decision calls of one fork (P6, P7): returns the run-level index of the last one,
        the reply the decision rests on. The re-asks are the calls after the first."""
        if self._policy.decider != "llm":
            raise RuntimeError("only an llm decider makes decision calls")
        s.calls += calls
        s.reasks += calls - 1
        return s.calls - 1

    def _observe(self, s: _State, v: _Version | None, fork: _Fork, legal: tuple[str, ...]) -> dict:
        g = s.gatherer
        if g is not None:
            remaining = g.locator_remaining()
        else:
            remaining = self._config.max_locator_calls if self._config.locator_enabled else 0
        targets = [(k, g.demand([k])) for k in self._eligible(s, v)] if v is not None else []
        return observation(
            question=s.question, plans=s.plans, plan=v.plan if v else None, mappings=v.mappings if v else (),
            named_metrics=v.execution.named_metrics if v else frozenset(), unmet=fork.unmet, targets=targets,
            remaining=remaining, attempts=v.views if v else (), g1_dropped=fork.g1, fork=fork.fork, legal=legal,
            budget=s.budget, tree=self._semantic.tree, templates=self._templates,
            authorized=v.authorized if v else frozenset(), context=v.context if v else _NO_CONTEXT)

    # --- plans ------------------------------------------------------------------------------------------------
    def _replan(self, s: _State, v: _Version | None, fork: str, obs: dict) -> _Version | None:
        """§5.3 ``replan``: the accepted version, or None when the candidate is rejected (P9, P10)."""
        result = self._paraphraser.paraphrase(s.question, s.qa_history, feedback=_feedback(obs))
        if result.status == "unavailable":
            raise _refuse("llm_unavailable", [issue.message for issue in result.issues], status="error")
        fingerprint = reason = None
        if result.status == "needs_clarification":
            reason = "clarify"
        elif result.status != "valid" or result.plan is None:
            reason = "invalid"
        else:
            plan = result.plan
            s.emit("plan", plan_data(plan))
            fingerprint = plan_fingerprint(plan)
            if any(_missing_fields(sq, self._semantic) for sq in plan.subqueries):
                reason = "missing_fields"
            else:
                accepted = self._accepted(s, plan)
                if dropped_inherited(s.obligations, plan, accepted):
                    reason = "dropped_inherited"
                elif fingerprint in s.fingerprints:
                    reason = "no_progress"
                else:
                    mappings = self._map(s, plan)
                    if any(m.node_id is None for m in mappings):
                        reason = "unmapped"
            s.fingerprints.add(fingerprint)
        if reason is not None:
            s.records.append({"version": len(s.records), "status": "rejected", "reason": reason,
                              "fingerprint": fingerprint, "execution_equivalent": None})
            s.plans.append(PlanView("rejected", reason, reason == "no_progress"))
            return None
        s.records[v.index].update(status="superseded", reason=fork)
        s.plans[v.index] = PlanView("superseded", fork, False)
        new = self._version(s, plan, mappings, accepted, fingerprint, after_replan=True)
        s.records[new.index]["execution_equivalent"] = new.needs() == v.needs() and new.lines() == v.lines()
        return new

    def _version(self, s: _State, plan: QueryPlan, mappings: tuple[MetricMapping, ...], accepted: AcceptedContext,
                 fingerprint: str, *, after_replan: bool) -> _Version:
        scope = self._config.default_scope
        context = effective_context(s.question, accepted, scope)
        version = _Version(
            index=len(s.records), plan=plan, mappings=mappings, context=context,
            authorized=authorized_keys(plan, mappings, context, self._semantic.tree, self._templates, scope),
            fingerprint=fingerprint, after_replan=after_replan,
            execution=build_context(s.question, mappings, self._templates, scope),
            unmapped=_unmapped_lines(plan, mappings, self._templates))
        s.fingerprints.add(fingerprint)
        s.records.append({"version": version.index, "status": "active", "reason": None, "fingerprint": fingerprint,
                          "execution_equivalent": None})
        s.plans.append(PlanView("active", None, False))
        return version

    def _accepted(self, s: _State, plan: QueryPlan) -> AcceptedContext:
        accepted = self._paraphraser.accepted_context(s.question, s.qa_history, plan)
        if accepted is None:
            raise RuntimeError("the paraphraser accepted no context for its own valid plan")
        return accepted

    def _map(self, s: _State, plan: QueryPlan) -> tuple[MetricMapping, ...]:
        mappings, _ = map_metrics(plan, self._semantic, self._llm)
        s.emit("metrics", metrics_data(mappings))
        return tuple(mappings)


def _feedback(obs: Mapping[str, object]) -> list[str]:
    """P10: English lines from the O1 observation only (no values, labels or code)."""
    lines = [f"{u['leaf']} {u['ticker']} {u['year']} {u['scope']}: {u['outcome']}"
             + (f" {u['reason']}" if u["reason"] else "") for u in obs["unmet"]]
    if obs["attempts"]:
        lines += [f"gate: {code}" for code in obs["attempts"][-1]["gate_codes"]]
    lines += [f"dropped: {d['node']} {d['ticker']} {d['year']} {d['scope']}" for d in obs["g1_dropped"]]
    return lines
