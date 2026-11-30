"""Authorized evidence set A, effective context and evidence obligations (spec §6.1-§6.3).

Regime R0: S5 is deferred, so pass 2 adds no ``± 1`` year (§6.2). Authorization comes only from the
question and from what the validator accepted for the plan (``AcceptedContext``, S6). It never comes
from solver-declared needs or from intermediate results, and it is separate from both the acquisition
expansion (``Gatherer.need_keys``) and satisfiability (``evidence.satisfiable``).

Nothing here makes an LLM call, gathers or changes any state. Advanced and legacy ``agentic_rag`` never
call this module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from src.agent.gather import Key
from src.agent.metrics import MetricMapping
from src.agent.types import Scope
from src.calculation.metric_tree import MetricTree
from src.extraction.templates import TickerTemplates
from src.main.refine_questions import year_intervals
from src.query_paraphrase.schemas import QueryPlan
from src.query_paraphrase.validator import AcceptedContext, _values

# The §6.3 obligation fields. A unit is inherited by the validator but is no evidence obligation.
_FIELDS = ("ticker", "year", "metric", "scope", "period")


@dataclass(frozen=True)
class EffectiveContext:
    """``C`` of §6.1: the question's recognized values plus the accepted inherited ones."""
    tickers: frozenset[str]
    years: frozenset[int]
    intervals: tuple[tuple[int, int], ...]
    metrics: frozenset[str]
    scopes: frozenset[str]
    periods: frozenset[str]


@dataclass(frozen=True)
class Obligations:
    """``T_q``, ``Y_q``, ``M_q``, scope and period of §6.3; ``inherited`` is ``C_q⁰`` by field."""
    tickers: frozenset[str]
    years: frozenset[int]
    metrics: frozenset[str]
    scopes: frozenset[str]
    periods: frozenset[str]
    inherited: Mapping[str, frozenset]


def effective_context(question: str, accepted: AcceptedContext, default_scope: Scope) -> EffectiveContext:
    """Free-text ``metric_text`` carries no catalog label, so it authorizes nothing."""
    facts = accepted.facts
    scopes = facts["scope"] | _inherited(accepted, "scope")
    return EffectiveContext(
        tickers=frozenset(facts["ticker_support"] | _inherited(accepted, "ticker")),
        years=frozenset(facts["year"] | _inherited(accepted, "year")),
        intervals=year_intervals(question),
        metrics=frozenset(facts["metric"] | _inherited(accepted, "metric")),
        scopes=frozenset(scopes or {default_scope}),
        periods=frozenset(facts["period"] | _inherited(accepted, "period")),
    )


def authorized_keys(plan: QueryPlan, mappings: Iterable[MetricMapping], context: EffectiveContext,
                    tree: MetricTree, templates: TickerTemplates, default_scope: Scope) -> frozenset[Key]:
    """``A`` as Gatherer keys, in three passes; each runs once over the previous pass's output."""
    nodes = {m.subquery_id: m.node_id for m in mappings}
    calculation = templates.calculation_templates()
    base: set[Key] = set()  # pass 1: A0, the subqueries under the constraints
    for sq in plan.subqueries:
        node = nodes.get(sq.id)
        if node is None or sq.ticker is None or sq.year is None:
            continue
        ticker, scope = sq.ticker.strip().upper(), sq.scope or default_scope
        template = calculation.get(ticker)
        if (ticker in context.tickers and scope in context.scopes
                and template is not None and tree.applies(node, template)):
            base.add((node, ticker, sq.year, scope))
    temporal = {(node, ticker, y, scope)  # pass 2: A1, stated intervals only (no ± 1 under R0)
                for node, ticker, year, scope in base for y in _interval_years(year, context.intervals)}
    keys: set[Key] = set()  # pass 3: formula dependencies, and the avg_balance prior year at offset 0
    for node, ticker, year, scope in temporal:
        for alternative in tree.required_leaves(node, calculation[ticker], year):
            for request in alternative:
                keys.add((request.metric_id, ticker, request.year, scope))
                if request.year == year and request.period_kind == "closing":
                    keys.add((request.metric_id, ticker, year - 1, scope))
    return frozenset(keys)


def obligations(question_context: EffectiveContext, first: AcceptedContext) -> Obligations:
    """From the question and ``C_q⁰``, the values inherited for the first validated plan."""
    inherited = {field: labels for field in _FIELDS if (labels := _inherited(first, field))}
    return Obligations(
        tickers=frozenset(first.facts["ticker"] | inherited.get("ticker", frozenset())),
        years=question_context.years,
        metrics=question_context.metrics,
        scopes=frozenset(first.facts["scope"] | inherited.get("scope", frozenset())),
        periods=question_context.periods,
        inherited=MappingProxyType(inherited),
    )


def dropped_inherited(obligations: Obligations, plan: QueryPlan, accepted: AcceptedContext) -> tuple[str, ...]:
    """Each ``C_q⁰`` value the plan neither states nor inherits, or that no subquery carries."""
    dropped = []
    for field, labels in obligations.inherited.items():
        stated = accepted.facts["ticker_support" if field == "ticker" else field]
        carried = set().union(*(_values(sq)[field] for sq in plan.subqueries))
        dropped.extend(f"{field}:{label}" for label in labels
                       if label not in stated | _inherited(accepted, field) or label not in carried)
    return tuple(sorted(dropped))


def _inherited(accepted: AcceptedContext, field: str) -> frozenset:
    return frozenset().union(*(labels for (name, _), labels in accepted.inherited.items() if name == field))


def _interval_years(year: int, intervals: tuple[tuple[int, int], ...]) -> set[int]:
    """Every year of the stated intervals that contain ``year``; ``{year}`` when none does."""
    years = {y for start, end in intervals if start <= year <= end for y in range(start, end + 1)}
    return years or {year}
