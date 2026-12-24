"""Guard G1: anti-regression against evidence omission during adaptive repair (spec §7).

G1 is not a semantic completeness check and gives no value-lineage guarantee (§7.3). It checks that
each element of the baseline ``B`` (the declared needs of earlier attempts, restricted to the evidence
obligations) is consumed by a step of the final trace, or is excused by a selection step under the
four conditions of §7.2. ``cross_check`` steps consume nothing: that alternative's value is not used.

Nothing here makes an LLM call, runs the sandbox or changes any state. Advanced and legacy
``agentic_rag`` never call this module.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from src.agent.authorization import Obligations
from src.agent.types import DataNeed, Scope
from src.calculation.facts import FactKey
from src.calculation.gates import _parse_result
from src.calculation.helpers import _OPS, Trace, TraceStep, _comparable, _integer, _render
from src.calculation.metric_tree import MetricTree, Template
from src.calculation.units import Quantity
from src.extraction.templates import TickerTemplates

Element = tuple[str, str, int, str]  # (node, ticker, year, scope)
_SELECTIONS = frozenset({"argmax", "argmin", "filter_by"})
_READS = frozenset({"fact", "avg_balance", "metric"})  # never cross_check: that alternative's value is unused


@dataclass(frozen=True)
class _Selection:
    axis: Literal["entity", "temporal"]
    pairs: tuple[tuple[object, object], ...]  # the frozen input mapping, (key identity, value) in order
    removed: frozenset  # key identities not in the output


def baseline(needs: Iterable[DataNeed], obligations: Obligations, default_scope: Scope) -> frozenset[Element]:
    """``B``: declared needs at node level (both years for ``avg_balance``) within ``M_q × T_q × Y_q × scope``."""
    scopes = obligations.scopes or frozenset({default_scope})
    elements: set[Element] = set()
    for need in needs:
        ticker, scope = need.ticker.strip().upper(), need.scope or default_scope
        years = (need.year, need.year - 1) if need.helper == "avg_balance" else (need.year,)
        elements.update((need.node_id, ticker, year, scope) for year in years)
    return frozenset(el for el in elements if el[0] in obligations.metrics and el[1] in obligations.tickers
                     and el[2] in obligations.years and el[3] in scopes)


def g1_applies(attempt_number: int, after_replan: bool) -> bool:
    """At ``finalize`` of attempt 2 or later (numbered across the run), or of any attempt after a replan."""
    return attempt_number >= 2 or after_replan


def g1_dropped(baseline: frozenset[Element], trace: Trace, tree: MetricTree, templates: TickerTemplates,
               obligations: Obligations) -> tuple[Element, ...]:
    """The sorted elements of ``B`` the final trace neither consumes nor excuses through a selection step."""
    steps = trace.steps
    calculation = templates.calculation_templates()
    evaluations: dict[tuple, list[tuple[str, Quantity]]] = {}  # (ticker, year, scope) -> (node of M_q, value)
    for step in steps:
        if (evaluated := _evaluation(step, tree, calculation, obligations)) is not None:
            node, at, value = evaluated
            evaluations.setdefault(at, []).append((node, value))
    selections = [sel for s in steps if s.helper in _SELECTIONS
                  if (sel := _selection(s, obligations)) is not None]
    return tuple(el for el in sorted(baseline)
                 if not _consumed(el, steps, tree, calculation.get(el[1]))
                 and not any(_excused(el, sel, evaluations) for sel in selections))


def _leaf_period(tree: MetricTree, node: str, template: Template | None) -> str | None:
    """The period kind of ``node`` when it is a leaf of ``template``, else ``None``."""
    if template is None or not tree.applies(node, template) or tree.kind(node) != "leaf":
        return None
    return tree.leaf(node, template).period_kind


def _consumed(element: Element, steps: list[TraceStep], tree: MetricTree, template: Template | None) -> bool:
    """A ``metric`` step of the element, or (for a leaf) its exact fact key in a reading step."""
    if any(s.helper == "metric" and s.args == element for s in steps):
        return True
    node, ticker, year, scope = element
    period = _leaf_period(tree, node, template)
    if period is None:
        return False
    key = FactKey(node, ticker, year, scope, period)
    return any(key in s.fact_keys for s in steps if s.helper in _READS)


def _evaluation(step: TraceStep, tree: MetricTree, calculation: dict[str, Template],
                obligations: Obligations) -> tuple[str, tuple, Quantity] | None:
    """``(node, (ticker, year, scope), value)`` of a recorded evaluation of a node of ``M_q``, else ``None``.

    A ``metric`` step, or a ``fact`` read of a leaf at that leaf's own period kind. Never a ``cross_check``
    (an unused alternative) and never ``avg_balance`` (an average, not the node's value). The value is
    read back from the step result with the gates' inverse of the helpers' rendering.
    """
    if step.helper == "metric":
        node, ticker, year, scope = step.args
    elif step.helper == "fact":
        node, ticker, year, period, scope = step.args
        if _leaf_period(tree, node, calculation.get(ticker)) != period:
            return None
    else:
        return None
    value = _parse_result(step.result) if node in obligations.metrics else None
    return None if value is None else (node, (ticker, year, scope), value)


def _year(key: object) -> int | None:
    """A year key read as the helpers read a year argument: an int or an integral Decimal (D3), never a
    bool, a fraction or a string."""
    try:
        return _integer(key, "year")
    except (TypeError, ValueError):
        return None


def _selection(step: TraceStep, obligations: Obligations) -> _Selection | None:
    """The step's axis from its input keys; ``None`` when the keys fix no axis."""
    pairs = step.args[0]
    keys = [k for k, _ in pairs]
    years = [_year(k) for k in keys]
    if keys and all(isinstance(k, str) and k in obligations.tickers for k in keys):
        axis, identities = "entity", keys
    elif keys and all(y is not None and y in obligations.years for y in years):
        axis, identities = "temporal", years
    else:
        return None
    if step.helper == "filter_by":  # recomputed from the frozen args
        op, threshold = step.args[1], step.args[2]
        kept = {i for i, (_, v) in zip(identities, pairs) if _OPS[op](_comparable(v), threshold)}
    else:  # argmax/argmin record the rendering of the very key they returned
        kept = {i for i, k in zip(identities, keys) if _render(k) == step.result}
    return _Selection(axis, tuple(zip(identities, (v for _, v in pairs))), frozenset(identities) - kept)


def _same(value: object, evaluated: Quantity) -> bool:
    """Equal in value and dimension: exact Decimal equality (no float, no tolerance, no rendering)."""
    return isinstance(value, Quantity) and value.dimension is evaluated.dimension and value.value == evaluated.value


def _excused(element: Element, selection: _Selection, evaluations: dict[tuple, list[tuple[str, Quantity]]]) -> bool:
    """Conditions 1-4 of §7.2 for one selection step."""
    node, ticker, year, scope = element
    candidate = ticker if selection.axis == "entity" else year
    if candidate not in selection.removed:  # 1
        return False

    def matching(key, value) -> list[str]:  # nodes of M_q evaluated at the key in the fixed context
        at = (key, year, scope) if selection.axis == "entity" else (ticker, key, scope)
        return [n for n, evaluated in evaluations.get(at, ()) if _same(value, evaluated)]

    if not all(matching(k, v) for k, v in selection.pairs):  # 2: value and dimension
        return False
    value = next(v for k, v in selection.pairs if k == candidate)
    return any(n != node for n in matching(candidate, value))  # 3: at exactly (t, y, s); 4: n != m
