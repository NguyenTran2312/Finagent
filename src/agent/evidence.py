"""Active evidence membership and need classification for the adaptive arms (spec §4.2, S4).

Two expansions are kept apart. The Gatherer's acquisition expansion (``Gatherer.need_keys``) decides
what is fetched, cached and authorized. Satisfiability decides whether the active evidence suffices,
using the shared helpers (``build_helpers``) over the active Found facts with a discarded trace: the
same evaluation semantics the sandbox applies, not a second formula engine.

Nothing here makes an LLM call, runs the sandbox, writes a record or changes the Gatherer. Advanced
and legacy ``agentic_rag`` never call this module.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from src.agent.gather import Gatherer, Key
from src.agent.types import DataNeed, LeafLog
from src.calculation.facts import FactSet, MissingFact
from src.calculation.helpers import ExecutionContext, MetricUnavailable, Trace, build_helpers
from src.calculation.metric_tree import MetricTree
from src.extraction.templates import TickerTemplates

InvalidCheck = Literal["applicability", "helper_node"]
Fork = Literal["F3", "F4", "F5"]


@dataclass(frozen=True)
class Classification:
    """Steps 0-5 of §4.2 for one attempt's declared needs (each list in declared order, once).

    ``fork`` is None only when ``rerun``: activating ``activate`` makes a need satisfiable, so the same
    draft re-runs. ``activate`` is empty whenever ``invalid`` is not. ``unmet_logs`` are the unmet
    needs' non-Found logs (``Gatherer.failures``) restricted to the active keys.
    """

    fork: Fork | None
    rerun: bool
    activate: frozenset[Key]
    invalid: tuple[tuple[DataNeed, InvalidCheck], ...]
    unmet: tuple[DataNeed, ...]
    unmet_logs: tuple[LeafLog, ...]
    ungathered: tuple[DataNeed, ...]
    unauthorized: tuple[DataNeed, ...]


def need_validity(need: DataNeed, tree: MetricTree, templates: TickerTemplates) -> InvalidCheck | None:
    """§4.2 need validity: applicability, then helper/node compatibility; None when valid."""
    template = templates.calculation_templates().get(_ticker(need))
    if template is None or not tree.applies(need.node_id, template):  # gather.py `_resolvable`
        return "applicability"
    if need.helper == "fact" and tree.kind(need.node_id) != "leaf":
        return "helper_node"
    if need.helper == "avg_balance" and (tree.kind(need.node_id) != "leaf"
                                         or tree.leaf(need.node_id, template).period_kind != "closing"):
        return "helper_node"
    return None


def satisfiable(need: DataNeed, facts: FactSet, tree: MetricTree, templates: TickerTemplates,
                context: ExecutionContext) -> bool:
    """Whether the shared helper the need names returns a value over ``facts``.

    Absence (``MissingFact``, ``MetricUnavailable``) is not satisfiable. Any other exception is a
    calculation failure of a complete alternative, so the need counts as satisfiable (handled as F4).
    ``avg_balance`` covers both closing years in its one call. Raises ``ValueError`` for an invalid need.
    """
    check = need_validity(need, tree, templates)
    if check is not None:
        raise ValueError(f"invalid need ({check}): {need}")
    ticker = _ticker(need)
    helpers = build_helpers(tree, facts, context, Trace())  # a scratch trace, discarded
    try:
        if need.helper == "fact":
            period = tree.leaf(need.node_id, templates.get(ticker)).period_kind
            helpers["fact"](need.node_id, ticker, need.year, period, need.scope)
        else:
            helpers[need.helper](need.node_id, ticker, need.year, need.scope)
    except (MissingFact, MetricUnavailable):
        return False
    except Exception:  # §4.2: not missing evidence
        return True
    return True


def inside(need: DataNeed, gatherer: Gatherer, authorized: frozenset[Key]) -> bool:
    """Every key of the need's acquisition expansion is in ``authorized`` (the plan's ``A``)."""
    return all(k in authorized for k in gatherer.need_keys(need))


def classify(needs: Iterable[DataNeed], gatherer: Gatherer, active: frozenset[Key], authorized: frozenset[Key],
             tree: MetricTree, templates: TickerTemplates, context: ExecutionContext) -> Classification:
    """§4.2 "Classifying a data failure", steps 0-5 in order, over the latest attempt's declared needs.

    The lists describe the evidence over ``active | activate`` whatever the fork, so the observation
    still shows missing evidence when step 0 decides F4.
    """
    needs = tuple(dict.fromkeys(needs))
    checks = {n: need_validity(n, tree, templates) for n in needs}
    invalid = tuple((n, c) for n, c in checks.items() if c is not None)
    valid = [n for n in needs if checks[n] is None]
    unauthorized = tuple(n for n in valid if not inside(n, gatherer, authorized))
    candidates = [n for n in valid if n not in unauthorized]

    def unsatisfied(keys: frozenset[Key]) -> list[DataNeed]:
        facts = gatherer.facts_for(sorted(keys))
        return [n for n in candidates if not satisfiable(n, facts, tree, templates, context)]

    pending = unsatisfied(active)
    activate: frozenset[Key] = frozenset()
    if not invalid:  # step 0 stops activation, re-run and gather
        activate = frozenset(k for n in pending for k in gatherer.need_keys(n)
                             if k not in active and gatherer.cached(k) is not None)
    visible = active | activate
    still = unsatisfied(visible) if activate else pending
    rerun = any(n not in still for n in pending)  # step 1: at least one became satisfiable
    unmet = tuple(n for n in still if all(gatherer.cached(k) is not None for k in gatherer.need_keys(n)))
    ungathered = tuple(n for n in still if n not in unmet)
    unmet_logs = tuple(dict.fromkeys(l for n in unmet for l in gatherer.failures(n)
                                     if (l.leaf_id, l.ticker, l.year, l.scope) in visible))
    if invalid:
        fork: Fork | None = "F4"  # step 0
    elif rerun:
        fork = None  # step 1: the same draft re-runs
    elif unmet:
        fork = "F5"  # step 2: unmet wins over ungathered
    elif ungathered:
        fork = "F3"  # step 3
    else:
        fork = "F4"  # steps 4-5: unauthorized only, UNDECLARED_DATA or a calculation failure
    return Classification(fork, rerun, activate, invalid, unmet, unmet_logs, ungathered, unauthorized)


def _ticker(need: DataNeed) -> str:
    return need.ticker.strip().upper()  # as the Gatherer keys it (gather.py `_ticker`)
