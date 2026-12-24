"""Task 10: orchestrator legality, budgets, progress keys, decision log, the Fixed policy and the O1 observation.

Spec §4.3 (observation), §5.2-5.4 (forks, action contracts, progress), §8 (quotas and termination), §9.2 (Fixed
policy); plan P6 (decision log), P11 (F2 refusal), P12 (canonical rendering). Pure functions and small state,
no agent, no LLM and no retrieval; the O1 leakage test alone runs the shared solver and sandbox end to end.
"""

import ast
import dataclasses
import hashlib
import itertools
import json
import os
import subprocess
import sys
import unittest
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from unittest import mock

from config.settings import OrchestratorConfig
from src.agent.authorization import EffectiveContext
from src.agent.evidence import Classification, classify
from src.agent.experiment import experiment_config
from src.agent.metrics import MetricMapping
from src.agent.orchestrator import (
    ACTIONS,
    FIRST_ATTEMPT,
    FORKS,
    REFUSALS,
    Budget,
    Decision,
    check_legal,
    code_key,
    fork_bound,
    legal_actions,
    locate_open,
    plan_fingerprint,
)
from src.agent import orchestrator as core
from src.agent.policy import (
    PREFERENCE,
    UNRECOGNIZED,
    AttemptView,
    Choice,
    FixedPolicy,
    PlanView,
    Policy,
    default_choice,
    digest,
    observation,
    render,
)
from src.agent.solver import Execution, NeedModel, SolutionDraft, declared_needs, execute, precheck
from src.agent.types import AgentConfig, DataNeed, LeafLog
from src.calculation.sandbox import MAX_CODE_CHARS, check_code
from src.query_paraphrase import QueryPlan
from tests.test_agent_evidence import CONTEXT as EXEC_CONTEXT
from tests.test_agent_evidence import gatherer
from tests.test_extraction_extractor import templates, tree
from tests.test_query_validation import plan, sq

ROOT = Path(__file__).resolve().parent.parent
PRESET = experiment_config("dynamic_agentic_rag")
ORCH = OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1)
QUOTAS = ("plan_repairs", "replans", "solves", "gathers")


def budget(plan_repairs=1, replans=1, solves=4, gathers=2):
    return Budget(plan_repairs=plan_repairs, replans=replans, solves=solves, gathers=gathers)


def legal(fork, b=None, *, gather_needs=True, locate=False, failure=True):
    return legal_actions(fork, b or budget(), gather_needs=gather_needs, locate_open=locate, failure_observed=failure)


# --- legality ------------------------------------------------------------------------------------------------
class LegalActionsTest(unittest.TestCase):
    def test_refuse_is_always_legal_and_last(self):
        empty = budget(0, 0, 0, 0)
        for fork, b, flags in itertools.product(FORKS, (budget(), empty), itertools.product((False, True), repeat=3)):
            with self.subTest(fork=fork, budget=b, flags=flags):
                actions = legal_actions(fork, b, gather_needs=flags[0], locate_open=flags[1], failure_observed=flags[2])
                self.assertEqual(actions[-1], "refuse")
                self.assertEqual(actions.count("refuse"), 1)
                self.assertEqual(list(actions), sorted(actions, key=ACTIONS.index))  # ACTIONS order
                if b is empty:  # locate draws on the locator cap, not on a quota (§5.3)
                    self.assertEqual(tuple(a for a in actions if a != "locate"), ("refuse",))

    def test_the_fork_table_with_every_quota_left(self):
        expected = {"F0": ("repair_plan", "refuse"), "F1": ("replan", "refuse"),
                    "F2": ("replan", "locate", "solve", "refuse"), "F3": ("replan", "gather", "repair", "refuse"),
                    "F4": ("replan", "repair", "refuse"), "F5": ("replan", "gather", "repair", "refuse"),
                    "F6": ("replan", "repair", "refuse")}
        for fork, actions in expected.items():
            with self.subTest(fork=fork):
                self.assertEqual(legal(fork, locate=True), actions)

    def test_replan_illegal_when_no_solver_quota_left(self):  # §11.7
        for fork in ("F1", "F2", "F3", "F4", "F5", "F6"):
            with self.subTest(fork=fork):
                self.assertNotIn("replan", legal(fork, budget(solves=0)))
                self.assertIn("replan", legal(fork, budget(solves=1)))

    def test_replan_needs_a_replan_quota_and_an_observed_failure(self):
        for fork in ("F1", "F2", "F3", "F4", "F5", "F6"):
            with self.subTest(fork=fork):
                self.assertNotIn("replan", legal(fork, budget(replans=0)))
                self.assertNotIn("replan", legal(fork, failure=False))
        self.assertNotIn("replan", legal("F0"))  # F0 offers repair_plan, never replan

    def test_max_replans_zero_and_two_set_the_replan_budget(self):  # F1: 0 → never legal; 2 → legal twice
        b = Budget.initial(PRESET, OrchestratorConfig(policy="llm", max_replans=0, max_reasks=1))
        self.assertEqual(b.replans, 0)
        self.assertNotIn("replan", legal("F4", b))
        b = Budget.initial(PRESET, OrchestratorConfig(policy="llm", max_replans=2, max_reasks=1))
        taken = 0
        for _ in range(3):  # bounded: one iteration more than the budget allows
            if "replan" not in legal("F4", b):
                break
            b.spend("replan")
            taken += 1
        else:
            self.fail(f"replan is still legal after {taken} replans with max_replans=2")
        self.assertEqual(taken, 2)
        self.assertEqual(b.used(), {"plan_repairs": 0, "replans": 2, "solves": 0, "gathers": 0})

    def test_solver_actions_need_a_solver_quota(self):
        self.assertNotIn("solve", legal("F2", budget(solves=0)))
        for fork in ("F3", "F4", "F5", "F6"):
            with self.subTest(fork=fork):
                self.assertNotIn("repair", legal(fork, budget(solves=0)))
                self.assertIn("repair", legal(fork, budget(solves=1)))

    def test_gather_needs_a_quota_and_gatherable_needs(self):
        for fork in ("F3", "F5"):
            with self.subTest(fork=fork):
                self.assertIn("gather", legal(fork))
                self.assertNotIn("gather", legal(fork, budget(gathers=0)))
                self.assertNotIn("gather", legal(fork, gather_needs=False))
        for fork in ("F0", "F1", "F2", "F4", "F6"):
            with self.subTest(fork=fork):
                self.assertNotIn("gather", legal(fork))

    def test_repair_plan_needs_a_plan_repair_quota(self):
        self.assertEqual(legal("F0", budget(plan_repairs=0)), ("refuse",))
        for fork in FORKS[1:]:
            self.assertNotIn("repair_plan", legal(fork))

    def test_locate_legal_only_once_per_version_and_with_cap(self):
        self.assertTrue(locate_open(demand=3, remaining=2, taken=False))
        self.assertFalse(locate_open(demand=3, remaining=2, taken=True))  # one locate per plan version
        self.assertFalse(locate_open(demand=2, remaining=2, taken=False))  # within the cap: no fork
        self.assertFalse(locate_open(demand=1, remaining=6, taken=False))
        self.assertFalse(locate_open(demand=3, remaining=0, taken=False))  # remaining cap ≥ 1
        self.assertTrue(locate_open(demand=7, remaining=1, taken=False))
        self.assertIn("locate", legal("F2", locate=True))
        self.assertNotIn("locate", legal("F2", locate=False))
        for fork in ("F0", "F1", "F3", "F4", "F5", "F6"):
            self.assertNotIn("locate", legal(fork, locate=True))  # only at F2
        self.assertIn("locate", legal("F2", budget(0, 0, 0, 0), locate=True))  # the cap, not a quota

    def test_invalid_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            legal("F7")
        with self.assertRaises(ValueError):
            legal("f2")
        for flag in ("gather_needs", "locate_open", "failure_observed"):
            for bad in (1, None, "yes"):
                kwargs = {"gather_needs": True, "locate_open": False, "failure_observed": True, flag: bad}
                with self.subTest(flag=flag, bad=bad), self.assertRaises(TypeError):
                    legal_actions("F3", budget(), **kwargs)
        with self.assertRaises(TypeError):
            legal_actions("F3", {"solves": 4}, gather_needs=True, locate_open=False, failure_observed=True)
        for bad in ((-1, 0, 0), (True, 0, 0), (1.0, 0, 0)):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                locate_open(demand=bad[0], remaining=bad[1], taken=False)
        with self.assertRaises(TypeError):
            locate_open(demand=3, remaining=1, taken=0)

    def test_check_legal_accepts_only_what_legal_actions_builds(self):
        for fork in FORKS:
            self.assertEqual(check_legal(legal(fork, locate=True)), legal(fork, locate=True))
        for bad in (("solve", "locate", "refuse"), ("repair", "replan", "refuse"), ("gather", "replan", "refuse"),
                    ("solve", "solve", "refuse"), ("solve",), (), ("refuse", "solve"), ("act", "refuse")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_legal(bad)
        with self.assertRaises(TypeError):
            check_legal(["solve", "refuse"])

    def test_legal_actions_are_deterministic_and_do_not_touch_the_budget(self):
        b = budget()
        before = dataclasses.asdict(b), b.used()
        results = {legal(fork, b, locate=True) for _ in range(3) for fork in ("F3",)}
        self.assertEqual(len(results), 1)
        self.assertEqual((dataclasses.asdict(b), b.used()), before)


# --- budgets --------------------------------------------------------------------------------------------------
class BudgetTest(unittest.TestCase):
    def test_initial_budget_from_the_presets(self):
        b = Budget.initial(PRESET, ORCH)
        self.assertEqual((b.plan_repairs, b.replans, b.solves, b.gathers), (1, 1, 4, 2))
        self.assertEqual(b.used(), dict.fromkeys(QUOTAS, 0))
        advanced = Budget.initial(experiment_config("advanced_rag"), ORCH)
        self.assertEqual((advanced.plan_repairs, advanced.solves, advanced.gathers), (0, 1, 0))

    def test_zero_quotas(self):
        b = Budget.initial(AgentConfig(max_plan_repairs=0, max_repairs=0, max_gather_rounds=0),
                           OrchestratorConfig(policy="python_default", max_replans=0, max_reasks=0))
        self.assertEqual((b.plan_repairs, b.replans, b.solves, b.gathers), (0, 0, 1, 0))
        for fork in FORKS:
            self.assertNotIn("replan", legal(fork, b))
        b.spend(FIRST_ATTEMPT)
        for fork in FORKS:
            self.assertEqual([a for a in legal(fork, b) if a not in ("locate",)], ["refuse"])

    def test_spend_accounts_each_action(self):
        b = budget()
        for action in ("repair_plan", "replan", FIRST_ATTEMPT, "solve", "repair", "gather", "locate", "refuse"):
            b.spend(action)
        self.assertEqual(b.used(), {"plan_repairs": 1, "replans": 1, "solves": 3, "gathers": 1})
        self.assertEqual((b.plan_repairs, b.replans, b.solves, b.gathers), (0, 0, 1, 1))

    def test_an_exhausted_quota_raises_and_changes_nothing(self):
        for action, quota in (("repair_plan", "plan_repairs"), ("replan", "replans"), ("solve", "solves"),
                              ("repair", "solves"), (FIRST_ATTEMPT, "solves"), ("gather", "gathers")):
            with self.subTest(action=action):
                b = budget(**{quota: 0})
                before = dataclasses.asdict(b), b.used()
                with self.assertRaises(ValueError):
                    b.spend(action)
                self.assertEqual((dataclasses.asdict(b), b.used()), before)

    def test_unknown_action_raises_and_changes_nothing(self):
        b = budget()
        for bad in ("Gather", "locate_all", "", None, "first attempt"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                b.spend(bad)
        self.assertEqual(b.used(), dict.fromkeys(QUOTAS, 0))

    def test_invalid_budgets_are_refused(self):
        for bad in ({"solves": -1}, {"gathers": True}, {"replans": 1.0}, {"plan_repairs": None}):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                budget(**bad)
        with self.assertRaises(TypeError):
            Budget.initial(PRESET, {"policy": "llm", "max_replans": 1, "max_reasks": 1})
        with self.assertRaises(TypeError):
            Budget.initial(dataclasses.asdict(PRESET), ORCH)

    def test_budgets_are_independent(self):
        first, second = Budget.initial(PRESET, ORCH), Budget.initial(PRESET, ORCH)
        first.spend("gather")
        self.assertEqual((first.gathers, second.gathers), (1, 2))
        self.assertEqual(second.used()["gathers"], 0)
        used = first.used()
        used["gathers"] = 99
        self.assertEqual(first.used()["gathers"], 1)


# --- termination ---------------------------------------------------------------------------------------------
class TerminationTest(unittest.TestCase):
    def test_fork_bound_for_presets_is_eleven(self):
        self.assertEqual(fork_bound(PRESET, ORCH), 11)
        self.assertEqual(fork_bound(experiment_config("fixed_adaptive_rag"),
                                    OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1)), 11)

    def test_fork_bound_follows_max_replans(self):
        for max_replans, bound in ((0, 9), (1, 11), (2, 13)):
            with self.subTest(max_replans=max_replans):
                self.assertEqual(fork_bound(PRESET, OrchestratorConfig(policy="llm", max_replans=max_replans,
                                                                       max_reasks=1)), bound)

    def test_fork_bound_rejects_other_types(self):
        with self.assertRaises(TypeError):
            fork_bound(dataclasses.asdict(PRESET), ORCH)
        with self.assertRaises(TypeError):
            fork_bound(PRESET, ORCH.model_dump())

    def test_no_sequence_of_legal_actions_exceeds_the_fork_bound(self):
        """§8.2 over the abstract machine: every fork, every legal action, accepted or rejected replans. Each fork
        either terminates (refuse) or spends a quota, or is the one locate of its plan version."""

        def longest(start: Budget) -> int:
            path: set[tuple] = set()  # states being expanded: a repeat is a cycle, i.e. no termination

            @lru_cache(maxsize=None)
            def forks(quotas: tuple[int, int, int, int], located: bool) -> int:
                state = (quotas, located)
                if state in path:
                    raise AssertionError(f"a legal action leads back to {state}: the machine need not terminate")
                path.add(state)
                try:
                    return expand(quotas, located)
                finally:
                    path.discard(state)

            def expand(quotas: tuple[int, int, int, int], located: bool) -> int:
                best = 1  # the terminal fork
                for fork in FORKS:
                    b = budget(*quotas)
                    for action in legal_actions(fork, b, gather_needs=True, locate_open=not located,
                                                failure_observed=True):
                        if action == "refuse":
                            continue
                        after = budget(*quotas)
                        after.spend(action)
                        nxt = (after.plan_repairs, after.replans, after.solves, after.gathers)
                        if action == "locate":
                            best = max(best, 1 + forks(nxt, True))
                        elif action == "replan":  # accepted: a new version may locate again; rejected: not
                            best = max(best, 1 + forks(nxt, False), 1 + forks(nxt, located))
                        else:
                            best = max(best, 1 + forks(nxt, located))
                return best

            return forks((start.plan_repairs, start.replans, start.solves, start.gathers), False)

        for max_replans in (0, 1, 2):
            orchestrator = OrchestratorConfig(policy="llm", max_replans=max_replans, max_reasks=1)
            with self.subTest(max_replans=max_replans):
                self.assertEqual(longest(Budget.initial(PRESET, orchestrator)), fork_bound(PRESET, orchestrator))
        tiny = AgentConfig(max_plan_repairs=0, max_repairs=0, max_gather_rounds=0)
        zero = OrchestratorConfig(policy="llm", max_replans=0, max_reasks=0)
        self.assertEqual(longest(Budget.initial(tiny, zero)), fork_bound(tiny, zero))

    def test_fixed_policy_always_terminates_within_the_bound(self):
        """The Fixed policy from every fork with every quota, until refuse: never more than the bound."""
        bound = fork_bound(PRESET, ORCH)
        for fork in FORKS:
            b = Budget.initial(PRESET, ORCH)
            located, steps = False, 0
            while True:
                steps += 1
                if steps > bound:  # fail, never loop, when a choice spends nothing
                    self.fail(f"the Fixed policy at {fork} exceeds the bound {bound}")
                actions = legal_actions(fork, b, gather_needs=True, locate_open=not located, failure_observed=True)
                choice = default_choice(fork, actions, (("interest_expense", "VJC", 2023, "consolidated"),))
                if choice.action == "refuse":
                    break
                b.spend(choice.action)
                located = located or choice.action == "locate"
            with self.subTest(fork=fork):
                self.assertLessEqual(steps, bound)


# --- refusal reasons ------------------------------------------------------------------------------------------
class RefusalsTest(unittest.TestCase):
    def test_refusal_reason_per_fork(self):
        self.assertEqual(REFUSALS, {"F0": "plan_invalid", "F1": "metric_unmapped", "F2": "facts_missing",
                                    "F3": "data_not_gathered", "F4": "gates_failed", "F5": "facts_missing",
                                    "F6": "evidence_omitted"})
        self.assertEqual(tuple(REFUSALS), FORKS)
        from src.agent.answer import refusal_text
        for code in REFUSALS.values():
            refusal_text(code, ())  # every reason has a text (Task 9)

    def test_constants_are_read_only(self):
        with self.assertRaises(TypeError):
            REFUSALS["F2"] = "gates_failed"
        self.assertEqual(FORKS, ("F0", "F1", "F2", "F3", "F4", "F5", "F6"))
        self.assertEqual(ACTIONS, ("repair_plan", "replan", "gather", "locate", "solve", "repair", "refuse"))


# --- progress keys --------------------------------------------------------------------------------------------
def query_plan(*subqueries, relationships=(), operation="compare", question="So sánh lãi vay VJC 2022 và 2023?"):
    return QueryPlan.model_validate(plan(question, *subqueries, operation=operation, relationships=relationships))


SQ_A = dict(ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay")
SQ_B = dict(ticker="VJC", year=2022, metric="interest_expense", metric_text="chi phí lãi vay")


class FingerprintTest(unittest.TestCase):
    def test_fingerprint_ignores_subquery_ids_but_keeps_order_and_relationships(self):
        rel = lambda *ids: [{"kind": "compare", "subquery_ids": list(ids), "description": None}]
        base = query_plan(sq("q1", **SQ_A), sq("q2", **SQ_B), relationships=rel("q1", "q2"))
        renamed = query_plan(sq("x", **SQ_A), sq("y", **SQ_B), relationships=rel("x", "y"))
        swapped_ids = query_plan(sq("q2", **SQ_A), sq("q1", **SQ_B), relationships=rel("q2", "q1"))
        self.assertEqual(plan_fingerprint(base), plan_fingerprint(renamed))
        self.assertEqual(plan_fingerprint(base), plan_fingerprint(swapped_ids))
        reordered = query_plan(sq("q1", **SQ_B), sq("q2", **SQ_A), relationships=rel("q1", "q2"))
        self.assertNotEqual(plan_fingerprint(base), plan_fingerprint(reordered))  # operand order kept
        reversed_rel = query_plan(sq("q1", **SQ_A), sq("q2", **SQ_B), relationships=rel("q2", "q1"))
        self.assertNotEqual(plan_fingerprint(base), plan_fingerprint(reversed_rel))  # relationships kept
        no_rel = query_plan(sq("q1", **SQ_A), sq("q2", **SQ_B))
        self.assertNotEqual(plan_fingerprint(base), plan_fingerprint(no_rel))
        no_rel_reordered = query_plan(sq("q1", **SQ_B), sq("q2", **SQ_A))
        self.assertNotEqual(plan_fingerprint(no_rel), plan_fingerprint(no_rel_reordered))  # order, even unrelated
        other_op = query_plan(sq("q1", **SQ_A), sq("q2", **SQ_B), relationships=rel("q1", "q2"), operation="calculate")
        self.assertNotEqual(plan_fingerprint(base), plan_fingerprint(other_op))
        other_scope = query_plan(sq("q1", **SQ_A, scope="separate"), sq("q2", **SQ_B), relationships=rel("q1", "q2"))
        self.assertNotEqual(plan_fingerprint(base), plan_fingerprint(other_scope))

    def test_fingerprint_is_sha256_of_canonical_json(self):
        p = query_plan(sq("only", **SQ_A), operation="lookup")
        dumped = p.model_dump(mode="json")
        dumped["subqueries"][0]["id"] = "s0"
        text = json.dumps(dumped, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(plan_fingerprint(p), hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertEqual(p.subqueries[0].id, "only")  # the plan itself is not renamed

    def test_fingerprint_rejects_non_plans(self):
        with self.assertRaises(TypeError):
            plan_fingerprint(query_plan(sq("q1", **SQ_A)).model_dump())


GOOD_CODE = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
KEY_23 = ("interest_expense", "VJC", 2023, "consolidated")
KEY_22 = ("interest_expense", "VJC", 2022, "consolidated")


def draft(code=GOOD_CODE, value="-1950.25", unit="ty", needs=(("interest_expense", "VJC", 2023),)):
    return SolutionDraft(code=code, claimed_value=value, claimed_unit=unit,
                         needs=[NeedModel(node_id=n, ticker=t, year=y) for n, t, y in needs])


def nested_code(n):
    """A generated program whose expression is a left-nested chain of ``n - 1`` additions."""
    return "def solution():\n    return " + "+".join(["1"] * n) + "\n"


def nested_dump(n):
    """``ast.dump(ast.parse(nested_code(n)))``, built without recursion: the oracle where ``ast.dump`` cannot reach."""
    leaf = "Constant(value=1)"
    expression = "BinOp(left=" * (n - 1) + leaf + f", op=Add(), right={leaf})" * (n - 1)
    return f"Module(body=[FunctionDef(name='solution', args=arguments(), body=[Return(value={expression})])])"


def ast_depth(code):
    """Levels of the parsed tree, the module being level 1 (the depth the review measured)."""
    stack, deepest = [(ast.parse(code), 1)], 0
    while stack:
        node, level = stack.pop()
        deepest = max(deepest, level)
        stack.extend((child, level + 1) for child in ast.iter_child_nodes(node))
    return deepest


def frames():
    """Python frames on the current stack."""
    frame, count = sys._getframe(), 0
    while frame is not None:
        frame, count = frame.f_back, count + 1
    return count


def at_depth(depth, fn):
    """``fn()`` called ``depth`` Python frames deeper than the caller."""
    return fn() if depth == 0 else at_depth(depth - 1, fn)


# Node kinds and optional fields that solver programs rarely use, for the comparison with ``ast.dump``.
SYNTAX_SAMPLER = '''\
from __future__ import annotations
import os.path as p, sys
from . import rel
type Pair[T: int = int, *Ts, **P] = tuple[T, T]
@decorator(1, key=None)
async def f[T](a, /, b: int = 0, *args, c=..., d, **kw) -> list[T] | None:
    global g
    async with ctx() as (x, y), other():
        async for i in aiter():
            await i
    x: int
    y = z = -1.5e3 + 2j
    del y[1:2:3], z[::], z[...]
    assert x, "msg \\u00e9 \\"q\\" 'r'"
    h = lambda q=1, *, r: q if r else not q
    try:
        raise ValueError("e") from None
    except* (ValueError, TypeError) as group:
        pass
    else:
        ...
    finally:
        x **= 2
    match x:
        case {"k": [1, *rest], **others} | Point(0, y=_) if rest:
            s = b"\\x00" + f"{x!r:>{width}}" + t"tmpl {x}"
        case [a, b] | (None | True) | -1:
            pass
        case _:
            return
    print(*args, **kw, sep="")
    {k: v for k, v in kw.items() if v}, {s for s in "ab"}, [w async for w in gen()], (g for g in ())
    if (n := len(args)) > 1 and not n or n is not None or 1 < n <= 2:
        x @= 2
    while False:
        break
    else:
        yield x
class C(Base, metaclass=M):
    """doc"""
'''


def solver_programs():
    """Every distinct ``def solution`` program that parses, from the golden fixtures and the test modules."""
    found = set()

    def collect(item):
        if isinstance(item, dict):
            for value in item.values():
                collect(value)
        elif isinstance(item, list):
            for value in item:
                collect(value)
        elif isinstance(item, str) and item.startswith("def solution"):
            found.add(item)

    for path in sorted((ROOT / "tests" / "fixtures" / "goldens").rglob("*.json")):
        collect(json.loads(path.read_text(encoding="utf-8")))
    for path in sorted((ROOT / "tests").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Constant):
                collect(node.value)
    programs = []
    for code in sorted(found):
        try:
            programs.append(ast.parse(code))
        except (SyntaxError, ValueError):  # fragments and deliberately broken programs
            continue
    return programs


class CodeKeyTest(unittest.TestCase):
    def test_code_key_changes_with_new_active_keys(self):  # same code, new evidence is progress
        fp = "f" * 64
        before = code_key(fp, frozenset({KEY_23}), draft())
        self.assertNotEqual(before, code_key(fp, frozenset({KEY_23, KEY_22}), draft()))
        self.assertEqual(before, code_key(fp, frozenset({KEY_23}), draft()))

    def test_code_key_ignores_formatting_but_not_code_claim_needs_or_plan(self):
        fp = "f" * 64
        active = frozenset({KEY_23, KEY_22})
        base = code_key(fp, active, draft())
        reformatted = 'def solution():\n    # a comment\n    return answer(fact("interest_expense", "VJC", 2023),  "ty")\n'
        self.assertEqual(base, code_key(fp, active, draft(code=reformatted)))
        self.assertEqual(base, code_key(fp, frozenset(reversed(sorted(active))), draft()))  # set order irrelevant
        for changed in (code_key("e" * 64, active, draft()),
                        code_key(fp, active, draft(code=GOOD_CODE.replace("2023", "2022"))),
                        code_key(fp, active, draft(value="-1950.26")),
                        code_key(fp, active, draft(unit="trieu")),
                        code_key(fp, active, draft(needs=(("interest_expense", "VJC", 2022),))),
                        code_key(fp, active, draft(needs=(("interest_expense", "VJC", 2023),) * 2))):
            self.assertNotEqual(base, changed)

    def test_unparseable_code_keys_on_the_raw_text(self):
        fp = "f" * 64
        broken = "def solution(:\n    return 1\n"
        key = code_key(fp, frozenset(), draft(code=broken))
        self.assertEqual(key[2], broken)
        self.assertNotEqual(key, code_key(fp, frozenset(), draft(code=broken + " ")))
        self.assertEqual(code_key(fp, frozenset(), draft(code="x = '\0'"))[2], "x = '\0'")  # ValueError from parse

    def test_sandbox_accepted_programs_at_depths_99_100_101_and_deeper_are_normalized(self):  # review M2
        fp = "f" * 64
        for depth, n in ((99, 96), (100, 97), (101, 98), (150, 147), (400, 397), (803, 800)):
            code = nested_code(n)
            with self.subTest(depth=depth):
                self.assertEqual(ast_depth(code), depth)
                self.assertEqual(check_code(code), [])  # the sandbox runs it
                key = code_key(fp, frozenset({KEY_23}), draft(code=code))
                self.assertEqual(key[2], ast.dump(ast.parse(code)))
                self.assertEqual(key[2], nested_dump(n))
                reformatted = code.replace("    return ", "    # a comment\n    return  (\n        ") + "    )  \n"
                self.assertEqual(key, code_key(fp, frozenset({KEY_23}), draft(code=reformatted)))
                for other in (nested_code(n + 1), code.replace("1+1", "1-1", 1), code[:-2] + "2\n"):
                    self.assertNotEqual(key, code_key(fp, frozenset({KEY_23}), draft(code=other)))

    def test_programs_deeper_than_ast_dump_reaches_are_normalized(self):  # review M2
        fp = "f" * 64
        for n in (1, 2, 50, 300):  # the oracle is ast.dump where ast.dump completes
            self.assertEqual(nested_dump(n), ast.dump(ast.parse(nested_code(n))))
        for n in (1000, 3000, 9000):
            code = nested_code(n)
            with self.subTest(n=n):
                self.assertLess(len(code), MAX_CODE_CHARS)
                self.assertIn("code is nested too deeply", [r.reason for r in check_code(code)])  # repairable
                key = code_key(fp, frozenset({KEY_23}), draft(code=code))
                self.assertEqual(key[2], nested_dump(n))
                reformatted = "# note\n" + code.replace("return ", "return  ") + "\n\n"
                self.assertEqual(key, code_key(fp, frozenset({KEY_23}), draft(code=reformatted)))
                for other in (nested_code(n + 1), code[:-2] + "2\n"):
                    self.assertNotEqual(key, code_key(fp, frozenset({KEY_23}), draft(code=other)))

    def test_code_identity_does_not_depend_on_the_callers_stack(self):  # review M2: deterministic identity
        fp = "f" * 64
        deepest = sys.getrecursionlimit() - frames() - 60  # leaves code_key a few frames below the limit
        for n in (50, 98, 150, 400, 690, 990, 3000):
            code = nested_code(n)
            solution = draft(code=code)
            for depth in (0, 300, 600, deepest):
                with self.subTest(n=n, depth=depth):
                    key = at_depth(depth, lambda: code_key(fp, frozenset(), solution))
                    self.assertEqual(key[2], nested_dump(n))

    def test_stack_safe_dump_equals_ast_dump(self):  # existing code-key behaviour for ordinary programs
        trees = [ast.parse(GOOD_CODE), ast.parse(SYNTAX_SAMPLER), *solver_programs()]
        self.assertGreater(len(trees), 50)
        for directory in ("src", "config", "tests"):
            trees += [ast.parse(path.read_text(encoding="utf-8-sig"))
                      for path in sorted((ROOT / directory).rglob("*.py"))]
        for tree in trees:
            self.assertEqual(core._dump_ast(tree), ast.dump(tree))

    def test_ordinary_programs_keep_ast_normalization(self):
        key = code_key("f" * 64, frozenset(), draft())
        self.assertEqual(key[2], ast.dump(ast.parse(GOOD_CODE)))
        shallow = nested_code(50)  # far deeper than any solver program, still normalized
        self.assertEqual(code_key("f" * 64, frozenset(), draft(code=shallow))[2], ast.dump(ast.parse(shallow)))
        self.assertEqual(code_key("f" * 64, frozenset(), draft(code=shallow + "# note\n")),
                         code_key("f" * 64, frozenset(), draft(code=shallow)))

    def test_parse_and_dump_resource_failures_fall_back_but_other_errors_propagate(self):  # as sandbox.check_code
        stages = (("src.agent.orchestrator.ast.parse", (RecursionError, MemoryError, ValueError, SyntaxError)),
                  ("src.agent.orchestrator._dump_ast", (RecursionError, MemoryError, ValueError)))
        for target, errors in stages:
            for error in errors:
                with self.subTest(target=target, error=error), mock.patch(target, side_effect=error("x")):
                    self.assertEqual(code_key("f" * 64, frozenset(), draft())[2], GOOD_CODE)
            with self.subTest(target=target, error=TypeError), mock.patch(target, side_effect=TypeError("x")), \
                    self.assertRaises(TypeError):
                code_key("f" * 64, frozenset(), draft())

    def test_an_int_literal_over_the_digit_limit_keys_on_the_raw_text(self):  # a real dump-stage failure
        limit = sys.get_int_max_str_digits()
        if not limit:
            self.skipTest("int to str conversion is unlimited in this interpreter")
        code = "def solution():\n    return 0x" + "f" * (limit + 1) + "\n"  # parses; its decimal text is too long
        with self.assertRaises(ValueError):
            ast.dump(ast.parse(code))
        self.assertEqual(code_key("f" * 64, frozenset(), draft(code=code))[2], code)

    def test_code_key_is_hashable_and_ordered(self):
        key = code_key("f" * 64, frozenset({KEY_22, KEY_23}), draft())
        self.assertEqual(key[1], (KEY_22, KEY_23))
        self.assertEqual(key[3], ("-1950.25", "ty"))
        self.assertEqual(key[4], (DataNeed("interest_expense", "VJC", 2023, None, "metric"),))
        self.assertEqual(len({key, code_key("f" * 64, frozenset({KEY_23, KEY_22}), draft())}), 1)


# --- decision log ---------------------------------------------------------------------------------------------
class DecisionTest(unittest.TestCase):
    DIGEST = "a" * 64

    def test_record_has_the_p6_fields(self):
        d = Decision(fork="F2", legal=("locate", "solve", "refuse"), action="locate", targets=(KEY_23, KEY_22),
                     decider="llm", valid=False, call=3, digest=self.DIGEST)
        self.assertEqual(d.to_record(), {"fork": "F2", "legal": ["locate", "solve", "refuse"], "action": "locate",
                                         "targets": [list(KEY_23), list(KEY_22)], "decider": "llm", "valid": False,
                                         "call": 3, "digest": self.DIGEST})
        json.dumps(d.to_record())
        python = Decision(fork="F4", legal=("repair", "refuse"), action="repair", targets=None,
                          decider="python_default", valid=True, call=None, digest=self.DIGEST)
        self.assertIsNone(python.to_record()["targets"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            python.action = "refuse"

    def test_invalid_decisions_are_refused(self):
        good = dict(fork="F4", legal=("repair", "refuse"), action="repair", targets=None, decider="python_default",
                    valid=True, call=None, digest=self.DIGEST)
        for bad in ({"fork": "F9"}, {"action": "gather"}, {"action": "replan"},
                    {"legal": ("refuse", "repair")}, {"legal": ("repair",)}, {"legal": ()},
                    {"legal": ("repair", "repair", "refuse")}, {"legal": ["repair", "refuse"]},
                    {"targets": (KEY_23,)}, {"decider": "LLM"}, {"valid": False}, {"valid": 1},
                    {"call": 0}, {"digest": "A" * 64}, {"digest": "a" * 63},
                    {"decider": "llm", "call": None}, {"decider": "llm", "call": -1}, {"decider": "llm", "call": True}):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                Decision(**{**good, **bad})
        locate = dict(good, fork="F2", legal=("locate", "solve", "refuse"), action="locate")
        for bad in ({"targets": None}, {"targets": ()}, {"targets": [KEY_23]}, {"targets": (("x", "VJC", 2023),)},
                    {"targets": (KEY_23, KEY_23)}, {"targets": (("x", "VJC", True, "consolidated"),)}):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                Decision(**{**locate, **bad})


# --- Fixed policy ---------------------------------------------------------------------------------------------
class FixedPolicyTest(unittest.TestCase):
    ELIGIBLE = (KEY_23, KEY_22)

    def test_preference_table(self):
        self.assertEqual(PREFERENCE, {"F0": ("repair_plan", "refuse"), "F1": ("refuse",),
                                      "F2": ("locate", "solve", "refuse"), "F3": ("gather", "repair", "refuse"),
                                      "F4": ("repair", "refuse"), "F5": ("refuse",), "F6": ("repair", "refuse")})

    def test_fixed_policy_follows_the_preference_table(self):  # §9.2, every fork
        policy = FixedPolicy()
        self.assertIsInstance(policy, Policy)
        self.assertEqual(policy.decider, "python_default")
        cases = {
            "F0": (("repair_plan", "refuse"), Choice("repair_plan")),
            "F1": (("replan", "refuse"), Choice("refuse")),
            "F2": (("replan", "locate", "solve", "refuse"), Choice("locate", self.ELIGIBLE)),
            "F3": (("replan", "gather", "repair", "refuse"), Choice("gather")),
            "F4": (("replan", "repair", "refuse"), Choice("repair")),
            "F5": (("replan", "gather", "repair", "refuse"), Choice("refuse")),
            "F6": (("replan", "repair", "refuse"), Choice("repair")),
        }
        for fork, (actions, expected) in cases.items():
            with self.subTest(fork=fork):
                self.assertEqual(policy.choose(fork, actions, {"ignored": True}, self.ELIGIBLE), expected)

    def test_fallbacks_when_the_preferred_action_is_not_legal(self):
        self.assertEqual(default_choice("F0", ("refuse",), ()), Choice("refuse"))
        self.assertEqual(default_choice("F2", ("replan", "solve", "refuse"), self.ELIGIBLE), Choice("solve"))
        self.assertEqual(default_choice("F2", ("refuse",), self.ELIGIBLE), Choice("refuse"))
        self.assertEqual(default_choice("F3", ("replan", "repair", "refuse"), ()), Choice("repair"))
        self.assertEqual(default_choice("F3", ("refuse",), ()), Choice("refuse"))
        self.assertEqual(default_choice("F6", ("refuse",), ()), Choice("refuse"))

    def test_fixed_policy_never_replans(self):
        for fork in FORKS:
            for flags in itertools.product((False, True), repeat=2):
                for b in (budget(), budget(plan_repairs=0, solves=1, gathers=0)):
                    actions = legal_actions(fork, b, gather_needs=flags[0], locate_open=flags[1],
                                            failure_observed=True)
                    with self.subTest(fork=fork, flags=flags, budget=b):
                        choice = default_choice(fork, actions, self.ELIGIBLE)
                        self.assertNotEqual(choice.action, "replan")
                        self.assertIn(choice.action, actions)

    def test_the_default_choice_is_deterministic_and_keeps_the_eligible_order(self):
        reversed_eligible = tuple(reversed(self.ELIGIBLE))
        choices = {default_choice("F2", ("locate", "solve", "refuse"), reversed_eligible) for _ in range(3)}
        self.assertEqual(choices, {Choice("locate", reversed_eligible)})

    def test_invalid_inputs_are_refused(self):
        for fork, actions, eligible in (("F9", ("refuse",), ()), ("F2", ("solve",), ()),
                                        ("F2", ("refuse", "solve"), ()), ("F2", ("fly", "refuse"), ()),
                                        ("F2", ["solve", "refuse"], ()),
                                        ("F2", ("locate", "solve", "refuse"), ())):  # locate needs targets
            with self.subTest(fork=fork, actions=actions, eligible=eligible), \
                    self.assertRaises((TypeError, ValueError)):
                default_choice(fork, actions, eligible)

    def test_choice_validation(self):
        self.assertEqual(Choice("solve").targets, None)
        for bad in (dict(action="fly"), dict(action="solve", targets=(KEY_23,)), dict(action="locate", targets=()),
                    dict(action="locate", targets=[KEY_23]), dict(action="locate", targets=None)):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                Choice(**bad)


# --- observation (O1) ----------------------------------------------------------------------------------------
SECRET_VALUE = Decimal("-1950254000000")
SECRETS = ("1.950.254", "1950254", "Chi phí lãi vay", "def solution", "agreement:", "-1950.25",
           "trang 12", "chunk-secret", "BẢNG CÂN ĐỐI")


# The registries the observation projects need identifiers against: the metric catalog, the ticker registry, the
# plan's authorized keys ``A`` and the effective context ``C`` (whose years the question already states).
AUTHORIZED = frozenset({KEY_23, KEY_22})
EFFECTIVE = EffectiveContext(tickers=frozenset({"VJC"}), years=frozenset({2023, 2022}), intervals=(),
                             metrics=frozenset({"interest_expense"}), scopes=frozenset({"consolidated"}),
                             periods=frozenset())
RECOGNIZED = dict(tree=tree, templates=templates, authorized=AUTHORIZED, context=EFFECTIVE)


def leaf(leaf_id="interest_expense", year=2023, outcome="NotFound", reason="no_matching_row",
         warnings=("variant_outcome:VJC23C:not_found",), tool="extractor"):
    return LeafLog(leaf_id, "VJC", year, "consolidated", outcome, reason, SECRET_VALUE, "chunk-secret", "VJC23C",
                   12, "Chi phí lãi vay", tool, warnings)


def fixture_observation(fork="F4", legal_=("replan", "repair", "refuse")):
    active = query_plan(sq("q1", **SQ_A), sq("q2", **SQ_B),
                        relationships=[{"kind": "compare", "subquery_ids": ["q1", "q2"], "description": None}])
    mappings = (MetricMapping("q1", "interest_expense", "catalog"), MetricMapping("q2", None, "unmapped"))
    need = DataNeed("interest_expense", "VJC", 2022, None, "metric")
    other = DataNeed("net_revenue", "ACB", 2023, "separate", "fact")
    classification = Classification(fork="F4", rerun=False, activate=frozenset(),
                                    invalid=((other, "helper_node"),), unmet=(need,),
                                    unmet_logs=(leaf(year=2022),), ungathered=(need,), unauthorized=(other,))
    execution = Execution("gates_failed", ("agreement: claimed -1950.25 but computed -1.950.254 tỷ",
                                           "formula: Chi phí lãi vay def solution"),
                          None, ("agreement", "formula"), ("net_revenue", "interest_expense"))
    attempts = (AttemptView(1, "gates_failed", execution, classification, repeated=False),
                AttemptView(2, "malformed", None, None, repeated=True))
    return observation(question="So sánh lãi vay của VJC năm 2023 và 2022?",
                       plans=(PlanView("superseded", "no_progress", True), PlanView("active", None, False)),
                       plan=active, mappings=mappings, named_metrics=frozenset({"interest_expense", "net_revenue"}),
                       unmet=(("q1", leaf()), (None, leaf(year=2022, outcome="Ambiguous", reason="multiple_rows"))),
                       targets=((KEY_23, 2), (KEY_22, 1)), remaining=2, attempts=attempts,
                       g1_dropped=(("net_revenue", "ACB", 2023, "separate"),), fork=fork, legal=legal_,
                       budget=budget(plan_repairs=0, solves=2), **RECOGNIZED)


class ObservationTest(unittest.TestCase):
    def test_observation_has_exactly_the_o1_fields(self):
        obs = fixture_observation()
        self.assertEqual(set(obs), {"question", "plans", "subqueries", "unmet", "locator", "attempts", "g1_dropped",
                                    "fork", "legal", "budgets"})
        self.assertEqual(obs["plans"], [{"version": 0, "status": "superseded", "reason": "no_progress",
                                         "no_progress": True},
                                        {"version": 1, "status": "active", "reason": None, "no_progress": False}])
        self.assertEqual(obs["subqueries"][0], {"id": "q1", "ticker": "VJC", "year": 2023, "scope": None,
                                                "period": None, "node": "interest_expense", "how": "catalog"})
        self.assertEqual(obs["subqueries"][1]["how"], "unmapped")
        self.assertIsNone(obs["subqueries"][1]["node"])
        self.assertEqual(obs["unmet"][0], {"subquery": "q1", "leaf": "interest_expense", "ticker": "VJC",
                                           "year": 2023, "scope": "consolidated", "outcome": "NotFound",
                                           "reason": "no_matching_row",
                                           "warnings": ["variant_outcome:VJC23C:not_found"], "tool": "extractor"})
        self.assertIsNone(obs["unmet"][1]["subquery"])
        self.assertEqual(obs["locator"], {"targets": [
            {"index": 0, "leaf": "interest_expense", "ticker": "VJC", "year": 2023, "scope": "consolidated",
             "invocations": 2},
            {"index": 1, "leaf": "interest_expense", "ticker": "VJC", "year": 2022, "scope": "consolidated",
             "invocations": 1}], "demand": 3, "remaining": 2})
        first, second = obs["attempts"]
        self.assertEqual(first, {"number": 1, "outcome": "gates_failed", "gate_codes": ["agreement", "formula"],
                                 "named_metrics": ["interest_expense", "net_revenue"],
                                 "metrics_used": ["interest_expense", "net_revenue"],
                                 "invalid": [{"node": "net_revenue", "ticker": "ACB", "year": 2023,
                                              "scope": "separate", "helper": "fact", "check": "helper_node"}],
                                 "ungathered": [{"node": "interest_expense", "ticker": "VJC", "year": 2022,
                                                 "scope": None, "helper": "metric"}],
                                 "unauthorized": [{"node": "net_revenue", "ticker": "ACB", "year": 2023,
                                                   "scope": "separate", "helper": "fact"}],
                                 "repeated": False})
        self.assertEqual(second, {"number": 2, "outcome": "malformed", "gate_codes": [],
                                  "named_metrics": ["interest_expense", "net_revenue"], "metrics_used": [],
                                  "invalid": [], "ungathered": [], "unauthorized": [], "repeated": True})
        self.assertEqual(obs["g1_dropped"],
                         [{"node": "net_revenue", "ticker": "ACB", "year": 2023, "scope": "separate"}])
        self.assertEqual((obs["fork"], obs["legal"]), ("F4", ["replan", "repair", "refuse"]))
        self.assertEqual(obs["budgets"], {"used": {"plan_repairs": 0, "replans": 0, "solves": 0, "gathers": 0},
                                          "left": {"plan_repairs": 0, "replans": 1, "solves": 2, "gathers": 2}})

    def test_observation_never_contains_values_labels_code_or_messages(self):
        text = render(fixture_observation())
        for secret in SECRETS:
            with self.subTest(secret=secret):
                self.assertNotIn(secret, text)

    def test_solver_need_metadata_cannot_carry_values_into_o1(self):  # review M1, end to end
        """The reviewer's path: the solver schema, precheck, a sandbox data failure, the classifier, O1, render."""
        reply = json.dumps({
            "code": 'def solution():\n    return answer(fact("interest_expense", "VJC", 1950254), "ty")\n',
            "claimed_value": "-1950.25", "claimed_unit": "ty",
            "needs": [{"node_id": "interest_expense", "ticker": "1.950.254", "year": 2023, "helper": "fact"},
                      {"node_id": "interest_expense", "ticker": "VJC", "year": 1950254, "helper": "fact"},
                      {"node_id": "interest_expense", "ticker": "VJC", "year": 2023, "helper": "fact"}]})
        solution = SolutionDraft.model_validate_json(reply)  # the schema accepts any str ticker and int year
        claimed, claim_problems, blocking = precheck(solution, tree)
        self.assertEqual(blocking, ())  # the node is known, so nothing blocks
        g = gatherer("23")
        run = execute(solution, claimed, claim_problems, tree, g.facts, EXEC_CONTEXT)
        self.assertEqual(run.kind, "data_failure")
        needs = declared_needs(solution)
        classification = classify(needs, g, frozenset(), AUTHORIZED, tree, templates, EXEC_CONTEXT)
        self.assertEqual(classification.invalid, ((needs[0], "applicability"),))  # raw needs kept internally
        self.assertEqual(classification.unauthorized, (needs[1],))
        self.assertEqual(classification.ungathered, (needs[2],))
        obs = observation(question="Chi phí lãi vay của VJC năm 2023?", plans=(PlanView("active", None, False),),
                          plan=query_plan(sq("q1", **SQ_A), operation="lookup"),
                          mappings=(MetricMapping("q1", "interest_expense", "catalog"),),
                          named_metrics=frozenset({"interest_expense"}), unmet=(), targets=(), remaining=6,
                          attempts=(AttemptView(1, "data_failure", run, classification, False),), g1_dropped=(),
                          fork="F4", legal=("repair", "refuse"), budget=budget(), **RECOGNIZED)
        text = render(obs)
        for secret in ("1950254", "1.950.254", "-1950.25", "def solution"):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, text)
        attempt = obs["attempts"][0]  # the policy still sees what failed, where, and why
        self.assertEqual(attempt["invalid"], [{"node": "interest_expense", "ticker": UNRECOGNIZED, "year": 2023,
                                               "scope": None, "helper": "fact", "check": "applicability"}])
        self.assertEqual(attempt["unauthorized"], [{"node": "interest_expense", "ticker": "VJC",
                                                    "year": UNRECOGNIZED, "scope": None, "helper": "fact"}])
        self.assertEqual(attempt["ungathered"], [{"node": "interest_expense", "ticker": "VJC", "year": 2023,
                                                  "scope": None, "helper": "fact"}])
        self.assertEqual(attempt["outcome"], "data_failure")

    def test_unrecognized_identifiers_are_projected_in_every_need_field(self):  # review M1
        known = DataNeed("interest_expense", "VJC", 2023, "consolidated", "fact")
        spaced = DataNeed("interest_expense", " vjc ", 2022, None, "avg_balance")  # the registry's normalization
        node = DataNeed("x1950254", "VJC", 2023, None, "metric")
        ticker = DataNeed("interest_expense", "1.950.254", 2023, None, "fact")
        year = DataNeed("interest_expense", "VJC", 1950254, None, "fact")
        shape = DataNeed("interest_expense", "VJC", 2023, "s1950254", "h1950254")  # outside the schema literals
        classification = Classification(fork="F4", rerun=False, activate=frozenset(),
                                        invalid=((node, "applicability"), (ticker, "applicability"),
                                                 (known, "helper_node")),
                                        unmet=(), unmet_logs=(), ungathered=(known, spaced), unauthorized=(year, shape))
        gates = Execution("gates_failed", (), None, ("agreement",), ("interest_expense", "x1950254"))
        attempts = (AttemptView(1, "data_failure", Execution("data_failure", (), None, (), ()), classification, False),
                    AttemptView(2, "gates_failed", gates, None, False))
        obs = observation(question="q", plans=(PlanView("active", None, False),), plan=query_plan(sq("q1", **SQ_A)),
                          mappings=(MetricMapping("q1", "interest_expense", "catalog"),),
                          named_metrics=frozenset({"interest_expense", "n1950254"}),
                          unmet=(("q1", leaf()), (None, leaf(leaf_id="l1950254", year=1950254))),
                          targets=(), remaining=6, attempts=attempts, g1_dropped=(), fork="F4",
                          legal=("repair", "refuse"), budget=budget(), **RECOGNIZED)
        self.assertNotIn("1950254", render(obs))
        first, second = obs["attempts"]
        u = UNRECOGNIZED
        self.assertEqual(first["invalid"], [
            {"node": u, "ticker": "VJC", "year": 2023, "scope": None, "helper": "metric", "check": "applicability"},
            {"node": "interest_expense", "ticker": u, "year": 2023, "scope": None, "helper": "fact",
             "check": "applicability"},
            {"node": "interest_expense", "ticker": "VJC", "year": 2023, "scope": "consolidated", "helper": "fact",
             "check": "helper_node"}])
        self.assertEqual(first["ungathered"], [
            {"node": "interest_expense", "ticker": "VJC", "year": 2023, "scope": "consolidated", "helper": "fact"},
            {"node": "interest_expense", "ticker": "VJC", "year": 2022, "scope": None, "helper": "avg_balance"}])
        self.assertEqual(first["unauthorized"], [
            {"node": "interest_expense", "ticker": "VJC", "year": u, "scope": None, "helper": "fact"},
            {"node": "interest_expense", "ticker": "VJC", "year": 2023, "scope": u, "helper": u}])
        self.assertEqual(first["named_metrics"], sorted([u, "interest_expense"]))
        self.assertEqual(second["metrics_used"], sorted([u, "interest_expense"]))
        self.assertEqual(second["gate_codes"], ["agreement"])
        self.assertEqual([(e["leaf"], e["ticker"], e["year"]) for e in obs["unmet"]],
                         [("interest_expense", "VJC", 2023), (u, "VJC", u)])
        self.assertEqual(obs["unmet"][1]["reason"], "no_matching_row")  # failure information is kept

    def test_recognized_years_come_from_the_authorized_keys_and_the_question_context(self):  # review M1
        need = lambda y: DataNeed("interest_expense", "VJC", y, None, "fact")
        classification = Classification(fork="F4", rerun=False, activate=frozenset(), invalid=(), unmet=(),
                                        unmet_logs=(), ungathered=(), unauthorized=(need(2021), need(2020), need(2022)))
        context = dataclasses.replace(EFFECTIVE, years=frozenset({2021}))  # stated by the question, not in A
        obs = observation(question="q", plans=(), plan=None, mappings=(), named_metrics=frozenset(), unmet=(),
                          targets=(), remaining=6,
                          attempts=(AttemptView(1, "blocked", None, classification, False),), g1_dropped=(),
                          fork="F0", legal=("refuse",), budget=budget(),
                          **{**RECOGNIZED, "authorized": frozenset({KEY_22}), "context": context})
        self.assertEqual([n["year"] for n in obs["attempts"][0]["unauthorized"]], [2021, UNRECOGNIZED, 2022])  # 2022 from A only
        stated = dataclasses.replace(EFFECTIVE, years=frozenset(), intervals=((2019, 2020),))  # "2019-2020"
        obs = observation(question="q", plans=(), plan=None, mappings=(), named_metrics=frozenset(), unmet=(),
                          targets=(), remaining=6,
                          attempts=(AttemptView(1, "blocked", None, classification, False),), g1_dropped=(),
                          fork="F0", legal=("refuse",), budget=budget(),
                          **{**RECOGNIZED, "authorized": frozenset({KEY_22}), "context": stated})
        self.assertEqual([n["year"] for n in obs["attempts"][0]["unauthorized"]], [UNRECOGNIZED, 2020, 2022])

    def test_render_is_canonical_json_and_digest_its_sha256(self):
        obs = fixture_observation()
        text = render(obs)
        self.assertEqual(text, json.dumps(obs, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
        self.assertEqual(json.loads(text), obs)
        self.assertEqual(digest(obs), hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertIn("lãi vay", text)  # ensure_ascii=False: the question keeps its letters

    def test_digest_changes_with_the_observation(self):
        self.assertNotEqual(digest(fixture_observation()), digest(fixture_observation(fork="F6")))

    def test_digest_is_stable_across_hash_seeds(self):
        expected = digest(fixture_observation())
        script = "from tests.test_agent_orchestrator import fixture_observation\n" \
                 "from src.agent.policy import digest\nprint(digest(fixture_observation()))\n"
        for seed in ("1", "987", "4242"):
            env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.pathsep.join(("src", "."))}
            out = subprocess.run([sys.executable, "-X", "utf8", "-c", script], cwd=ROOT, env=env, check=True,
                                 capture_output=True, text=True).stdout.strip()
            with self.subTest(seed=seed):
                self.assertEqual(out, expected)

    def test_observation_does_not_change_its_inputs(self):
        b = budget(plan_repairs=0, solves=2)
        before = dataclasses.asdict(b), b.used()
        observation(question="q", plans=(PlanView("active", None, False),), plan=query_plan(sq("q1", **SQ_A)),
                    mappings=(MetricMapping("q1", "interest_expense", "catalog"),), named_metrics=frozenset(),
                    unmet=(), targets=(), remaining=6, attempts=(), g1_dropped=(), fork="F2",
                    legal=("solve", "refuse"), budget=b, **RECOGNIZED)
        self.assertEqual((dataclasses.asdict(b), b.used()), before)

    def test_invalid_observation_inputs_are_refused(self):
        base = dict(question="q", plans=(PlanView("active", None, False),), plan=query_plan(sq("q1", **SQ_A)),
                    mappings=(MetricMapping("q1", "interest_expense", "catalog"),), named_metrics=frozenset(),
                    unmet=(), targets=(), remaining=6, attempts=(), g1_dropped=(), fork="F2",
                    legal=("solve", "refuse"), budget=budget(), **RECOGNIZED)
        bad_check = Classification(fork="F4", rerun=False, activate=frozenset(),
                                   invalid=((DataNeed("interest_expense", "VJC", 2023), "1950254"),), unmet=(),
                                   unmet_logs=(), ungathered=(), unauthorized=())
        for bad in ({"attempts": (AttemptView(1, "blocked", None, bad_check, False),)},  # an unknown check code
                    {"tree": None}, {"templates": {"VJC": "corporate"}}, {"authorized": {KEY_23}},
                    {"authorized": frozenset({("interest_expense", "VJC", "2023", "consolidated")})},
                    {"context": None}, {"fork": "F7"}, {"legal": ("refuse", "solve")}, {"legal": ("solve",)},
                    {"remaining": -1}, {"remaining": True}, {"targets": ((KEY_23, 0),)}, {"targets": ((KEY_23, True),)},
                    {"targets": ((KEY_23, 1), (KEY_23, 1))}, {"budget": {"solves": 1}},
                    {"mappings": (MetricMapping("q9", "interest_expense", "catalog"),)},
                    {"plans": (PlanView("active", None, False), PlanView("active", None, False))},
                    {"plans": (PlanView("superseded", "x", False),)}):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                observation(**{**base, **bad})

    def test_plan_and_attempt_views_are_validated(self):
        for bad in (("pending", None, False), ("active", None, 0)):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                PlanView(*bad)
        execution = Execution("gates_failed", (), None, ("agreement",), ())
        for bad in ((1, "passed", execution, None, False),  # outcome must be the execution's kind
                    (1, "gates_failed", None, None, False),  # an execution kind needs its execution
                    (1, "malformed", execution, None, False), (1, "exploded", None, None, False),
                    (0, "malformed", None, None, False), (True, "malformed", None, None, False),
                    (1, "malformed", None, None, "no")):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                AttemptView(*bad)


if __name__ == "__main__":
    unittest.main()
