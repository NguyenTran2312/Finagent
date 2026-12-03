"""``AdaptiveAgent`` with the Fixed policy (plan Task 11; spec §4-§9, §11.4-§11.8).

Every LLM reply is scripted and every store is in memory. Replans are driven by a scripted test policy (decider
``python_default``), because Fixed itself never replans (§9.2). Where the validator would reject the plan a replan
test needs, a scripted paraphraser supplies it as a validated plan, with the context the validator accepted for
the question.
"""

import dataclasses
import json
import types
import unittest
from unittest import mock

from config.settings import OrchestratorConfig
from src.agent import adaptive as adaptive_module
from src.agent.adaptive import AdaptiveAgent
from src.agent.evidence import Classification
from src.agent.agent import ReasoningAgent, _unmapped_lines
from src.agent.experiment import experiment_config
from src.agent.gather import Gatherer
from src.agent.llm import CountingLlm, LlmUnavailable
from src.agent.metrics import MetricChoice, MetricChoices, MetricMapping
from src.agent.orchestrator import FORKS, Budget, fork_bound, legal_actions
from src.agent.policy import UNRECOGNIZED, Choice, FixedPolicy, OrchestratorInvalid, default_choice
from src.agent.solver import UNDECLARED_DATA, NeedModel, SolutionDraft, data_failure_fields
from src.agent.types import AgentRun, DataNeed
from src.calculation.sandbox import ExecutionFailure
from src.extraction.extractor import LeafExtractor
from src.extraction.llm_fallback import PointerAnswer
from src.extraction.retrieval import RankedTable
from src.query_paraphrase import QueryParaphraser, QueryPlan
from src.query_paraphrase.schemas import ParaphraseResult, ValidationIssue
from src.query_paraphrase.validator import AcceptedContext
from tests.agent_fixtures import ScriptedLlm
from tests.extraction_fixtures import ACB_BS_2022, record
from tests.golden_harness import FIXTURE_ORCHESTRATOR, SCENARIOS, RecordingLlm, adaptive_agent, run_scenario
from tests.test_agent_experiment import BAD_YEAR_PLAN, CHANGE_CODE, CHANGE_PLAN, Q_CHANGE
from tests.test_agent_gather import CountingStore
from tests.test_extraction_extractor import (
    VARIANTS,
    CountingRetriever,
    default_store,
    doc,
    is_rows,
    is_table,
    ranks_first_variant,
    store_of,
    templates,
    tree,
    variant_store,
)
from tests.test_query_validation import REGISTRY, SETTINGS, plan, sq

FIXED = experiment_config("fixed_adaptive_rag")
ADVANCED = experiment_config("advanced_rag")
FIXED_ORCH = OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1)
NOT_PRESENT = PointerAnswer(status="not_present", pointer=None)
USED_NONE = {"plan_repairs": 0, "replans": 0, "solves": 0, "gathers": 0}

# --- one lookup, VJC interest expense 2023 (Found in default_store) ---------------------------------------
Q_LOOKUP = "Chi phí lãi vay năm 2023 của VJC là bao nhiêu tỷ đồng?"
LOOKUP_PLAN = QueryPlan.model_validate(plan(
    Q_LOOKUP, sq(ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng")))
IE23 = NeedModel(node_id="interest_expense", ticker="VJC", year=2023)
IE22 = NeedModel(node_id="interest_expense", ticker="VJC", year=2022)
IE_2023_CODE = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
IE_2022_CODE = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2022), "ty")\n'
IE_2023_VALUE = "-1950.254195864"
IE_KEY = ("interest_expense", "VJC", 2023, "consolidated")
IE_2022_KEY = ("interest_expense", "VJC", 2022, "consolidated")

# --- two targets of one group: interest expense and COGS, VJC 2023 ------------------------------------------
Q_TWO = "Chi phí lãi vay và giá vốn hàng bán của VJC năm 2023 là bao nhiêu tỷ đồng?"
TWO_PLAN = QueryPlan.model_validate(plan(
    Q_TWO, sq("q1", ticker="VJC", year=2023, metric="interest_expense", unit="tỷ đồng"),
    sq("q2", ticker="VJC", year=2023, metric="cost_of_goods_sold", unit="tỷ đồng")))
IE_ONLY_PLAN = QueryPlan.model_validate(plan(  # the validator rejects it (missing_metric): scripted only
    Q_TWO, sq("q1", ticker="VJC", year=2023, metric="interest_expense", unit="tỷ đồng")))
COGS_KEY = ("cost_of_goods_sold", "VJC", 2023, "consolidated")
D1, D2, D3 = "VJC23C", "VJC23C1", "VJC23C2"

# --- change 2023 vs 2022 (both Found in default_store) ------------------------------------------------------
CHANGE_VALUE = "-566.612950291"
CHANGE_ALT = QueryPlan.model_validate(plan(
    Q_CHANGE,
    sq("q1", ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng",
       question="Chi phí lãi vay VJC 2023?"),
    sq("q2", ticker="VJC", year=2022, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng"),
    operation="calculate", relationships=[{"kind": "calculate", "subquery_ids": ["q1", "q2"], "description": None}]))

# --- ACB total assets 2022, a closing leaf: A also holds the 2021 closing key (§6.1 pass 3) -----------------
Q_ACB = "Tổng tài sản của ACB năm 2022 là bao nhiêu tỷ đồng?"
ACB_PLAN = QueryPlan.model_validate(plan(Q_ACB, sq(ticker="ACB", year=2022, metric="total_assets", unit="tỷ đồng")))
ACB_ALT = QueryPlan.model_validate(plan(Q_ACB, sq(ticker="ACB", year=2022, metric="total_assets", unit="tỷ đồng",
                                                  question="Tổng tài sản ACB 2022?")))
ACB_TWO_YEARS = QueryPlan.model_validate(plan(  # the validator rejects it (invented_year): scripted only
    Q_ACB, sq("q1", ticker="ACB", year=2022, metric="total_assets", unit="tỷ đồng"),
    sq("q2", ticker="ACB", year=2021, metric="total_assets", unit="tỷ đồng")))
TA22 = NeedModel(node_id="total_assets", ticker="ACB", year=2022)
AVG_NEED = NeedModel(node_id="total_assets", ticker="ACB", year=2022, helper="avg_balance")
TA_CODE = 'def solution():\n    return answer(metric("total_assets", "ACB", 2022), "ty")\n'
AVG_CODE = 'def solution():\n    return answer(avg_balance("total_assets", "ACB", 2022), "ty")\n'
AVG_VALUE = "567822.5645"
TA_VALUE = "607875.185"
ACB_RANKING = {(2022, "total_assets"): (RankedTable("ACB22C:table:2", 1),)}

# --- follow-up inheriting ticker and metric through context_refs (§6.3) -------------------------------------
Q_FOLLOW = "Còn năm 2023?"
FOLLOW_HISTORY = [{"question": "Doanh thu VJC năm 2022 là bao nhiêu?", "answer": "Khoảng 40.000 tỷ đồng."}]
FOLLOW_PLAN = QueryPlan.model_validate(plan(
    Q_FOLLOW, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0})))
FOLLOW_ALT = QueryPlan.model_validate(plan(
    Q_FOLLOW, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0},
                 question="Doanh thu thuần VJC 2023?")))
REVENUE_CODE = 'def solution():\n    return answer(fact("net_revenue", "VJC", 2023), "ty")\n'
REVENUE_NEED = NeedModel(node_id="net_revenue", ticker="VJC", year=2023)

Q_UNMAPPED = "Chỉ số hạnh phúc của VJC năm 2023 là bao nhiêu?"
UNMAPPED_PLAN = QueryPlan.model_validate(plan(Q_UNMAPPED, sq(ticker="VJC", year=2023, metric_text="chỉ số hạnh phúc")))
NO_CHOICE = MetricChoices(choices=[MetricChoice(subquery_id="q1")])
Q_2021 = "Chi phí lãi vay năm 2021 của VJC là bao nhiêu tỷ đồng?"
PLAN_2021 = QueryPlan.model_validate(plan(
    Q_2021, sq(ticker="VJC", year=2021, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng")))
CODE_2021 = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2021), "ty")\n'
IE21 = NeedModel(node_id="interest_expense", ticker="VJC", year=2021)

# --- gross profit VJC 2023: satisfiable through net_revenue − |COGS| while gross_profit_reported is NotFound in
# three documents, so F2 opens on locator demand alone (no unresolved failure) -------------------------------
Q_GP = "Lợi nhuận gộp năm 2023 của VJC là bao nhiêu tỷ đồng?"
GP_PLAN = QueryPlan.model_validate(plan(
    Q_GP, sq(ticker="VJC", year=2023, metric="gross_profit", metric_text="lợi nhuận gộp", unit="tỷ đồng")))
GP_CODE = 'def solution():\n    return answer(metric("gross_profit", "VJC", 2023), "ty")\n'
GP_NEED = NeedModel(node_id="gross_profit", ticker="VJC", year=2023)
GP_VALUE = "10340.62"
GP_KEY = ("gross_profit_reported", "VJC", 2023, "consolidated")
CAP2 = dataclasses.replace(FIXED, max_locator_calls=2)
LLM_ORCH = OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1)


def sol(code, value, *needs, unit="ty"):
    return SolutionDraft(code=code, claimed_value=value, claimed_unit=unit, needs=list(needs))


def issue(code="x", message="problem"):
    return ValidationIssue(code=code, message=message, subquery_id=None)


INVALID = ParaphraseResult(status="invalid", plan=None, issues=[issue()])
UNAVAILABLE = ParaphraseResult(status="unavailable", plan=None, issues=[issue()])
CLARIFY = ParaphraseResult(status="needs_clarification", plan=None, issues=[issue()])


def blank_prior_store():
    """ACB 2022 balance sheet without its 2021 column: total assets 2021 is NotFound, with a document."""
    rows = [row[:4] for row in ACB_BS_2022]
    return store_of((doc("ACB22C", 2022, ticker="ACB"), [record("ACB22C", 2, 7, rows, kind="balance_sheet")]))


def prior_missing_store():
    """VJC 2023 with interest expense and no 2022 column; VJC 2022 has a report without it (NotFound, with a
    document, so a snapshot)."""
    return store_of((doc("VJC23C", 2023), [is_table("VJC23C", [row[:4] for row in is_rows(2023)])]),
                    (doc("VJC22C", 2022), [is_table("VJC22C", is_rows(2022, interest=False))]))


def locator_store():
    return store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False))]))


def gross_profit_store(oversized=False):
    """Three scope variants of VJC 2023 with net revenue and COGS but no gross-profit row (code 20). With
    ``oversized``, a 13,000-character row makes every table too large for the locator prompt (12,000)."""
    rows = is_rows(2023, interest=False) + [["11", "Giá vốn hàng bán", "30", "(48.000.000.000.000)",
                                             "(35.000.000.000.000)"]]
    if oversized:
        rows.append(["", "x" * 13000, "", "", ""])
    return store_of(*((doc(d, 2023, variant=v), [is_table(d, rows)]) for d, v in zip(VARIANTS, (None, 1, 2))))


class SpyLocator:
    """Between the extractor and the Gatherer's CappedLocator: records each invocation the cap let through."""

    def __init__(self, capped, calls):
        self._capped, self._calls = capped, calls

    def locate(self, leaf, request, role, views):
        before = self._capped.calls
        result = self._capped.locate(leaf, request, role, views)
        if self._capped.calls > before:
            self._calls.append((leaf.id, views[0].record.doc_id))
        return result


class ScriptedPolicy:
    """Takes the scripted ``(fork, action)`` pairs in order, else the Fixed default; records every consultation."""

    decider = "python_default"

    def __init__(self, *script):
        self.script = list(script)
        self.seen = []

    def choose(self, fork, legal, observation, eligible):
        self.seen.append((fork, legal, observation, eligible))
        if self.script and self.script[0][0] == fork:
            _, action = self.script.pop(0)
            return Choice(action, tuple(eligible) if action == "locate" else None)
        return default_choice(fork, legal, eligible)


class ScriptedLlmPolicy:
    """An offline ``llm`` decider double (no model, no prompt): each consultation takes the next scripted step,
    ``(action, reasks)`` for a valid reply after ``reasks`` re-asks, ``("invalid", calls)`` for an output that
    stayed invalid after ``calls`` decision calls, or ``("unavailable", calls)`` for a provider failure on the
    ``calls``-th call. ``calls`` is its decision-call counter (``Policy`` contract)."""

    decider = "llm"

    def __init__(self, *script):
        self.script = list(script)
        self.seen = []
        self.calls = 0

    def choose(self, fork, legal, observation, eligible):
        self.seen.append((fork, legal))
        action, n = self.script.pop(0)
        if action == "invalid":
            self.calls += n
            raise OrchestratorInvalid(n)
        if action == "unavailable":
            self.calls += n
            raise LlmUnavailable("TimeoutError")
        self.calls += 1 + n
        return Choice(action, tuple(eligible) if action == "locate" else None, reasks=n)


class ScriptedParaphraser:
    """Replays paraphrase results (a QueryPlan is a valid result). ``accepted_context`` is the validator's for the
    plan; for a scripted plan the validator rejects, the context it accepts for ``base``; ``contexts`` overrides."""

    def __init__(self, real, base, *results, contexts=None):
        self._real, self._base, self._results = real, base, list(results)
        self._contexts = contexts or {}
        self.feedback = []

    def paraphrase(self, question, qa_history=None, *, feedback=None):
        self.feedback.append(feedback)
        result = self._results.pop(0)
        return ParaphraseResult(status="valid", plan=result) if isinstance(result, QueryPlan) else result

    def accepted_context(self, question, qa_history, query_plan):
        key = query_plan.model_dump_json()
        if key in self._contexts:
            return self._contexts[key]
        return (self._real.accepted_context(question, qa_history, query_plan)
                or self._real.accepted_context(question, qa_history, self._base))


def build(*replies, store=None, config=FIXED, orchestrator=FIXED_ORCH, policy=None, paraphraser=None,
          retriever=None, retrieval_calls=None, legacy=False):
    recording = RecordingLlm(ScriptedLlm(*replies))
    llm = CountingLlm(recording)
    counting = CountingStore(store if store is not None else default_store())
    invocations = []

    def factory(locator):
        spy = None if locator is None else SpyLocator(locator, invocations)
        return LeafExtractor(counting, tree, templates, fallback=spy, retriever=retriever)

    real = QueryParaphraser(lambda p: llm(p, QueryPlan), registry=REGISTRY, settings=SETTINGS,
                            provider_errors=(LlmUnavailable,))
    para = paraphraser(real) if paraphraser is not None else real
    if legacy:
        agent = ReasoningAgent(para, tree, templates, factory, llm, config)
    else:
        agent = AdaptiveAgent(para, tree, templates, factory, llm, config, orchestrator, semantic=None,
                              policy=policy if policy is not None else FixedPolicy(), retrieval_calls=retrieval_calls)
    return types.SimpleNamespace(agent=agent, calls=recording.calls, invocations=invocations, store=counting,
                                 paraphraser=para)


def schemas(h):
    return [name for name, _ in h.calls]


def forks(run):
    return [(d["fork"], d["action"]) for d in run.orchestration["decisions"]]


def solves(run):
    return [e.data["number"] for e in run.events if e.kind == "solve"]


def tool(run, key):
    (log,) = [l for l in run.evidence if (l.leaf_id, l.ticker, l.year, l.scope) == key]
    return log.tool


def gather_cost(store, needs, answers):
    """Sessions and retrieval calls of one deterministic initial gather of ``needs``."""
    counting, retriever = CountingStore(store), CountingRetriever(answers)
    factory = lambda loc: LeafExtractor(counting, tree, templates, fallback=loc, retriever=retriever)
    Gatherer(tree, templates, factory, None, 6, "consolidated", defer_locator=True).gather(needs)
    return counting.sessions, len(retriever.calls)


class RecordingGatherer(Gatherer):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.discarded = []
        RecordingGatherer.instances.append(self)

    def discard_deferred(self):
        self.discarded.append(self.deferred_keys())
        super().discard_deferred()


class ConstructionTest(unittest.TestCase):
    def test_policy_must_match_the_orchestrator_config(self):
        with self.assertRaisesRegex(ValueError, "decider"):
            build(orchestrator=OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1))
        with self.assertRaises(TypeError):
            build(orchestrator={"policy": "python_default"})
        with self.assertRaises(TypeError):
            build(policy=types.SimpleNamespace(decider="python_default"))  # no choose()
        with self.assertRaises(TypeError):
            build(retrieval_calls=3)

    def test_agent_run_gains_orchestration_last_and_none_for_legacy(self):
        fields = dataclasses.fields(AgentRun)
        self.assertEqual((fields[-1].name, fields[-1].default), ("orchestration", None))
        run = build(LOOKUP_PLAN, sol(IE_2023_CODE, "-1950.25", IE23), config=ADVANCED, legacy=True).agent.run(Q_LOOKUP)
        self.assertEqual(run.status, "answered")
        self.assertIsNone(run.orchestration)

    def test_unmapped_lines_is_the_legacy_detail(self):
        query_plan = QueryPlan.model_validate(plan(
            Q_UNMAPPED, sq("q1", ticker="VJC", year=2023, metric_text="chỉ số hạnh phúc"),
            sq("q2", ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay"),
            sq("q3", ticker="VJC", year=2023, metric="customer_deposits")))
        mappings = (MetricMapping("q1", None, "unmapped"), MetricMapping("q2", "interest_expense", "catalog"),
                    MetricMapping("q3", None, "inapplicable"))
        self.assertEqual(_unmapped_lines(query_plan, mappings, templates), [
            "q1: chỉ số hạnh phúc",
            "q3: customer_deposits — chỉ tiêu không áp dụng cho mẫu báo cáo corporate"])

    def test_harness_fixture_orchestrators_are_literal(self):
        self.assertEqual(FIXTURE_ORCHESTRATOR, {
            "fixed_adaptive_rag": OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1),
            "dynamic_agentic_rag": OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1)})
        golden = run_scenario("fixed_adaptive_rag", "lookup", build=adaptive_agent)
        self.assertEqual((golden["record"]["status"], golden["record"]["system"]), ("answered", "fixed_adaptive_rag"))
        with self.assertRaisesRegex(ValueError, "Task 12"):
            run_scenario("dynamic_agentic_rag", "lookup", build=adaptive_agent)


class AdvancedPrefixTest(unittest.TestCase):
    def test_advanced_prefix_identical_until_attempt_one(self):  # §5.2, §9.4: goldens without NotFound + docs
        names = [n for n in SCENARIOS if not n.startswith("locator_")]
        self.assertGreaterEqual(len(names), 15)
        for name in names:
            with self.subTest(name):
                advanced = run_scenario("advanced_rag", name)
                fixed = run_scenario("fixed_adaptive_rag", name, build=adaptive_agent)
                n = len(advanced["calls"])
                self.assertLessEqual([s for s, _ in advanced["calls"]].count("SolutionDraft"), 1)
                self.assertEqual(fixed["calls"][:n], advanced["calls"])
                self.assertEqual(fixed["retrieval"][:len(advanced["retrieval"])], advanced["retrieval"])

    def test_lookup_without_adaptation_equals_legacy_behaviour(self):  # §11.5: no documented difference triggered
        fixed = build(LOOKUP_PLAN, sol(IE_2023_CODE, "-1950.25", IE23)).agent.run(Q_LOOKUP)
        legacy = build(LOOKUP_PLAN, sol(IE_2023_CODE, "-1950.25", IE23), config=ADVANCED,
                       legacy=True).agent.run(Q_LOOKUP)
        for field in ("status", "reason", "text", "answer", "sources", "evidence", "llm_calls"):
            self.assertEqual(getattr(fixed, field), getattr(legacy, field), field)
        self.assertEqual([e.kind for e in fixed.events], [e.kind for e in legacy.events])
        fingerprint = fixed.orchestration["plans"][0]["fingerprint"]
        self.assertEqual(fixed.orchestration, {
            "decisions": [],
            "plans": [{"version": 0, "status": "active", "reason": None, "fingerprint": fingerprint,
                       "execution_equivalent": None}],
            "used": dict(USED_NONE, solves=1), "reasks": 0, "initial_retrieval_calls": None})
        json.dumps(fixed.orchestration)

    def test_f1_refuses_metric_unmapped_with_the_legacy_detail(self):
        fixed = build(UNMAPPED_PLAN, NO_CHOICE).agent.run(Q_UNMAPPED)
        legacy = build(UNMAPPED_PLAN, NO_CHOICE, config=ADVANCED, legacy=True).agent.run(Q_UNMAPPED)
        self.assertEqual((fixed.status, fixed.reason, fixed.text), (legacy.status, legacy.reason, legacy.text))
        self.assertEqual(forks(fixed), [("F1", "refuse")])
        self.assertEqual(fixed.orchestration["decisions"][0]["legal"], ["replan", "refuse"])


class LocatorTest(unittest.TestCase):
    def test_f2_cap_four_two_targets_three_documents(self):  # §11.8
        policy = ScriptedPolicy()
        h = build(TWO_PLAN, *[NOT_PRESENT] * 4, sol(IE_2023_CODE, "-1950.25", IE23), store=variant_store(),
                  config=dataclasses.replace(FIXED, max_locator_calls=4), policy=policy)
        run = h.agent.run(Q_TWO)
        t1, t2 = "interest_expense", "cost_of_goods_sold"
        self.assertEqual(h.invocations, [(t1, D1), (t1, D2), (t1, D3), (t2, D1)])
        self.assertEqual((tool(run, IE_KEY), tool(run, COGS_KEY)), ("extractor", "locator_skipped"))
        first = run.orchestration["decisions"][0]
        self.assertEqual(first, {"fork": "F2", "legal": ["replan", "locate", "solve", "refuse"], "action": "locate",
                                 "targets": [list(IE_KEY), list(COGS_KEY)], "decider": "python_default",
                                 "valid": True, "call": None, "digest": first["digest"]})
        self.assertEqual(forks(run), [("F2", "locate"), ("F2", "solve"), ("F5", "refuse")])
        observed = policy.seen[0][2]
        self.assertEqual(observed["locator"], {"targets": [
            {"index": 0, "leaf": t1, "ticker": "VJC", "year": 2023, "scope": "consolidated", "invocations": 3},
            {"index": 1, "leaf": t2, "ticker": "VJC", "year": 2023, "scope": "consolidated", "invocations": 3}],
            "demand": 6, "remaining": 4})
        self.assertEqual([(u["subquery"], u["leaf"], u["outcome"], u["tool"]) for u in observed["unmet"]],
                         [("q1", t1, "NotFound", "extractor"), ("q2", t2, "NotFound", "extractor")])
        self.assertEqual([s["node"] for s in observed["subqueries"]], [t1, t2])
        self.assertEqual(policy.seen[0][3], (IE_KEY, COGS_KEY))
        self.assertEqual(policy.seen[1][2]["locator"], {"targets": [], "demand": 0, "remaining": 0})
        self.assertEqual((run.status, run.reason), ("refused", "facts_missing"))
        self.assertEqual(schemas(h).count("PointerAnswer"), 4)

    def test_fixed_f2_matches_inline_invocations_outcomes_and_retrieval(self):  # §9.2 F2, §11.8
        for cap in (2, 4, 6):
            with self.subTest(cap=cap):
                runs = {}
                for name, config, legacy in (("fixed", FIXED, False), ("inline", ADVANCED, True)):
                    retriever = ranks_first_variant()
                    h = build(TWO_PLAN, *[NOT_PRESENT] * cap, sol(IE_2023_CODE, "-1950.25", IE23),
                              store=variant_store(), config=dataclasses.replace(config, max_locator_calls=cap),
                              retriever=retriever, legacy=legacy)
                    runs[name] = (h.agent.run(Q_TWO), h.invocations, retriever.calls)
                (fixed, fixed_calls, fixed_retrieval), (inline, inline_calls, inline_retrieval) = \
                    runs["fixed"], runs["inline"]
                self.assertEqual(len(fixed_calls), cap)
                self.assertEqual(fixed_calls, inline_calls)
                self.assertEqual(fixed.evidence, inline.evidence)
                self.assertEqual(fixed_retrieval, inline_retrieval)
                self.assertEqual((fixed.status, fixed.reason), (inline.status, inline.reason))

    def test_deferred_key_of_superseded_plan_is_not_eligible(self):  # not active, outside the new A
        policy = ScriptedPolicy(("F2", "replan"))
        h = build(*[NOT_PRESENT] * 2, sol(IE_2023_CODE, "-1950.25", IE23), store=variant_store(),
                  config=dataclasses.replace(FIXED, max_locator_calls=2), policy=policy,
                  paraphraser=lambda real: ScriptedParaphraser(real, TWO_PLAN, TWO_PLAN, IE_ONLY_PLAN))
        run = h.agent.run(Q_TWO)
        v0, v1 = policy.seen[0][2], policy.seen[1][2]
        self.assertEqual([t["leaf"] for t in v0["locator"]["targets"]], ["interest_expense", "cost_of_goods_sold"])
        self.assertEqual(v1["locator"], {"targets": [{"index": 0, "leaf": "interest_expense", "ticker": "VJC",
                                                      "year": 2023, "scope": "consolidated", "invocations": 3}],
                                         "demand": 3, "remaining": 2})
        self.assertEqual(policy.seen[1][3], (IE_KEY,))
        self.assertEqual(forks(run), [("F2", "replan"), ("F2", "locate"), ("F2", "solve"), ("F5", "refuse")])
        self.assertEqual(run.orchestration["decisions"][1]["targets"], [list(IE_KEY)])
        self.assertEqual(h.invocations, [("interest_expense", D1), ("interest_expense", D2)])
        self.assertEqual(tool(run, COGS_KEY), "extractor")  # never located
        self.assertEqual([(p["status"], p["reason"]) for p in run.orchestration["plans"]],
                         [("superseded", "F2"), ("active", None)])

    def test_locate_is_taken_once_per_plan_version(self):  # §5.3, P11: demand still exceeds the remaining cap
        class FirstTarget(ScriptedPolicy):
            def choose(self, fork, legal, observation, eligible):
                self.seen.append((fork, legal, observation, eligible))
                return Choice("locate", eligible[:1]) if "locate" in legal else default_choice(fork, legal, eligible)

        policy = FirstTarget()
        h = build(TWO_PLAN, *[NOT_PRESENT] * 3, sol(IE_2023_CODE, "-1950.25", IE23), store=variant_store(),
                  config=dataclasses.replace(FIXED, max_locator_calls=4), policy=policy)
        run = h.agent.run(Q_TWO)
        self.assertEqual(h.invocations, [("interest_expense", D1), ("interest_expense", D2), ("interest_expense", D3)])
        self.assertEqual(policy.seen[1][2]["locator"]["demand"], 3)
        self.assertEqual(policy.seen[1][2]["locator"]["remaining"], 1)
        self.assertEqual([d["legal"] for d in run.orchestration["decisions"]][:2],
                         [["replan", "locate", "solve", "refuse"], ["replan", "solve", "refuse"]])

    def test_cached_deferred_key_not_active_is_not_eligible(self):  # §5.1: deferred ∩ active ∩ A
        cap0 = dataclasses.replace(FIXED, max_locator_calls=0)  # v0 cannot locate its 2021 snapshot
        h = build(sol(TA_CODE, TA_VALUE, TA22), store=blank_prior_store(), config=cap0,
                  policy=ScriptedPolicy(("F2", "replan")),
                  paraphraser=lambda real: ScriptedParaphraser(real, ACB_PLAN, ACB_TWO_YEARS, ACB_PLAN))
        run = h.agent.run(Q_ACB)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(forks(run), [("F2", "replan")])  # v1: the 2021 snapshot is in A, not active: no F2
        self.assertEqual(h.invocations, [])

    def test_locator_errors_are_cached_not_retried(self):  # §6.4, §11.7
        policy = ScriptedPolicy(("F5", "repair"))
        h = build(LOOKUP_PLAN, LlmUnavailable("TimeoutError"), sol(IE_2023_CODE, "-1950.25", IE23),
                  sol(IE_2023_CODE, "-1950.25", IE23), store=locator_store(), policy=policy)
        run = h.agent.run(Q_LOOKUP)
        self.assertEqual(schemas(h).count("PointerAnswer"), 1)
        self.assertEqual(h.invocations, [("interest_expense", "VJC23C")])
        (log,) = run.evidence
        self.assertTrue(any("llm_fallback_error" in text for text in (log.reason or "", *log.warnings)), log)
        self.assertEqual(forks(run), [("F2", "solve"), ("F5", "repair"), ("F5", "refuse")])
        self.assertEqual((run.status, run.reason), ("refused", "facts_missing"))
        self.assertEqual(schemas(h).count("SolutionDraft"), 2)


class ActivationAndGatherTest(unittest.TestCase):
    def test_replan_activates_cached_keys_without_extraction(self):  # §11.8: no Q_g, retrieval or locator
        policy = ScriptedPolicy(("F4", "replan"))
        ranking = {(2023, "interest_expense"): (RankedTable("VJC23C:table:1", 1),)}
        retriever = CountingRetriever(ranking)
        h = build(CHANGE_PLAN, sol(CHANGE_CODE, "5", IE23, IE22), CHANGE_ALT, sol(CHANGE_CODE, CHANGE_VALUE, IE23, IE22),
                  policy=policy, retriever=retriever)
        run = h.agent.run(Q_CHANGE)
        cost = gather_cost(default_store(), [DataNeed("interest_expense", "VJC", 2023),
                                             DataNeed("interest_expense", "VJC", 2022)], ranking)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual((h.store.sessions, len(retriever.calls)), cost)
        self.assertEqual(h.invocations, [])
        self.assertEqual(run.orchestration["used"], {"plan_repairs": 0, "replans": 1, "solves": 2, "gathers": 0})
        plans = run.orchestration["plans"]
        self.assertEqual([(p["status"], p["reason"]) for p in plans], [("superseded", "F4"), ("active", None)])
        self.assertNotEqual(plans[0]["fingerprint"], plans[1]["fingerprint"])
        self.assertEqual((plans[0]["execution_equivalent"], plans[1]["execution_equivalent"]), (None, False))
        self.assertIn("interest_expense VJC 2022 consolidated", h.calls[-1][1])  # active, so in the v1 prompt

    def test_key_outside_new_a_is_not_activated_and_reported(self):  # §11.8
        policy = ScriptedPolicy(("F4", "replan"), ("F4", "refuse"))
        lookup_for_change = QueryPlan.model_validate(plan(  # the validator rejects it: scripted only
            Q_CHANGE, sq(ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay",
                         unit="tỷ đồng")))
        h = build(sol(CHANGE_CODE, "5", IE23, IE22), sol(CHANGE_CODE, CHANGE_VALUE, IE23, IE22), policy=policy,
                  paraphraser=lambda real: ScriptedParaphraser(real, CHANGE_PLAN, CHANGE_PLAN, lookup_for_change))
        run = h.agent.run(Q_CHANGE)
        prompt = h.calls[-1][1]
        self.assertIn("interest_expense VJC 2023 consolidated", prompt)
        self.assertNotIn("interest_expense VJC 2022 consolidated", prompt)  # cached by v0, outside A of v1
        latest = policy.seen[1][2]["attempts"][-1]
        self.assertEqual(latest["unauthorized"], [
            {"node": "interest_expense", "ticker": "VJC", "year": 2022, "scope": None, "helper": "metric"}])
        self.assertEqual((latest["number"], latest["ungathered"]), (2, []))
        self.assertEqual(forks(run), [("F4", "replan"), ("F4", "refuse")])
        self.assertEqual(run.orchestration["used"]["gathers"], 0)
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))

    def test_activation_rerun_uses_no_llm_call_and_no_quota(self):  # §4.2 step 1
        policy = ScriptedPolicy(("F4", "replan"))
        h = build(sol(TA_CODE, "1", TA22), sol(AVG_CODE, AVG_VALUE, AVG_NEED), policy=policy,
                  paraphraser=lambda real: ScriptedParaphraser(real, ACB_PLAN, ACB_TWO_YEARS, ACB_PLAN))
        run = h.agent.run(Q_ACB)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(schemas(h), ["SolutionDraft", "SolutionDraft"])
        self.assertEqual(run.llm_calls, 2)
        self.assertEqual(solves(run), [1, 2, 2])  # the same draft re-run once its cached 2021 key is active
        self.assertEqual(forks(run), [("F4", "replan")])  # activation opens no fork
        self.assertEqual(run.orchestration["used"], {"plan_repairs": 0, "replans": 1, "solves": 2, "gathers": 0})

    def test_recoverable_gather_reruns_same_draft_and_passes(self):  # F3 → gather → pass
        h = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED))
        run = h.agent.run(Q_ACB)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(run.orchestration["decisions"][0]["legal"], ["replan", "gather", "repair", "refuse"])
        self.assertEqual(forks(run), [("F3", "gather")])
        self.assertEqual(schemas(h), ["QueryPlan", "SolutionDraft"])
        self.assertEqual([e.kind for e in run.events], ["plan", "metrics", "gather", "solve", "gather", "solve",
                                                        "answer"])
        self.assertEqual([l.year for l in run.evidence], [2022, 2021])
        self.assertEqual(len(run.sources), 2)

    def test_conservative_gather_becomes_unmet(self):  # F3 → gather → F5
        h = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), NOT_PRESENT, store=blank_prior_store())
        run = h.agent.run(Q_ACB)
        self.assertEqual(forks(run), [("F3", "gather"), ("F5", "refuse")])
        self.assertEqual((run.status, run.reason), ("refused", "facts_missing"))
        self.assertIn("- total_assets ACB 2021 (hợp nhất): NotFound", run.text)
        self.assertEqual(h.invocations, [("total_assets", "ACB22C")])  # located inside gather, no fork
        self.assertEqual(run.orchestration["used"], {"plan_repairs": 0, "replans": 0, "solves": 1, "gathers": 1})

    def test_rerun_keeps_the_attempt_number_and_spends_no_solve(self):  # P8
        run = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED)).agent.run(Q_ACB)
        self.assertEqual(solves(run), [1, 1])
        self.assertEqual([e.title for e in run.events if e.kind == "solve"], ["Lập trình tính toán — lần 1"] * 2)
        self.assertEqual(run.orchestration["used"]["solves"], 1)
        self.assertNotIn("solve", [d["action"] for d in run.orchestration["decisions"]])

    def test_used_counts_gather_actions_not_initial_gathers_of_accepted_plans(self):
        policy = ScriptedPolicy(("F4", "replan"))
        h = build(ACB_PLAN, sol(AVG_CODE, "1", AVG_NEED), ACB_ALT, sol(AVG_CODE, AVG_VALUE, AVG_NEED), policy=policy)
        run = h.agent.run(Q_ACB)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(forks(run), [("F3", "gather"), ("F4", "replan")])
        self.assertEqual(run.orchestration["used"], {"plan_repairs": 0, "replans": 1, "solves": 2, "gathers": 1})
        self.assertEqual(solves(run), [1, 1, 2, 2])  # v1 activates the 2021 key v0 gathered, then re-runs


class AuthorizationTest(unittest.TestCase):
    def unauthorized(self, *script):
        policy = ScriptedPolicy(*script)
        h = build(LOOKUP_PLAN, *[sol(IE_2022_CODE, "-1383.64", IE22)] * 4, policy=policy)
        return h, policy, h.agent.run(Q_LOOKUP)

    def test_unauthorized_only_failure_repairs_then_refuses_gates_failed(self):  # §4.2 steps 4-5, §9.2 F4
        h, _, run = self.unauthorized()
        self.assertEqual(forks(run), [("F4", "repair")] * 3 + [("F4", "refuse")])
        self.assertEqual(run.orchestration["decisions"][0]["legal"], ["replan", "repair", "refuse"])
        self.assertEqual(run.orchestration["decisions"][-1]["legal"], ["refuse"])
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))
        self.assertEqual(run.text, f"Không tạo được phép tính vượt qua kiểm tra.\n- {UNDECLARED_DATA}")
        self.assertEqual([l.year for l in run.evidence], [2023])  # never gathered
        self.assertEqual(run.orchestration["used"], {"plan_repairs": 0, "replans": 0, "solves": 4, "gathers": 0})
        self.assertEqual(schemas(h).count("SolutionDraft"), 4)

    def test_repair_redeclaring_unauthorized_need_is_still_f4(self):
        _, policy, run = self.unauthorized(("F4", "repair"), ("F4", "refuse"))
        unauthorized = [{"node": "interest_expense", "ticker": "VJC", "year": UNRECOGNIZED, "scope": None,
                         "helper": "metric"}]  # 2022 is neither in A nor stated: never shown (O1 projection)
        self.assertEqual([a["number"] for a in policy.seen[1][2]["attempts"]], [1, 2])
        for _, _, observed, _ in policy.seen:
            self.assertEqual(observed["attempts"][-1]["unauthorized"], unauthorized)
            self.assertEqual(observed["attempts"][-1]["outcome"], "data_failure")
        self.assertEqual(forks(run), [("F4", "repair"), ("F4", "refuse")])

    def test_initial_need_outside_a_is_not_activated(self):  # §4.2 activation, §6.1
        outside = QueryPlan.model_validate(plan(  # the validator rejects ACB here: scripted only
            Q_LOOKUP, sq("q1", ticker="VJC", year=2023, metric="interest_expense", unit="tỷ đồng"),
            sq("q2", ticker="ACB", year=2022, metric="total_assets", unit="tỷ đồng")))
        h = build(sol(IE_2023_CODE, "-1950.25", IE23), policy=ScriptedPolicy(("F4", "refuse")),
                  paraphraser=lambda real: ScriptedParaphraser(real, LOOKUP_PLAN, outside))
        run = h.agent.run(Q_LOOKUP)
        self.assertEqual(forks(run)[0], ("F2", "solve"))  # cached and Found, but outside A: never satisfiable
        self.assertIn(("total_assets", "ACB", 2022), [(l.leaf_id, l.ticker, l.year) for l in run.evidence])
        prompt = [p for s, p in h.calls if s == "SolutionDraft"][0]
        self.assertIn("interest_expense VJC 2023 consolidated", prompt)
        self.assertNotIn("total_assets ACB", prompt)

    def test_raw_attempt_ungathered_lists_unauthorized_need(self):  # §4.2 raw fields, shared computation
        raw = []

        def recording(needs, gatherer, claim_problems):
            result = data_failure_fields(needs, gatherer, claim_problems)
            raw.append(result)
            return result

        with mock.patch.object(adaptive_module, "data_failure_fields", side_effect=recording):
            _, policy, _ = self.unauthorized(("F4", "refuse"))
        self.assertEqual(raw, [((), (UNDECLARED_DATA,), (DataNeed("interest_expense", "VJC", 2022),))])
        latest = policy.seen[0][2]["attempts"][-1]
        self.assertEqual((latest["ungathered"], len(latest["unauthorized"])), ([], 1))


class ReplanTest(unittest.TestCase):
    def rejected(self, candidate, *extra, question=Q_LOOKUP, base=LOOKUP_PLAN, history=(), contexts=None,
                 draft=None):
        policy = ScriptedPolicy(("F4", "replan"), ("F4", "refuse"))
        draft = draft or sol(IE_2023_CODE, "5", IE23)
        h = build(draft, *extra, policy=policy,
                  paraphraser=lambda real: ScriptedParaphraser(real, base, base, candidate, contexts=contexts))
        return h, policy, h.agent.run(question, list(history))

    def assertRejected(self, run, policy, reason):
        plans = run.orchestration["plans"]
        self.assertEqual([(p["version"], p["status"], p["reason"]) for p in plans],
                         [(0, "active", None), (1, "rejected", reason)])
        self.assertIsNone(plans[1]["execution_equivalent"])
        self.assertEqual(forks(run), [("F4", "replan"), ("F4", "refuse")])
        reopened = run.orchestration["decisions"][1]
        self.assertEqual(reopened["legal"], ["repair", "refuse"])  # recomputed: Q_r spent
        self.assertEqual(policy.seen[1][2]["budgets"]["used"],
                         {"plan_repairs": 0, "replans": 1, "solves": 1, "gathers": 0})
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))

    def test_unusable_replan_candidates_are_rejected(self):  # Review Focus 2
        unmapped = QueryPlan.model_validate(plan(Q_LOOKUP, sq(ticker="VJC", year=2023, metric_text="chỉ số hạnh phúc")))
        inapplicable = QueryPlan.model_validate(plan(Q_LOOKUP, sq(ticker="VJC", year=2023, metric="customer_deposits")))
        no_year = QueryPlan.model_validate(plan(Q_LOOKUP, sq(ticker="VJC", metric="interest_expense",
                                                             metric_text="chi phí lãi vay")))
        cases = {
            "clarify": (CLARIFY, ()),
            "invalid": (INVALID, ()),
            "missing_fields": (no_year, ()),
            "unmapped": (unmapped, (NO_CHOICE,)),
            "inapplicable": (inapplicable, ()),
        }
        for name, (candidate, extra) in cases.items():
            with self.subTest(name):
                h, policy, run = self.rejected(candidate, *extra)
                self.assertRejected(run, policy, "unmapped" if name == "inapplicable" else name)
                self.assertEqual(schemas(h).count("SolutionDraft"), 1)
                self.assertEqual(policy.seen[1][2]["plans"][1]["status"], "rejected")
                fingerprint = run.orchestration["plans"][1]["fingerprint"]
                self.assertEqual(fingerprint is None, name in ("clarify", "invalid"))

    def test_duplicate_plan_gives_no_progress_and_consumes_q_r(self):  # §5.4, §11.7
        policy = ScriptedPolicy(("F4", "replan"), ("F4", "refuse"))
        h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), LOOKUP_PLAN, policy=policy)
        run = h.agent.run(Q_LOOKUP)
        self.assertRejected(run, policy, "no_progress")
        plans = run.orchestration["plans"]
        self.assertEqual(plans[1]["fingerprint"], plans[0]["fingerprint"])
        self.assertEqual(policy.seen[1][2]["plans"][1], {"version": 1, "status": "rejected", "reason": "no_progress",
                                                       "no_progress": True})
        self.assertEqual(schemas(h), ["QueryPlan", "SolutionDraft", "QueryPlan"])

    def test_rejected_replan_consumes_q_r_not_q_s(self):  # §11.7
        policy = ScriptedPolicy(("F4", "replan"), ("F4", "refuse"))
        h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), BAD_YEAR_PLAN, policy=policy)
        run = h.agent.run(Q_LOOKUP)
        self.assertRejected(run, policy, "invalid")
        self.assertEqual(policy.seen[1][2]["budgets"]["left"], {"plan_repairs": 1, "replans": 0, "solves": 3,
                                                                "gathers": 2})
        self.assertEqual(run.orchestration["used"], {"plan_repairs": 0, "replans": 1, "solves": 1, "gathers": 0})

    def test_first_attempt_after_accepted_replan_consumes_q_s(self):  # §5.3, §11.7
        policy = ScriptedPolicy(("F4", "replan"))
        h = build(CHANGE_PLAN, sol(CHANGE_CODE, "5", IE23, IE22), CHANGE_ALT, sol(CHANGE_CODE, CHANGE_VALUE, IE23, IE22),
                  policy=policy)
        run = h.agent.run(Q_CHANGE)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(run.orchestration["used"]["solves"], 2)
        self.assertEqual(forks(run), [("F4", "replan")])  # the first attempt of v1 is automatic
        self.assertEqual(solves(run), [1, 2])
        self.assertEqual(schemas(h), ["QueryPlan", "SolutionDraft", "QueryPlan", "SolutionDraft"])

    def test_replan_is_illegal_without_q_s(self):  # §5.3: replan needs Q_s ≥ 1
        run = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23)] * 4, policy=ScriptedPolicy()).agent.run(Q_LOOKUP)
        self.assertEqual([d["legal"] for d in run.orchestration["decisions"]],
                         [["replan", "repair", "refuse"]] * 3 + [["refuse"]])

    def test_replan_dropping_stated_ticker_is_rejected_by_validator(self):  # §11.6 last row
        no_ticker = QueryPlan.model_validate(plan(Q_LOOKUP, sq(year=2023, metric="interest_expense",
                                                               metric_text="chi phí lãi vay", unit="tỷ đồng")))
        policy = ScriptedPolicy(("F4", "replan"), ("F4", "refuse"))
        run = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), no_ticker, policy=policy).agent.run(Q_LOOKUP)
        self.assertRejected(run, policy, "invalid")

    def test_replan_dropping_inherited_value_is_rejected(self):  # §6.3, §11.8 last row
        real = QueryParaphraser(lambda p: None, registry=REGISTRY, settings=SETTINGS)
        first = real.accepted_context(Q_FOLLOW, FOLLOW_HISTORY, FOLLOW_PLAN)
        self.assertEqual(dict(first.inherited), {("ticker", 0): frozenset({"VJC"}),
                                                 ("metric", 0): frozenset({"net_revenue"})})
        without = AcceptedContext(first.facts, {})  # the candidate keeps neither inherited value
        _, policy, run = self.rejected(FOLLOW_ALT, question=Q_FOLLOW, base=FOLLOW_PLAN, history=FOLLOW_HISTORY,
                                       contexts={FOLLOW_ALT.model_dump_json(): without},
                                       draft=sol(REVENUE_CODE, "5", REVENUE_NEED))
        self.assertRejected(run, policy, "dropped_inherited")

    def test_replan_feedback_is_built_from_o1_only(self):  # P10
        policy = ScriptedPolicy(("F5", "replan"), ("F5", "refuse"))
        h = build(sol(CODE_2021, "-1", IE21), policy=policy,
                  paraphraser=lambda real: ScriptedParaphraser(real, PLAN_2021, PLAN_2021, INVALID))
        run = h.agent.run(Q_2021)
        self.assertEqual(forks(run), [("F2", "solve"), ("F5", "replan"), ("F5", "refuse")])
        self.assertEqual(h.paraphraser.feedback, [None, ["interest_expense VJC 2021 consolidated: ReportMissing"]])
        g1 = ScriptedPolicy(("F6", "replan"), ("F6", "refuse"))
        h = build(sol(CHANGE_CODE, "5", IE23, IE22), sol(IE_2023_CODE, IE_2023_VALUE, IE23), policy=g1,
                  paraphraser=lambda real: ScriptedParaphraser(real, CHANGE_PLAN, CHANGE_PLAN, INVALID))
        run = h.agent.run(Q_CHANGE)
        self.assertEqual(forks(run), [("F4", "repair"), ("F6", "replan"), ("F6", "refuse")])
        self.assertEqual(h.paraphraser.feedback[1], ["dropped: interest_expense VJC 2022 consolidated"])
        gates = ScriptedPolicy(("F4", "replan"), ("F4", "refuse"))
        h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), BAD_YEAR_PLAN, policy=gates)
        h.agent.run(Q_LOOKUP)
        prompt = [p for s, p in h.calls if s == "QueryPlan"][1]  # the real paraphraser puts feedback in its prompt
        codes = gates.seen[0][2]["attempts"][-1]["gate_codes"]
        self.assertTrue(codes)
        for code in codes:
            self.assertIn(f"gate: {code}", prompt)
        self.assertNotIn("1950", prompt)  # no value reaches the planner


class GuardAndTerminationTest(unittest.TestCase):
    def test_g1_blocks_finalize_then_fixed_repairs_then_refuses_evidence_omitted(self):  # §7, §9.2 F6
        policy = ScriptedPolicy()
        h = build(CHANGE_PLAN, sol(CHANGE_CODE, "5", IE23, IE22), *[sol(IE_2023_CODE, IE_2023_VALUE, IE23)] * 3,
                  policy=policy)
        run = h.agent.run(Q_CHANGE)
        self.assertEqual(forks(run), [("F4", "repair"), ("F6", "repair"), ("F6", "repair"), ("F6", "refuse")])
        self.assertEqual(run.orchestration["decisions"][1]["legal"], ["replan", "repair", "refuse"])
        self.assertEqual(run.orchestration["decisions"][-1]["legal"], ["refuse"])
        self.assertEqual(policy.seen[1][2]["g1_dropped"],
                         [{"node": "interest_expense", "ticker": "VJC", "year": 2022, "scope": "consolidated"}])
        self.assertEqual(policy.seen[1][2]["attempts"][-1]["outcome"], "passed")
        self.assertEqual([seen[2]["attempts"][-1]["repeated"] for seen in policy.seen],
                         [False, False, True])  # attempt 3 repeats attempt 2's code key; F6 at 4 has one action
        self.assertEqual((run.status, run.reason), ("refused", "evidence_omitted"))
        self.assertEqual(run.text, "Phép tính sửa lại đã bỏ sót số liệu mà lần tính trước cần.\n"
                                   "- interest_expense VJC 2022 (hợp nhất)")
        self.assertIsNone(run.answer)

    def test_g1_does_not_apply_to_a_first_attempt(self):  # §7.2
        run = build(CHANGE_PLAN, sol(IE_2023_CODE, IE_2023_VALUE, IE23)).agent.run(Q_CHANGE)
        self.assertEqual((run.status, run.orchestration["decisions"]), ("answered", []))

    def test_sandbox_timeout_goes_to_f4(self):  # §11.7
        timeout = ExecutionFailure("timeout", "Timeout")
        with mock.patch("src.calculation.sandbox.run", return_value=timeout):
            run = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "-1950.25", IE23)] * 4).agent.run(Q_LOOKUP)
        self.assertEqual(forks(run), [("F4", "repair")] * 3 + [("F4", "refuse")])
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))
        self.assertEqual(run.text, "Không tạo được phép tính vượt qua kiểm tra.\n- timeout: Timeout")

    def test_llm_unavailable_ends_with_error(self):  # §5.1, §11.7, P9
        cases = {
            "planner": (dict(replies=(LlmUnavailable("TimeoutError"),)), Q_LOOKUP, []),
            "mapping": (dict(replies=(UNMAPPED_PLAN, LlmUnavailable("TimeoutError"))), Q_UNMAPPED, []),
            "solver": (dict(replies=(LOOKUP_PLAN, LlmUnavailable("TimeoutError"))), Q_LOOKUP, []),
            "replan": (dict(replies=(sol(IE_2023_CODE, "5", IE23),), policy=ScriptedPolicy(("F4", "replan")),
                            paraphraser=lambda real: ScriptedParaphraser(real, LOOKUP_PLAN, LOOKUP_PLAN, UNAVAILABLE)),
                       Q_LOOKUP, [("F4", "replan")]),
        }
        for name, (kwargs, question, expected) in cases.items():
            with self.subTest(name):
                replies = kwargs.pop("replies")
                run = build(*replies, **kwargs).agent.run(question)
                self.assertEqual((run.status, run.reason), ("error", "llm_unavailable"))
                self.assertEqual(forks(run), expected)
                self.assertEqual(run.events[-1].kind, "answer")

    def test_snapshots_discarded_in_every_terminal_state(self):  # §5.1 snapshot lifetime, §11.8
        cap0 = dataclasses.replace(FIXED, max_locator_calls=0)  # the 2022 snapshot can never be located
        cases = {
            "finalize": (dict(replies=(CHANGE_PLAN, sol(IE_2023_CODE, IE_2023_VALUE, IE23))), "answered", 1),
            "refuse": (dict(replies=(CHANGE_PLAN, sol(CHANGE_CODE, "5", IE23, IE22)),
                            policy=ScriptedPolicy(("F4", "refuse"))), "refused", 1),
            "error": (dict(replies=(CHANGE_PLAN, LlmUnavailable("TimeoutError"))), "error", 1),
            "unavailable": (dict(replies=(), policy=ScriptedPolicy(("F2", "replan")),
                                 paraphraser=lambda real: ScriptedParaphraser(real, CHANGE_PLAN, CHANGE_PLAN,
                                                                              UNAVAILABLE)), "error", 1),
            "clarify": (dict(replies=(), paraphraser=lambda real: ScriptedParaphraser(real, CHANGE_PLAN, CLARIFY)),
                        "clarify", 0),
        }
        for name, (kwargs, status, gatherers) in cases.items():
            with self.subTest(name):
                RecordingGatherer.instances = []
                replies = kwargs.pop("replies")
                h = build(*replies, store=prior_missing_store(), config=cap0, **kwargs)
                with mock.patch.object(adaptive_module, "Gatherer", RecordingGatherer):
                    run = h.agent.run(Q_CHANGE)
                self.assertEqual(run.status, status, run.text)
                self.assertEqual(len(RecordingGatherer.instances), gatherers)
                for g in RecordingGatherer.instances:
                    self.assertEqual(g.discarded, [(IE_2022_KEY,)])  # one snapshot was left, then dropped
                    self.assertEqual(g.deferred_keys(), ())
        RecordingGatherer.instances = []
        h = build(CHANGE_PLAN, RuntimeError("boom"), store=prior_missing_store(), config=cap0)
        with mock.patch.object(adaptive_module, "Gatherer", RecordingGatherer):
            with self.assertRaisesRegex(RuntimeError, "boom"):  # an unexpected exception propagates
                h.agent.run(Q_CHANGE)
        (g,) = RecordingGatherer.instances
        self.assertEqual((g.discarded, g.deferred_keys()), ([(IE_2022_KEY,)], ()))
        RecordingGatherer.instances = []

    def test_quota_exhaustion_refuses_with_python_code(self):  # §5.3, §11.7
        run = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23)] * 4).agent.run(Q_LOOKUP)
        self.assertEqual((run.reason, run.orchestration["decisions"][-1]["legal"]), ("gates_failed", ["refuse"]))
        no_gather = dataclasses.replace(FIXED, max_gather_rounds=0)
        run = build(ACB_PLAN, *[sol(AVG_CODE, AVG_VALUE, AVG_NEED)] * 4, config=no_gather).agent.run(Q_ACB)
        self.assertEqual(forks(run), [("F3", "repair")] * 3 + [("F3", "refuse")])
        self.assertEqual(run.orchestration["decisions"][0]["legal"], ["replan", "repair", "refuse"])
        self.assertEqual((run.status, run.reason), ("refused", "data_not_gathered"))
        self.assertEqual(run.text, "Phép tính cần số liệu chưa được thu thập.\n"
                                   "- avg_balance: total_assets ACB 2022 (hợp nhất)")
        run = build(BAD_YEAR_PLAN, BAD_YEAR_PLAN).agent.run(Q_LOOKUP)
        self.assertEqual(forks(run), [("F0", "repair_plan"), ("F0", "refuse")])
        self.assertEqual((run.reason, run.orchestration["decisions"][-1]["legal"]), ("plan_invalid", ["refuse"]))
        self.assertEqual(run.orchestration["used"], dict(USED_NONE, plan_repairs=1))
        self.assertEqual(run.orchestration["plans"], [])

    def test_fork_bound_holds_even_if_spending_is_broken(self):  # runtime guard, independent of §8.2's proof
        bound = fork_bound(FIXED, FIXED_ORCH)
        h = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23)] * (bound + 5))
        with mock.patch.object(Budget, "spend", lambda self, action: None):
            with self.assertRaisesRegex(RuntimeError, "fork bound"):
                h.agent.run(Q_LOOKUP)
        self.assertLessEqual(schemas(h).count("SolutionDraft"), bound + 1)

    def test_a_rerun_without_new_active_keys_raises(self):  # no unspent same-draft loop
        stuck = Classification(None, True, frozenset(), (), (), (), (), ())
        h = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED))
        with mock.patch.object(adaptive_module, "classify", return_value=stuck):
            with self.assertRaisesRegex(RuntimeError, "re-run"):
                h.agent.run(Q_ACB)
        self.assertEqual(schemas(h).count("SolutionDraft"), 1)

    def test_an_illegal_policy_choice_raises(self):  # legality is enforced at run time (re-asks: Task 12)
        class Illegal:
            decider = "python_default"

            def __init__(self, choice):
                self.choice = choice

            def choose(self, fork, legal, observation, eligible):
                return self.choice

        for choice, error in ((Choice("gather"), ValueError), (Choice("solve"), ValueError), ("repair", TypeError)):
            with self.subTest(choice=choice):
                h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), policy=Illegal(choice))
                with self.assertRaises(error):
                    h.agent.run(Q_LOOKUP)
        foreign = Choice("locate", (("interest_expense", "HVN", 2023, "consolidated"),))
        h = build(TWO_PLAN, store=variant_store(), config=dataclasses.replace(FIXED, max_locator_calls=4),
                  policy=Illegal(foreign))
        with self.assertRaisesRegex(ValueError, "eligible"):
            h.agent.run(Q_TWO)
        self.assertEqual(h.invocations, [])


class BoundaryTest(unittest.TestCase):
    def test_initial_boundary_counts_only_the_first_accepted_initial_gather(self):  # P13
        _, initial = gather_cost(default_store(), [DataNeed("total_assets", "ACB", 2022)], ACB_RANKING)
        retriever = CountingRetriever(ACB_RANKING)
        h = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED),
                  retriever=retriever, retrieval_calls=lambda: len(retriever.calls))
        first = h.agent.run(Q_ACB)
        self.assertEqual(first.orchestration["initial_retrieval_calls"], initial)
        self.assertGreater(len(retriever.calls), initial)  # the gather action ranked again
        second = h.agent.run(Q_ACB)  # counted from the start of its own run; the cache is per question
        self.assertEqual(second.orchestration["initial_retrieval_calls"], initial)
        policy = ScriptedPolicy(("F4", "replan"))
        retriever = CountingRetriever(ACB_RANKING)
        h = build(ACB_PLAN, sol(AVG_CODE, "1", AVG_NEED), ACB_ALT, sol(AVG_CODE, AVG_VALUE, AVG_NEED), policy=policy,
                  retriever=retriever, retrieval_calls=lambda: len(retriever.calls))
        run = h.agent.run(Q_ACB)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(run.orchestration["initial_retrieval_calls"], initial)  # not v1's initial gather
        self.assertIsNone(build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED)).agent.run(Q_ACB)
                          .orchestration["initial_retrieval_calls"])


class DemandOnlyF2Test(unittest.TestCase):  # review F4: F2 opened by demand > remaining with every need satisfiable
    def test_gross_profit_demand_only_f2_locates_under_the_cap_and_passes(self):
        policy = ScriptedPolicy()
        h = build(GP_PLAN, *[NOT_PRESENT] * 2, sol(GP_CODE, GP_VALUE, GP_NEED), store=gross_profit_store(),
                  config=CAP2, policy=policy)
        run = h.agent.run(Q_GP)
        self.assertEqual(run.status, "answered", run.text)
        (decision,) = run.orchestration["decisions"]
        self.assertEqual((decision["fork"], decision["legal"], decision["action"], decision["targets"]),
                         ("F2", ["locate", "solve", "refuse"], "locate", [list(GP_KEY)]))  # no replan: no failure
        observed = policy.seen[0][2]
        self.assertEqual(observed["unmet"], [])
        self.assertEqual(observed["locator"], {"targets": [
            {"index": 0, "leaf": "gross_profit_reported", "ticker": "VJC", "year": 2023, "scope": "consolidated",
             "invocations": 3}], "demand": 3, "remaining": 2})
        self.assertEqual(h.invocations, [("gross_profit_reported", "VJC23C"), ("gross_profit_reported", "VJC23C1")])
        self.assertEqual(tool(run, GP_KEY), "locator_skipped")  # the third document is over the cap
        self.assertEqual(schemas(h), ["QueryPlan", "PointerAnswer", "PointerAnswer", "SolutionDraft"])
        self.assertEqual(run.orchestration["used"], dict(USED_NONE, solves=1))
        self.assertEqual(h.agent.locator_calls, 2)

    def test_gross_profit_demand_only_f2_scripted_refusal(self):
        policy = ScriptedPolicy(("F2", "refuse"))
        h = build(GP_PLAN, store=gross_profit_store(), config=CAP2, policy=policy)
        run = h.agent.run(Q_GP)
        self.assertEqual((run.status, run.reason), ("refused", "facts_missing"))
        self.assertEqual(forks(run), [("F2", "refuse")])
        self.assertEqual(policy.seen[0][1], ("locate", "solve", "refuse"))
        self.assertNotIn("replan", policy.seen[0][1])
        self.assertEqual((h.invocations, schemas(h)), ([], ["QueryPlan"]))
        self.assertEqual(tool(run, GP_KEY), "extractor")
        self.assertEqual(run.orchestration["used"], USED_NONE)


class LocatorAccountingTest(unittest.TestCase):  # review F1: authoritative locator invocations, runner-visible
    def test_counts_reset_per_run_and_llm_accounting_is_unchanged(self):
        policy = ScriptedPolicy()
        h = build(GP_PLAN, *[NOT_PRESENT] * 2, sol(GP_CODE, GP_VALUE, GP_NEED), GP_PLAN, store=gross_profit_store(),
                  config=CAP2, policy=policy)
        self.assertIsNone(h.agent.locator_calls)
        first = h.agent.run(Q_GP)
        self.assertEqual((first.status, h.agent.locator_calls), ("answered", 2))
        self.assertEqual(first.llm_calls, 4)  # QueryPlan, 2 PointerAnswer, SolutionDraft
        policy.script = [("F2", "refuse")]
        second = h.agent.run(Q_GP)  # the cache and the cap are per question
        self.assertEqual((second.reason, h.agent.locator_calls, second.llm_calls), ("facts_missing", 0, 1))
        disabled = build(GP_PLAN, sol(GP_CODE, GP_VALUE, GP_NEED), store=gross_profit_store(),
                         config=dataclasses.replace(FIXED, locator_enabled=False))
        run = disabled.agent.run(Q_GP)
        self.assertEqual((run.status, disabled.agent.locator_calls, disabled.invocations), ("answered", 0, []))

    def test_an_invocation_without_a_provider_call_is_counted(self):  # the prompt cannot fit: no PointerAnswer
        h = build(GP_PLAN, sol(GP_CODE, GP_VALUE, GP_NEED), store=gross_profit_store(oversized=True), config=CAP2)
        run = h.agent.run(Q_GP)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(len(h.invocations), 2)
        self.assertEqual(schemas(h), ["QueryPlan", "SolutionDraft"])
        self.assertEqual((h.agent.locator_calls, run.llm_calls), (2, 2))

    def test_counts_survive_a_propagated_exception(self):
        h = build(GP_PLAN, RuntimeError("boom"), store=gross_profit_store(), config=CAP2)
        with self.assertRaisesRegex(RuntimeError, "boom"):  # not an llm error: the locator propagates it
            h.agent.run(Q_GP)
        self.assertEqual(h.invocations, [])  # the spy records on return only; the raising invocation is missed
        self.assertEqual(h.agent.locator_calls, 1)  # CappedLocator counted it before delegating
        self.assertEqual(schemas(h), ["QueryPlan", "PointerAnswer"])


class OrchestrationSnapshotTest(unittest.TestCase):  # Task 13 review finding 1: P7 on a propagated exception
    def test_snapshot_survives_a_propagated_exception_and_resets_per_run(self):
        for decider, orchestrator in (("python_default", FIXED_ORCH), ("llm", LLM_ORCH)):
            with self.subTest(decider):
                initial = iter([0, 0, RuntimeError("boundary probe failed"), 0, 0])  # start, P13 boundary

                def initial_retrieval_calls():  # the controller reads it before it creates the question state
                    step = next(initial)
                    if isinstance(step, Exception):
                        raise step
                    return step

                policy = ScriptedLlmPolicy(("gather", 0), ("repair", 0), ("gather", 0)) if decider == "llm" else None
                h = build(ACB_PLAN, sol(AVG_CODE, "1", AVG_NEED), RuntimeError("later solver failure"),
                          ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), orchestrator=orchestrator, policy=policy,
                          retrieval_calls=initial_retrieval_calls)
                self.assertIsNone(h.agent.orchestration)  # before the first run
                with self.assertRaisesRegex(RuntimeError, "later solver failure"):  # propagates unchanged
                    h.agent.run(Q_ACB)
                snapshot = h.agent.orchestration
                self.assertEqual(set(snapshot), {"decisions", "plans", "used", "reasks", "initial_retrieval_calls"})
                self.assertEqual([(d["fork"], d["action"], d["decider"], d["call"]) for d in snapshot["decisions"]],
                                 [("F3", "gather", decider, None if decider == "python_default" else 0),
                                  ("F4", "repair", decider, None if decider == "python_default" else 1)])
                self.assertEqual(snapshot["used"], dict(USED_NONE, solves=2, gathers=1))  # spent before the raise
                self.assertEqual((snapshot["reasks"], snapshot["initial_retrieval_calls"]), (0, 0))
                self.assertEqual([p["status"] for p in snapshot["plans"]], ["active"])
                self.assertEqual(json.loads(json.dumps(snapshot, allow_nan=False)), snapshot)  # plain JSON data
                self.assertEqual(schemas(h), ["QueryPlan", "SolutionDraft", "SolutionDraft"])
                self.assertEqual(h.agent.locator_calls, 0)
                with self.assertRaisesRegex(RuntimeError, "boundary probe failed"):  # no question state yet
                    h.agent.run(Q_ACB)
                self.assertIsNone(h.agent.orchestration)  # reset when the run started: nothing of question 1
                self.assertEqual((h.agent.locator_calls, len(h.calls)), (0, 3))  # and no LLM call
                run = h.agent.run(Q_ACB)
                self.assertEqual(run.status, "answered", run.text)
                self.assertEqual(h.agent.orchestration, run.orchestration)  # the returned record, unchanged
                self.assertEqual(forks(run), [("F3", "gather")])
                self.assertEqual(run.orchestration["used"], dict(USED_NONE, solves=1, gathers=1))


class RepeatedFlagTest(unittest.TestCase):  # review F3: §5.4 code key of each execution, not of the draft's first
    def test_avg_balance_rerun_after_gather_is_not_repeated(self):
        policy = ScriptedPolicy(("F3", "repair"), ("F3", "gather"), ("F4", "refuse"))
        h = build(ACB_PLAN, sol(AVG_CODE, "1", AVG_NEED), sol(AVG_CODE, "1", AVG_NEED), policy=policy)
        run = h.agent.run(Q_ACB)
        self.assertEqual(forks(run), [("F3", "repair"), ("F3", "gather"), ("F4", "refuse")])
        self.assertEqual(solves(run), [1, 2, 2])  # the re-run keeps the draft's attempt number (P8)
        self.assertEqual(schemas(h).count("SolutionDraft"), 2)
        flags = [[(a["number"], a["outcome"], a["repeated"]) for a in seen[2]["attempts"]] for seen in policy.seen]
        self.assertEqual(flags, [
            [(1, "data_failure", False)],
            [(1, "data_failure", False), (2, "data_failure", True)],  # same draft, same active keys as attempt 1
            [(1, "data_failure", False), (2, "gates_failed", False)],  # re-run with the gathered 2021 key: new
        ])
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))


class DecisionContractTest(unittest.TestCase):  # review F2: P6 call/valid, P7 reasks, §5.5 (offline doubles)
    def test_call_indices_validity_and_reasks(self):
        policy = ScriptedLlmPolicy(("repair", 1), ("repair", 0), ("repair", 0))
        h = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23)] * 4, orchestrator=LLM_ORCH, policy=policy)
        run = h.agent.run(Q_LOOKUP)
        decisions = run.orchestration["decisions"]
        self.assertEqual([(d["action"], d["decider"], d["valid"], d["call"]) for d in decisions], [
            ("repair", "llm", False, 1),  # calls 0 (invalid) and 1 (the re-ask it rests on)
            ("repair", "llm", True, 2),
            ("repair", "llm", True, 3),
            ("refuse", "python_default", True, None)])  # a single legal action: no decision call
        self.assertEqual(run.orchestration["reasks"], 1)
        self.assertEqual(len(policy.seen), 3)
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))

    def test_invalid_output_exhaustion_refuses_without_a_default_action(self):  # §5.5, §8.2 item 7
        cases = {
            "F2": (dict(replies=(GP_PLAN,), store=gross_profit_store(), config=CAP2), Q_GP,
                   ["locate", "solve", "refuse"], dict(USED_NONE)),
            "F3": (dict(replies=(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED))), Q_ACB,
                   ["replan", "gather", "repair", "refuse"], dict(USED_NONE, solves=1)),
            "F4": (dict(replies=(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23))), Q_LOOKUP,
                   ["replan", "repair", "refuse"], dict(USED_NONE, solves=1)),
        }
        for fork, (kwargs, question, legal, used) in cases.items():
            with self.subTest(fork):
                replies = kwargs.pop("replies")
                h = build(*replies, orchestrator=LLM_ORCH, policy=ScriptedLlmPolicy(("invalid", 2)), **kwargs)
                run = h.agent.run(question)
                self.assertEqual((run.status, run.reason, run.text),
                                 ("refused", "orchestrator_invalid", "Bộ điều phối trả về lựa chọn không hợp lệ."))
                (decision,) = run.orchestration["decisions"]
                self.assertEqual((decision["fork"], decision["legal"], decision["action"], decision["targets"],
                                  decision["decider"], decision["valid"], decision["call"]),
                                 (fork, legal, "refuse", None, "llm", False, 1))
                self.assertEqual((run.orchestration["reasks"], run.orchestration["used"]), (1, used))
                self.assertNotIn("PointerAnswer", schemas(h))  # locate is never substituted
                self.assertEqual(h.invocations, [])
                self.assertEqual(h.agent.locator_calls, 0)
                self.assertEqual(schemas(h).count("SolutionDraft"), 0 if fork == "F2" else 1)
        no_reask = OrchestratorConfig(policy="llm", max_replans=1, max_reasks=0)
        h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), orchestrator=no_reask,
                  policy=ScriptedLlmPolicy(("invalid", 1)))
        run = h.agent.run(Q_LOOKUP)
        self.assertEqual((run.reason, run.orchestration["reasks"], run.orchestration["decisions"][0]["call"]),
                         ("orchestrator_invalid", 0, 0))

    def test_unavailable_decision_keeps_consumed_calls_and_reasks(self):  # second review: error, not invalid
        cases = {
            "first call": (("unavailable", 1),), "after a malformed reply": (("unavailable", 2),),
            "after an earlier re-ask": (("repair", 1), ("unavailable", 2)),
        }
        expected = {"first call": (0, []), "after a malformed reply": (1, []),
                    "after an earlier re-ask": (2, [("repair", False, 1)])}
        for name, script in cases.items():
            with self.subTest(name):
                policy = ScriptedLlmPolicy(*script)
                h = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23)] * 2, orchestrator=LLM_ORCH, policy=policy)
                run = h.agent.run(Q_LOOKUP)
                self.assertEqual((run.status, run.reason), ("error", "llm_unavailable"))
                reasks, decisions = expected[name]
                self.assertEqual(run.orchestration["reasks"], reasks)
                self.assertEqual([(d["action"], d["valid"], d["call"]) for d in run.orchestration["decisions"]],
                                 decisions)  # no record for the unavailable decision, no substituted action
                self.assertEqual(run.orchestration["used"]["solves"], len(decisions) + 1)
        policy = ScriptedLlmPolicy(("unavailable", 1), ("repair", 0), ("refuse", 0))  # counter spans runs
        h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23),
                  sol(IE_2023_CODE, "5", IE23), orchestrator=LLM_ORCH, policy=policy)
        self.assertEqual(h.agent.run(Q_LOOKUP).orchestration["reasks"], 0)
        second = h.agent.run(Q_LOOKUP)
        self.assertEqual(second.orchestration["decisions"][0]["call"], 0)  # indices restart with each run

    def test_refuse_is_legal_at_every_fork(self):  # so no reachable fork lacks it for orchestrator_invalid
        for fork in FORKS:
            for budget in (Budget(0, 0, 0, 0), Budget(1, 1, 1, 1)):
                for flags in ((False, False, False), (True, True, True)):
                    legal = legal_actions(fork, budget, gather_needs=flags[0], locate_open=flags[1],
                                          failure_observed=flags[2])
                    self.assertEqual(legal[-1], "refuse", (fork, budget, flags))

    def test_contract_violations_raise(self):
        class PythonReasks(ScriptedPolicy):
            def choose(self, fork, legal, observation, eligible):
                return Choice("repair", reasks=1)

        class PythonInvalid(ScriptedPolicy):
            def choose(self, fork, legal, observation, eligible):
                raise OrchestratorInvalid(2)

        class Uncounted(ScriptedLlmPolicy):  # reports a re-ask its counter never saw
            def choose(self, fork, legal, observation, eligible):
                self.calls += 1
                return Choice("repair", reasks=1)

        cases = {
            "too few calls for exhaustion": (LLM_ORCH, ScriptedLlmPolicy(("invalid", 1))),
            "counter disagrees with reasks": (LLM_ORCH, Uncounted()),
            "too many re-asks": (LLM_ORCH, ScriptedLlmPolicy(("repair", 2))),
            "python re-asks": (FIXED_ORCH, PythonReasks()),
            "python invalid": (FIXED_ORCH, PythonInvalid()),
        }
        for name, (orchestrator, policy) in cases.items():
            with self.subTest(name):
                h = build(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), sol(IE_2023_CODE, "5", IE23),
                          orchestrator=orchestrator, policy=policy)
                with self.assertRaises(RuntimeError):
                    h.agent.run(Q_LOOKUP)
                self.assertEqual(schemas(h).count("SolutionDraft"), 1)
        with self.assertRaises(ValueError):
            Choice("repair", reasks=-1)
        with self.assertRaises(TypeError):
            Choice("repair", reasks=True)
        with self.assertRaises(ValueError):
            OrchestratorInvalid(0)
        uncounted = types.SimpleNamespace(decider="llm", choose=lambda *args: Choice("refuse"))
        with self.assertRaisesRegex(TypeError, "counter"):
            build(orchestrator=LLM_ORCH, policy=uncounted)

    def test_fixed_decisions_are_unchanged(self):  # P6 for Python: valid, no call, no re-ask
        run = build(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23)] * 4).agent.run(Q_LOOKUP)
        self.assertEqual({(d["decider"], d["valid"], d["call"]) for d in run.orchestration["decisions"]},
                         {("python_default", True, None)})
        self.assertEqual(run.orchestration["reasks"], 0)


if __name__ == "__main__":
    unittest.main()
