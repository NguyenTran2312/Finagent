"""Cross-arm contracts, integration and final verification (plan Task 16; spec §8.2, §9, §10.5, §11.5, §11.7).

- ``LegacyDifferencesTest`` (§11.5): one test per documented difference between Fixed Adaptive RAG and the historical
  ``agentic_rag``, and equal behaviour where no difference is triggered.
- ``FairnessTest`` (§9.3, §11.7): shared-stage prompts are byte-identical across Advanced, Fixed and Dynamic up to the
  first adaptation, in every harness scenario.
- ``TerminationPropertyTest`` (§8.2, §11.7): the committed controller under 200 seeded random policies (an ``llm``
  decider over random orchestrator replies, valid or not, and a random Python decider) stays within the §8 bounds.
- ``EndToEndTest``: the three arms through ``scripts/run_experiment.py`` (manifest v4, binding, factory, runner,
  records, per-call usage sidecar, resume reconciliation) and ``scripts/score_experiment.py`` for the three pairs.

Everything is offline and deterministic: scripted LLM replies, in-memory report stores, a stub retriever, a fixed
git state. No model, GPU, PostgreSQL, network or paid call; a passing test here is not evidence of live behaviour,
and the synthetic outcomes below are fixtures, not research results.
"""

import collections
import contextlib
import copy
import dataclasses
import io
import json
import logging
import os
import pickle
import random
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from config.settings import OrchestratorConfig, load_orchestrator_config
from src.agent.adaptive import AdaptiveAgent
from src.agent.answer import refusal_text
from src.agent.experiment import (
    ADAPTIVE_FIELDS,
    MANIFEST_VERSION,
    StageCounter,
    experiment_config,
    manifest_id,
    open_runner,
)
from src.agent.llm import CountingLlm, LlmMalformedOutput, LlmUnavailable
from src.agent.metrics import MetricChoices
from src.agent.orchestrator import ACTIONS, FORKS, REFUSALS, fork_bound
from src.agent.policy import Choice, LlmPolicy, OrchestratorDecision
from src.agent.solver import UNDECLARED_DATA, NeedModel, SolutionDraft
from src.calculation import sandbox
from src.calculation.helpers import Trace, build_helpers
from src.extraction.extractor import LeafExtractor
from src.extraction.llm_fallback import PointerAnswer
from src.query_paraphrase import QueryParaphraser, QueryPlan
from tests import golden_harness
from tests.agent_fixtures import ScriptedLlm, planner_env
from tests.extraction_fixtures import ACB_BS_2022
from tests.golden_harness import (
    FIXTURE_ORCHESTRATOR,
    GOLDEN_DIR,
    SCENARIOS,
    adaptive_agent,
    golden_manifest,
    run_scenario,
)
from tests.test_agent_adaptive import FIXED as FIXED_CONFIG
from tests.test_agent_adaptive import (
    ACB_ALT,
    ACB_PLAN,
    AVG_CODE,
    AVG_NEED,
    AVG_VALUE,
    CHANGE_ALT,
    CHANGE_VALUE,
    CODE_2021,
    IE21,
    IE22,
    IE23,
    IE_2022_CODE,
    IE_2023_CODE,
    IE_2023_VALUE,
    LOOKUP_PLAN,
    NO_CHOICE,
    NOT_PRESENT,
    PLAN_2021,
    Q_2021,
    Q_ACB,
    Q_LOOKUP,
    Q_TWO,
    Q_UNMAPPED,
    TA22,
    TA_CODE,
    TA_VALUE,
    TWO_PLAN,
    UNMAPPED_PLAN,
    ScriptedPolicy,
    blank_prior_store,
    build,
    forks,
    schemas,
    sol,
)
from tests.test_agent_experiment import BAD_YEAR_PLAN, CHANGE_CODE, CHANGE_PLAN, Q_CHANGE, _index_dirs, _load_script
from tests.test_agent_isolation import (
    ADAPTIVE,
    ORCH,
    DecisionUsageStub,
    FixedEchoLlm,
    non_orchestrator_calls,
    observation_of,
    run_arm,
    strip_permitted,
)
from tests.test_extraction_extractor import default_store, is_rows, ranks_first_variant, templates, tree, variant_store
from tests.test_extraction_retrieval import FakeRetriever, ranked
from tests.test_query_validation import REGISTRY, SETTINGS, plan, sq
from tests.test_score_experiment import ISCLOSE, gold, score

ADVANCED, LEGACY, FIXED, DYNAMIC = "advanced_rag", "agentic_rag", "fixed_adaptive_rag", "dynamic_agentic_rag"
LEGACY_CONFIG = experiment_config(LEGACY)
NEW_REASONS = frozenset({"evidence_omitted", "orchestrator_invalid"})  # §11.5: codes the legacy loop never emits
P7_KEYS = {"decisions", "plans", "used", "reasks", "initial_retrieval_calls"}
_MAX_REPLANS_ENV = "FINAGENT_ORCHESTRATOR_MAX_REPLANS"


@contextlib.contextmanager
def env(**values):
    """Set (a str) or remove (None) only the named environment variables, then restore those keys alone
    (``mock.patch.dict`` refills the whole environment, which drops empty entries on Windows)."""
    saved = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def scenario(system: str, name: str) -> dict:
    """One harness scenario (golden or §11.8 adaptive) of Advanced, legacy or Fixed, through ``run_scenario``."""
    with mock.patch.dict(SCENARIOS, ADAPTIVE):
        return run_scenario(system, name, build=adaptive_agent if system == FIXED else None)


def behaviour(record: dict) -> dict:
    """A record without what only identifies the arm (§11.5): ``system``, the adaptive ``orchestrator`` block,
    the ``orchestration`` record and ``telemetry.locator_calls``. Everything else is behaviour."""
    record = copy.deepcopy(record)
    for key in ("system", "orchestrator", "orchestration"):
        record.pop(key, None)
    record["telemetry"].pop("locator_calls", None)
    return record


def decided(record: dict) -> list:
    return [(d["fork"], d["action"]) for d in record["orchestration"]["decisions"]]


def keys(record: dict) -> set:
    return {(e["leaf_id"], e["ticker"], e["year"]) for e in record["evidence"]}


def steps(run) -> list:
    return [(e.kind, e.data["number"], e.data["outcome"]) if e.kind == "solve" else (e.kind,) for e in run.events]


# Harness scenarios that trigger a documented §11.5 difference. Every other harness scenario triggers none.
DIFFERING = {
    "data_not_gathered": "authorization: its drafts read VJC 2022, outside A for a 2023 lookup",
    "locator_found": "locator deferral (S3)",
    "locator_rejected": "locator deferral (S3)",
    "locator_fallback_error": "locator deferral (S3)",
    "locator_skipped": "locator deferral (S3)",
}


class LegacyDifferencesTest(unittest.TestCase):  # §11.5, one test per difference
    def test_execute_first_at_f3(self):
        """Legacy gathers a declared need before running the draft; Fixed runs it first, then F3 gathers and the
        same draft (same number, no new SolutionDraft) re-runs."""
        legacy = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), config=LEGACY_CONFIG, legacy=True)
        fixed = build(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED))
        lrun, frun = legacy.agent.run(Q_ACB), fixed.agent.run(Q_ACB)
        self.assertEqual(steps(lrun), [("plan",), ("metrics",), ("gather",), ("gather",), ("solve", 1, "passed"),
                                       ("answer",)])
        self.assertEqual(steps(frun), [("plan",), ("metrics",), ("gather",), ("solve", 1, "repair"), ("gather",),
                                       ("solve", 1, "passed"), ("answer",)])
        self.assertEqual(forks(frun), [("F3", "gather")])
        self.assertEqual(frun.orchestration["decisions"][0]["legal"], ["replan", "gather", "repair", "refuse"])
        self.assertEqual(frun.orchestration["used"], {"plan_repairs": 0, "replans": 0, "solves": 1, "gathers": 1})
        self.assertEqual(schemas(legacy), schemas(fixed))  # one SolutionDraft each: the re-run is not a call
        for field in ("status", "reason", "text", "answer", "sources"):
            self.assertEqual(getattr(lrun, field), getattr(frun, field), field)
        self.assertEqual(lrun.status, "answered")
        # Records: P8a folds the re-run into one attempt, so the recorded behaviour is equal.
        self.assertEqual(behaviour(scenario(LEGACY, "adaptive_gather")["record"]),
                         behaviour(scenario(FIXED, "adaptive_gather")["record"]))

    def test_unauthorized_need_f4_where_legacy_gathers(self):
        """A need outside ``A``: legacy gathers it like any other; Fixed never gathers it, and alone it goes to F4."""
        legacy, fixed = scenario(LEGACY, "unauthorized_only")["record"], scenario(FIXED, "unauthorized_only")["record"]
        ie22 = ("interest_expense", "VJC", 2022)
        self.assertEqual((legacy["status"], legacy["reason"]), ("answered", None))
        self.assertIn(ie22, keys(legacy))
        self.assertEqual((fixed["status"], fixed["reason"]), ("refused", "gates_failed"))
        self.assertEqual(keys(fixed), {("interest_expense", "VJC", 2023)})
        self.assertEqual(decided(fixed), [("F4", "repair")] * 3 + [("F4", "refuse")])
        self.assertNotIn("gather", fixed["orchestration"]["decisions"][0]["legal"])
        self.assertEqual(fixed["orchestration"]["used"]["gathers"], 0)
        self.assertEqual(fixed["text"], refusal_text("gates_failed", [UNDECLARED_DATA]))
        # With an authorized ungathered need beside it, F3 gathers the authorized need only.
        legacy, fixed = (scenario(s, "unauthorized_with_ungathered")["record"] for s in (LEGACY, FIXED))
        self.assertEqual((legacy["status"], fixed["status"]), ("answered", "answered"))
        self.assertIn(ie22, keys(legacy))
        self.assertNotIn(ie22, keys(fixed))
        self.assertEqual(decided(fixed), [("F3", "gather")])

    def test_locator_deferral_order(self):
        """S3: legacy locates each leaf right after its own search; Fixed searches every leaf first, then locates.
        The same (key, document) invocations, outcomes and retrieval calls; only the interleaving differs."""
        observed = {}
        for name, config, legacy in (("legacy", LEGACY_CONFIG, True), ("fixed", FIXED_CONFIG, False)):
            retriever = ranks_first_variant()
            h = build(TWO_PLAN, *[NOT_PRESENT] * 6, sol(IE_2023_CODE, "-1950.25", IE23), store=variant_store(),
                      config=config, retriever=retriever, legacy=legacy)
            order, rank = [], retriever.rank

            def traced(ticker, scope, year, leaf, rank=rank, h=h, order=order):
                order.append((leaf.id, len(h.invocations)))  # locator invocations made before this search
                return rank(ticker, scope, year, leaf)

            retriever.rank = traced
            observed[name] = (h.agent.run(Q_TWO), h, order, retriever.calls)
        (lrun, lh, lorder, lcalls), (frun, fh, forder, fcalls) = observed["legacy"], observed["fixed"]
        self.assertEqual(lorder, [("interest_expense", 0), ("cost_of_goods_sold", 3)])
        self.assertEqual(forder, [("interest_expense", 0), ("cost_of_goods_sold", 0)])
        self.assertEqual(len(lh.invocations), 6)
        self.assertEqual(lh.invocations, fh.invocations)
        self.assertEqual(lcalls, fcalls)
        self.assertEqual(schemas(lh), schemas(fh))
        self.assertEqual(lrun.evidence, frun.evidence)
        self.assertEqual((lrun.status, lrun.reason), (frun.status, frun.reason))
        # The harness locator scenarios: the deferral changes no recorded behaviour, no call and no retrieval.
        for name in (n for n, why in DIFFERING.items() if why.startswith("locator")):
            with self.subTest(name):
                legacy, fixed = scenario(LEGACY, name), scenario(FIXED, name)
                self.assertIn("PointerAnswer", [s for s, _ in legacy["calls"]])
                self.assertEqual(behaviour(legacy["record"]), behaviour(fixed["record"]))
                self.assertEqual((legacy["calls"], legacy["retrieval"]), (fixed["calls"], fixed["retrieval"]))

    def test_f6_g1(self):
        """A repair that drops a requirement of an earlier attempt: legacy finalizes it; Fixed's G1 blocks it."""
        legacy, fixed = scenario(LEGACY, "adaptive_g1"), scenario(FIXED, "adaptive_g1")
        lrec, frec = legacy["record"], fixed["record"]
        self.assertEqual((lrec["status"], lrec["reason"]), ("answered", None))
        self.assertEqual([(a["number"], a["outcome"]) for a in lrec["verification"]["attempts"]],
                         [(1, "repair"), (2, "passed")])
        self.assertEqual((frec["status"], frec["reason"], frec["answer"]), ("refused", "evidence_omitted", None))
        self.assertEqual(decided(frec), [("F4", "repair"), ("F6", "repair"), ("F6", "repair"), ("F6", "refuse")])
        self.assertEqual(frec["text"], refusal_text("evidence_omitted", ["interest_expense VJC 2022 (hợp nhất)"]))
        self.assertEqual([s for s, _ in legacy["calls"]].count("SolutionDraft"), 2)
        self.assertEqual([s for s, _ in fixed["calls"]].count("SolutionDraft"), 4)
        self.assertEqual(fixed["calls"][:len(legacy["calls"])], legacy["calls"])  # same prompts until G1

    def test_new_reason_codes(self):
        """``evidence_omitted`` (F6, test_f6_g1) and ``orchestrator_invalid`` (§5.5) are new: the legacy goldens
        recorded at d735b2c never carry them, and the same scripted inputs end differently in legacy."""
        paths = [golden_harness.golden_path(LEGACY, name) for name in golden_harness.SCENARIOS]
        self.assertEqual({path.name for path in (GOLDEN_DIR / LEGACY).glob("*.json")} - {"manifest.json"},
                         {path.name for path in paths})  # one recorded golden per scenario, beside the manifest
        reasons = {json.loads(path.read_text(encoding="utf-8"))["record"]["reason"] for path in paths}
        self.assertFalse(reasons & NEW_REASONS, reasons)
        self.assertIn("gates_failed", reasons)
        self.assertEqual(REFUSALS["F6"], "evidence_omitted")
        for code in NEW_REASONS:
            self.assertTrue(refusal_text(code, ()))

        class InvalidOrchestrator(ScriptedLlm):  # a near-miss action every time: invalid, re-asked once, refused
            def __call__(self, prompt, schema):
                if schema is OrchestratorDecision:
                    return OrchestratorDecision(action=" repair")
                return super().__call__(prompt, schema)

        with mock.patch.object(golden_harness, "ScriptedLlm", InvalidOrchestrator):
            dyn = run_scenario(DYNAMIC, "gates_failed")["record"]
        legacy = scenario(LEGACY, "gates_failed")["record"]
        self.assertEqual((legacy["status"], legacy["reason"]), ("refused", "gates_failed"))
        self.assertEqual((dyn["status"], dyn["reason"]), ("refused", "orchestrator_invalid"))
        self.assertEqual(dyn["text"], refusal_text("orchestrator_invalid", ()))
        (entry,) = dyn["orchestration"]["decisions"]
        self.assertEqual((entry["fork"], entry["action"], entry["decider"], entry["valid"], entry["call"]),
                         ("F4", "refuse", "llm", False, 1))
        self.assertEqual(dyn["orchestration"]["reasks"], 1)
        self.assertEqual(dyn["telemetry"]["llm_calls_by_stage"][ORCH], 2)
        self.assertEqual(dyn["orchestration"]["used"]["solves"], 1)  # no default action was substituted

    def test_need_classification_differences(self):
        """The §4.2 table rows reachable end to end: a need the legacy ``Gatherer.unmet`` treats as missing evidence
        (or as ``UNDECLARED_DATA``) is invalid draft usage in Fixed (step 0, F4), and is never gathered there."""
        no_locator = {"locator_enabled": False}  # these rows need no locator; both arms equally
        rows = {
            "inapplicable": (NeedModel(node_id="interest_expense", ticker="XYZ", year=2023), "applicability",
                             ("refused", "facts_missing"), {("interest_expense", "XYZ", 2023)}),
            "fact_on_derived": (NeedModel(node_id="gross_profit", ticker="VJC", year=2023, helper="fact"),
                                "helper_node", ("refused", "facts_missing"),
                                {("gross_profit_reported", "VJC", 2023), ("cost_of_goods_sold", "VJC", 2023)}),
            "avg_on_flow": (NeedModel(node_id="interest_expense", ticker="VJC", year=2023, helper="avg_balance"),
                            "helper_node", ("refused", "gates_failed"), {("interest_expense", "VJC", 2022)}),
        }
        for name, (need, check, legacy_end, legacy_gathered) in rows.items():
            with self.subTest(name):
                helper = need.helper if need.helper != "metric" else "fact"
                code = (f'def solution():\n    return answer({helper}("{need.node_id}", "{need.ticker}", '
                        f'{need.year}), "ty")\n')
                legacy = build(LOOKUP_PLAN, *[sol(code, "1", need)] * 4, legacy=True,
                               config=dataclasses.replace(LEGACY_CONFIG, **no_locator)).agent.run(Q_LOOKUP)
                policy = ScriptedPolicy(("F4", "refuse"))
                fixed = build(LOOKUP_PLAN, sol(code, "1", need), policy=policy,
                              config=dataclasses.replace(FIXED_CONFIG, **no_locator)).agent.run(Q_LOOKUP)
                gathered = {(log.leaf_id, log.ticker, log.year) for log in legacy.evidence}
                self.assertEqual((legacy.status, legacy.reason), legacy_end)
                self.assertLessEqual(legacy_gathered, gathered)
                self.assertEqual((fixed.status, fixed.reason), ("refused", "gates_failed"))
                self.assertEqual({(log.leaf_id, log.ticker, log.year) for log in fixed.evidence},
                                 {("interest_expense", "VJC", 2023)})
                self.assertEqual(forks(fixed), [("F4", "refuse")])
                self.assertEqual(fixed.orchestration["decisions"][0]["legal"], ["replan", "repair", "refuse"])
                latest = policy.seen[0][2]["attempts"][-1]
                self.assertEqual([entry["check"] for entry in latest["invalid"]], [check])
                self.assertEqual((latest["ungathered"], latest["unauthorized"]), ([], []))
        # Not satisfiable with a cached non-Found key and a key absent from the cache: legacy unmet at once,
        # Fixed ungathered (F3) first, unmet (F5) only after the gather.
        legacy, fixed = (scenario(s, "adaptive_gather_then_unmet")["record"] for s in (LEGACY, FIXED))
        self.assertEqual((legacy["reason"], legacy["calculation"]["attempts"]), ("facts_missing", 1))
        self.assertEqual(decided(fixed), [("F3", "gather"), ("F5", "refuse")])
        self.assertEqual(fixed["reason"], "facts_missing")

    def test_system_and_orchestrator_block(self):
        """§9.1: the same AgentConfig; Fixed records carry its system, orchestrator block, P7 orchestration and the
        locator count, legacy records none of them; manifests differ in ``system`` and ``orchestrator`` only."""
        self.assertEqual(experiment_config(FIXED), experiment_config(LEGACY))
        self.assertEqual(experiment_config(FIXED), experiment_config(DYNAMIC))
        advanced = dataclasses.asdict(experiment_config(ADVANCED))
        self.assertEqual({k for k, v in dataclasses.asdict(experiment_config(FIXED)).items() if advanced[k] != v},
                         set(ADAPTIVE_FIELDS))
        legacy, fixed = scenario(LEGACY, "lookup")["record"], scenario(FIXED, "lookup")["record"]
        self.assertEqual((legacy["system"], fixed["system"]), (LEGACY, FIXED))
        for key in ("orchestrator", "orchestration"):
            self.assertNotIn(key, legacy)
        self.assertNotIn("locator_calls", legacy["telemetry"])
        self.assertEqual(fixed["orchestrator"], {"policy": "python_default", "max_replans": 1, "max_reasks": 1})
        self.assertEqual(fixed["orchestrator"], FIXTURE_ORCHESTRATOR[FIXED].model_dump())
        self.assertEqual(set(fixed["orchestration"]), P7_KEYS)
        self.assertEqual(fixed["telemetry"]["locator_calls"], 0)
        self.assertEqual(legacy["config"], fixed["config"])
        with env(**{_MAX_REPLANS_ENV: None}):
            manifests = {system: golden_manifest(system) for system in (LEGACY, FIXED)}
        self.assertEqual(manifests[LEGACY]["orchestrator"], None)
        self.assertEqual(manifests[FIXED]["orchestrator"], load_orchestrator_config(FIXED).model_dump())
        self.assertEqual(manifests[FIXED]["manifest_version"], MANIFEST_VERSION)
        self.assertEqual({k for k in manifests[FIXED] if manifests[FIXED][k] != manifests[LEGACY].get(k)},
                         {"system", "orchestrator"})

    def test_scenarios_without_any_difference_have_equal_behaviour(self):
        names = [name for name in SCENARIOS if name not in DIFFERING]
        self.assertLessEqual(set(DIFFERING), set(SCENARIOS))
        self.assertGreaterEqual(len(names), 15)
        for name in names:
            with self.subTest(name):
                legacy, fixed = scenario(LEGACY, name), scenario(FIXED, name)
                self.assertEqual(behaviour(legacy["record"]), behaviour(fixed["record"]))
                self.assertEqual(legacy["calls"], fixed["calls"])  # (schema, prompt), in order
                self.assertEqual(legacy["retrieval"], fixed["retrieval"])
                self.assertNotIn(fixed["record"]["reason"], NEW_REASONS)


class FairnessTest(unittest.TestCase):  # §9.3, §9.5 item 3, §11.7
    def test_shared_stage_prompts_identical_up_to_first_adaptation(self):  # three arms, every scenario
        """Advanced makes at most one SolutionDraft and no decision, so its whole call sequence lies before any
        adaptation, except that the adaptive arms defer the locator (§9.5 item 3): the prefix then ends at
        Advanced's first PointerAnswer. Up to there, Fixed and Dynamic (orchestrator calls aside: they are not a
        shared stage) make byte-identical ``(schema, prompt)`` calls and the same retrieval calls."""
        names = list(SCENARIOS) + list(ADAPTIVE)
        adapted = deferred = 0
        for name in names:
            with self.subTest(name):
                with mock.patch.dict(SCENARIOS, ADAPTIVE), \
                        mock.patch.object(golden_harness, "ScriptedLlm", FixedEchoLlm), \
                        mock.patch.object(golden_harness, "_UsageStub", DecisionUsageStub):
                    advanced = run_scenario(ADVANCED, name)
                (fixed, _), (dyn, _) = run_arm(FIXED, name), run_arm(DYNAMIC, name)
                shared = advanced["calls"]
                schemas_ = [s for s, _ in shared]
                k = schemas_.index("PointerAnswer") if "PointerAnswer" in schemas_ else len(shared)
                self.assertGreaterEqual(k, 1)
                self.assertLessEqual(schemas_.count("SolutionDraft"), 1)
                self.assertEqual(fixed["calls"][:k], shared[:k])
                self.assertEqual(non_orchestrator_calls(dyn)[:k], shared[:k])
                self.assertEqual(non_orchestrator_calls(dyn), fixed["calls"])  # §11.4, whole sequence
                if k == len(shared):
                    n = len(advanced["retrieval"])
                    self.assertEqual((fixed["retrieval"][:n], dyn["retrieval"][:n]), (advanced["retrieval"],) * 2)
                deferred += k < len(shared)
                adapted += len(fixed["calls"]) > len(shared)
        self.assertGreater(deferred, 0)  # not vacuous: the locator boundary is exercised
        self.assertGreater(adapted, 0)  # and so are calls after the first adaptation


# --- termination under random policies (§8.2) -----------------------------------------------------------------
def inprocess_sandbox(code, tree_, facts, context, *, timeout=2.0, startup_timeout=20.0):
    """``sandbox.run`` without its spawned process, for the 200-seed property only (a spawn per execution would
    take minutes on Windows): the same ``check_code``, literal rewrite, restricted builtins, helpers, ``_execute``
    and result encoding and interpretation. The fixture drafts below always terminate, so the timeout is moot."""
    rejections = sandbox.check_code(code)
    if rejections:
        first = rejections[0]
        return sandbox.ExecutionFailure("rejected", f"{first.node} at line {first.line}: {first.reason}",
                                        tuple(rejections))
    trace = Trace()
    namespace = {"__builtins__": sandbox._restricted_builtins(), **build_helpers(tree_, facts, context, trace),
                 "_num": sandbox._num, "_index": sandbox._index}
    exec(compile(sandbox._rewrite_literals(code), "<solution>", "exec", dont_inherit=True), namespace)
    return sandbox._interpret(pickle.loads(sandbox._encode(sandbox._execute(namespace["solution"], trace))))


LOOKUP_ALT = QueryPlan.model_validate(plan(Q_LOOKUP, sq(ticker="VJC", year=2023, metric="interest_expense",
                                                        unit="tỷ đồng", question="Chi phí lãi vay VJC 2023?")))
_UNAVAILABLE = LlmUnavailable("TimeoutError")
_MALFORMED = LlmMalformedOutput("ValidationError")
# name -> (question, store, config, first planner replies, replan candidates, drafts)
CASES = {
    "lookup": (Q_LOOKUP, default_store, FIXED_CONFIG, [LOOKUP_PLAN], [LOOKUP_PLAN, LOOKUP_ALT, BAD_YEAR_PLAN],
               [sol(IE_2023_CODE, IE_2023_VALUE, IE23), sol(IE_2023_CODE, "5", IE23),
                sol(IE_2022_CODE, "-1383.64", IE22), _MALFORMED]),
    "plan_repair": (Q_LOOKUP, default_store, FIXED_CONFIG, [BAD_YEAR_PLAN, LOOKUP_PLAN],
                    [LOOKUP_PLAN, LOOKUP_ALT, BAD_YEAR_PLAN],
                    [sol(IE_2023_CODE, IE_2023_VALUE, IE23), sol(IE_2023_CODE, "5", IE23)]),
    "change": (Q_CHANGE, default_store, FIXED_CONFIG, [CHANGE_PLAN], [CHANGE_PLAN, CHANGE_ALT, BAD_YEAR_PLAN],
               [sol(CHANGE_CODE, CHANGE_VALUE, IE23, IE22), sol(CHANGE_CODE, "5", IE23, IE22),
                sol(IE_2023_CODE, IE_2023_VALUE, IE23)]),
    "gather_unmet": (Q_ACB, blank_prior_store, FIXED_CONFIG, [ACB_PLAN], [ACB_PLAN, ACB_ALT],
                     [sol(AVG_CODE, AVG_VALUE, AVG_NEED), sol(TA_CODE, TA_VALUE, TA22), sol(AVG_CODE, "1", AVG_NEED)]),
    "gather": (Q_ACB, default_store, FIXED_CONFIG, [ACB_PLAN], [ACB_PLAN, ACB_ALT],
               [sol(AVG_CODE, AVG_VALUE, AVG_NEED), sol(TA_CODE, TA_VALUE, TA22), sol(AVG_CODE, "1", AVG_NEED)]),
    "locate": (Q_TWO, variant_store, dataclasses.replace(FIXED_CONFIG, max_locator_calls=4), [TWO_PLAN],
               [TWO_PLAN, BAD_YEAR_PLAN], [sol(IE_2023_CODE, "-1950.25", IE23), sol(IE_2023_CODE, "5", IE23)]),
    "unmet": (Q_2021, default_store, FIXED_CONFIG, [PLAN_2021], [PLAN_2021], [sol(CODE_2021, "-1", IE21)]),
    "unmapped": (Q_UNMAPPED, default_store, FIXED_CONFIG, [UNMAPPED_PLAN], [UNMAPPED_PLAN, LOOKUP_PLAN],
                 [sol(IE_2023_CODE, "5", IE23)]),
}


class RandomReplies:
    """A structured-LLM stand-in drawing every reply from ``rng``: the case's first planner replies, then random
    replan candidates (rarely ``LlmUnavailable``), drafts, locator answers and orchestrator decisions. A decision
    is unavailable, malformed, a near miss or an out-of-range ``locate`` a quarter of the time, else a random legal
    action."""

    def __init__(self, rng: random.Random, first, candidates, drafts):
        self.rng, self.first, self.candidates, self.drafts = rng, list(first), candidates, drafts

    def __call__(self, prompt, schema):
        rng = self.rng
        if schema is QueryPlan:
            reply = self.first.pop(0) if self.first else (
                _UNAVAILABLE if rng.random() < 0.05 else rng.choice(self.candidates))
        elif schema is SolutionDraft:
            reply = rng.choice(self.drafts)
        elif schema is PointerAnswer:
            reply = rng.choice([NOT_PRESENT, _UNAVAILABLE])
        elif schema is MetricChoices:
            reply = NO_CHOICE
        elif schema is OrchestratorDecision:
            observed = observation_of(prompt)
            legal, n = observed["legal"], len(observed["locator"]["targets"])
            draw = rng.random()
            if draw < 0.03:
                reply = _UNAVAILABLE  # a provider failure: propagates, the run ends with error
            elif draw < 0.1:
                reply = _MALFORMED
            elif draw < 0.2:
                reply = OrchestratorDecision(action=rng.choice(["Gather", " solve", "finalize", "repair_plan"]))
            elif draw < 0.25:
                reply = OrchestratorDecision(action="locate", targets=[n, n])
            else:
                action = rng.choice(legal)
                targets = sorted(rng.sample(range(n), rng.randint(1, n))) if action == "locate" else []
                reply = OrchestratorDecision(action=action, targets=targets)
        else:
            raise AssertionError(f"unexpected schema {schema.__name__}")
        if isinstance(reply, BaseException):
            raise reply
        return reply


class RandomPolicy:
    """A random Python decider: any legal action, ``locate`` on a random non-empty subset of the eligible targets."""

    decider = "python_default"

    def __init__(self, rng: random.Random):
        self.rng = rng

    def choose(self, fork, legal, observation, eligible):
        action = self.rng.choice(legal)
        if action != "locate":
            return Choice(action)
        return Choice(action, tuple(k for k in eligible if self.rng.random() < 0.5) or eligible[:1])


class TerminationPropertyTest(unittest.TestCase):  # §8.2, §11.7
    def run_seed(self, seed: int):
        rng = random.Random(seed)
        name = sorted(CASES)[(seed // 2) % len(CASES)]
        question, store, config, first, candidates, drafts = CASES[name]
        llm_decider = seed % 2 == 0
        orchestrator = OrchestratorConfig(policy="llm" if llm_decider else "python_default",
                                          max_replans=rng.choice([0, 1, 2]), max_reasks=rng.choice([0, 1]))
        stages = StageCounter(RandomReplies(rng, first, candidates, drafts))
        llm = CountingLlm(stages)
        paraphraser = QueryParaphraser(lambda p: llm(p, QueryPlan), registry=REGISTRY, settings=SETTINGS,
                                       provider_errors=(LlmUnavailable,))
        reports = store()
        factory = lambda locator: LeafExtractor(reports, tree, templates, fallback=locator)  # noqa: E731
        policy = LlmPolicy(llm, orchestrator.max_reasks) if llm_decider else RandomPolicy(rng)
        agent = AdaptiveAgent(paraphraser, tree, templates, factory, llm, config, orchestrator, semantic=None,
                              policy=policy)
        return name, config, orchestrator, policy, agent, stages, agent.run(question)

    def test_bounds_hold_under_random_policies(self):
        coverage = collections.Counter()
        with mock.patch.object(sandbox, "run", inprocess_sandbox):
            for seed in range(200):  # RandomPolicy(random.Random(seed)) or LlmPolicy over random replies
                with self.subTest(seed=seed):
                    name, config, orch, policy, agent, stages, run = self.run_seed(seed)
                    llm_decider = policy.decider == "llm"
                    counts, o = stages.counts, run.orchestration
                    self.assertIsNotNone(o)  # the question state existed: the controller ran
                    decisions = o["decisions"]
                    calls = counts[OrchestratorDecision.__name__]
                    llm_decisions = [d for d in decisions if d["decider"] == "llm"]
                    # A decision call that raised LlmUnavailable leaves its fork unlogged; its calls stay counted.
                    unlogged = calls - o["reasks"] - len(llm_decisions)
                    self.assertIn(unlogged, (0, 1))
                    if unlogged:
                        self.assertEqual((run.status, run.reason), ("error", "llm_unavailable"))
                    opened = len(decisions) + unlogged
                    q_p, q_r, q_s, q_g = (config.max_plan_repairs, orch.max_replans, 1 + config.max_repairs,
                                          config.max_gather_rounds)
                    bound = q_p + 2 * q_r + q_s + q_g + 2  # §8.2
                    self.assertEqual(fork_bound(config, orch), bound)
                    self.assertLessEqual(opened, bound)
                    self.assertEqual(q_s, 4)
                    self.assertLessEqual(counts["SolutionDraft"], q_s)
                    self.assertEqual(o["used"]["solves"], counts["SolutionDraft"])  # every draft spends Q_s
                    self.assertLessEqual(counts["QueryPlan"], 1 + q_p + q_r)  # §8.3
                    self.assertLessEqual(len(o["plans"]), 1 + q_r)
                    self.assertLessEqual(counts["MetricChoices"], max(1, len(o["plans"])))
                    self.assertLessEqual(counts["PointerAnswer"], agent.locator_calls)
                    self.assertLessEqual(agent.locator_calls, config.max_locator_calls)
                    self.assertLessEqual(calls, 2 * opened)
                    terminal_invalid = run.reason == "orchestrator_invalid"
                    if llm_decider:
                        self.assertEqual(calls, policy.calls)
                        previous = -1
                        for d in llm_decisions:  # P6: ``call`` is the run-level index of the decision's last call
                            consumed, previous = d["call"] - previous, d["call"]
                            self.assertTrue(1 <= consumed <= 1 + orch.max_reasks, d)
                            if terminal_invalid and d is decisions[-1]:
                                self.assertEqual((consumed, d["valid"]), (1 + orch.max_reasks, False))
                            else:  # ``valid``: the first reply was valid
                                self.assertEqual(d["valid"], consumed == 1, d)
                    else:
                        self.assertEqual((calls, llm_decisions, o["reasks"]), (0, [], 0))
                        self.assertTrue(all(d["valid"] and d["call"] is None for d in decisions))
                    left = {"repair_plan": q_p, "replan": q_r, "gather": q_g}
                    for d in decisions:  # Python legality: an exhausted quota offers its action no more
                        legal = d["legal"]
                        self.assertEqual(legal[-1], "refuse")
                        self.assertEqual(legal, sorted(legal, key=ACTIONS.index))
                        self.assertIn(d["action"], legal)
                        for action, quota in left.items():
                            if action in legal:
                                self.assertGreaterEqual(quota, 1, (action, d))
                        if d["action"] in left:
                            left[d["action"]] -= 1
                        if len(legal) == 1:
                            self.assertEqual((d["decider"], d["action"]), ("python_default", "refuse"))
                        else:  # never another policy's choice
                            self.assertEqual(d["decider"], policy.decider)
                        coverage[(d["fork"], d["action"])] += 1
                    used = o["used"]
                    self.assertEqual((used["plan_repairs"], used["replans"], used["gathers"]),
                                     tuple(sum(d["action"] == a for d in decisions)
                                           for a in ("repair_plan", "replan", "gather")))
                    self.assertTrue(all(value >= 0 for value in left.values()))
                    if terminal_invalid:  # §5.5: logged, refused; no default action substituted
                        self.assertEqual((run.status, decisions[-1]["action"]), ("refused", "refuse"))
                    elif run.status == "refused" and decisions and decisions[-1]["action"] == "refuse":
                        self.assertEqual(run.reason, REFUSALS[decisions[-1]["fork"]])  # the Python-chosen code
                    coverage["unlogged"] += unlogged
                    coverage[run.reason] += 1
                    coverage["reasks"] += o["reasks"]
        self.assertEqual({key[0] for key in coverage if isinstance(key, tuple)}, set(FORKS))  # every fork reached
        for action in ("repair_plan", "replan", "gather", "locate", "solve", "repair"):
            self.assertTrue(any(key[1] == action for key in coverage if isinstance(key, tuple)), action)
        for reason in ("orchestrator_invalid", "evidence_omitted", "llm_unavailable", None):
            self.assertGreater(coverage[reason], 0, reason)
        self.assertGreater(coverage["reasks"], 0)
        self.assertGreater(coverage["unlogged"], 0)


# --- end to end ----------------------------------------------------------------------------------------------
E2E_QUESTIONS = {1: Q_LOOKUP, 2: Q_ACB, 3: Q_CHANGE, 4: Q_LOOKUP}
E2E_REPLIES = {
    1: (LOOKUP_PLAN, sol(IE_2023_CODE, IE_2023_VALUE, IE23)),
    2: (ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED)),  # Advanced: no gather round; adaptive: F3 gather
    3: (CHANGE_PLAN, sol(CHANGE_CODE, "5", IE23, IE22), *[sol(IE_2023_CODE, IE_2023_VALUE, IE23)] * 3),  # G1
    4: (LOOKUP_PLAN, RuntimeError("provider bug")),  # an exception the agent does not turn into a run
}
E2E_RANKINGS = {(2023, "interest_expense"): ranked("VJC23C:table:1"),
                (2022, "total_assets"): ranked("ACB22C:table:2")}
E2E_PAGES = {"VJC23C:table:1": ("VJC23C:page:12", is_rows(2023)),  # corpus format; gold: VJC23C:extracted:13:12
             "ACB22C:table:2": ("ACB22C:page:7", ACB_BS_2022)}  # gold: ACB22C:extracted:8:7
E2E_GOLD = [gold(i, value=value, unit="billion VND", comparison=ISCLOSE, docs=(doc_id,), evidence=[[(page, "table")]],
                 question=E2E_QUESTIONS[i])  # synthetic rows: never the gold file
            for i, value, doc_id, page in ((1, IE_2023_VALUE, "VJC23C", 12), (2, AVG_VALUE, "ACB22C", 7),
                                           (3, CHANGE_VALUE, "VJC23C", 12), (4, IE_2023_VALUE, "VJC23C", 12))]
E2E_CORRECT = {ADVANCED: {1: True, 2: False, 3: False, 4: False},
               FIXED: {1: True, 2: True, 3: False, 4: False}, DYNAMIC: {1: True, 2: True, 3: False, 4: False}}


class OfflineProvider:
    """Stands in for ``openai_llm`` (the only external call of a run): each question gets a fresh ``FixedEchoLlm``
    over its scripted replies (decision prompts: the Fixed default, §11.4), and every reply reports usage to the
    runner's ``TokenUsage`` callback as LangChain would (``on_llm_error`` when the call raises)."""

    def __init__(self):
        self.current = None
        self.built = []

    def __call__(self, model, *, callbacks=None, temperature=None, seed=None, **_):
        (usage,) = callbacks
        self.built.append((model, temperature, seed))

        def call(prompt, schema):
            try:
                reply = self.current(prompt, schema)
            except Exception as error:
                usage.on_llm_error(error)
                raise
            tokens = {"input_tokens": len(prompt), "output_tokens": 7, "total_tokens": len(prompt) + 7}
            usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage(content="",
                                                                                       usage_metadata=tokens))]]))
            return reply

        return call


class EndToEndTest(unittest.TestCase):  # in process, no network
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        _index_dirs(self.tmp)
        self.questions = self.tmp / "questions.jsonl"
        self.questions.write_text("".join(json.dumps({"id": i, "question": q}, ensure_ascii=False) + "\n"
                                          for i, q in E2E_QUESTIONS.items()), encoding="utf-8", newline="\n")
        self.gold = self.tmp / "gold.jsonl"
        self.gold.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in E2E_GOLD),
                             encoding="utf-8", newline="\n")
        self.corpus = self.tmp / "corpus.sqlite3"
        conn = sqlite3.connect(self.corpus)
        try:
            with conn:
                conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, page_id TEXT, text TEXT)")
                conn.executemany("INSERT INTO chunks VALUES (?, ?, ?)",
                                 [(chunk, page, " ".join(cell for row in rows for cell in row))
                                  for chunk, (page, rows) in E2E_PAGES.items()])
        finally:
            conn.close()
        self.script = _load_script()

    def run_arm(self, system: str, *extra: str):
        """``run_experiment.main`` for ``system``: the real manifest, ``open_runner`` (binding, factory, runner) and
        writers; only the provider, the report store, the model-backed retriever and git are offline stand-ins."""
        out = self.tmp / f"{system}.jsonl"
        provider, opened = OfflineProvider(), []

        def opener(system_, **kwargs):
            runner = open_runner(system_, **kwargs)
            inner = runner.run

            def run(question_id, question, qa_history=()):
                provider.current = FixedEchoLlm(*E2E_REPLIES[question_id])
                return inner(question_id, question, qa_history)

            runner.run = run
            opened.append((runner, kwargs))
            return runner

        retriever = FakeRetriever(E2E_RANKINGS)
        root, logger = logging.getLogger(), logging.getLogger("src.agent.experiment")
        handlers, disabled = list(root.handlers), logger.disabled
        argv = ["--system", system, "--questions", str(self.questions), "--out", str(out),
                "--db", str(self.tmp / "db.sqlite3"), "--bm25-dir", str(self.tmp / "bm25"),
                "--chroma-dir", str(self.tmp / "chroma"), "--model", "offline-model", "--temperature", "0",
                "--seed", "7", "--input-price-per-mtok", "0.15", "--output-price-per-mtok", "0.6", *extra]
        logger.disabled = True
        try:
            with planner_env(), env(OPENAI_API_KEY="offline", **{_MAX_REPLANS_ENV: None}), \
                    mock.patch.object(self.script, "open_runner", side_effect=opener), \
                    mock.patch("src.agent.llm.openai_llm", provider), \
                    mock.patch("src.agent.factory.SqliteReportStore", lambda db: default_store()), \
                    mock.patch("src.agent.factory._shared_retriever", lambda *args: retriever), \
                    mock.patch("src.agent.experiment._git_state",
                               return_value={"commit": "c" * 40, "dirty": False, "untracked": False}), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = self.script.main(argv)
        finally:
            root.handlers[:] = handlers
            logger.disabled = disabled
        self.assertEqual(code, 0)
        return out, opened, provider

    def score(self, a: Path, b: Path, out: Path) -> dict:
        out.mkdir()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = score.main(["--gold", str(self.gold), "--run", str(a), "--run", str(b), "--db", str(self.corpus),
                               "--out-dir", str(out), "--bootstrap-resamples", "500"])
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
        return {"summary": json.loads((out / "summary.json").read_text(encoding="utf-8")), "rows": rows}

    @staticmethod
    def jsonl(path: Path) -> list:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_three_arms_run_score_and_compare(self):
        # agent → Gatherer → LeafExtractor(InMemoryReportStore) → ExperimentRunner → run file with v4 manifest and
        # calls sidecar → score_experiment.main for the three pairs
        systems = (ADVANCED, FIXED, DYNAMIC)
        runs = {system: self.run_arm(system) for system in systems}
        with env(**{_MAX_REPLANS_ENV: None}):
            resolved = {system: load_orchestrator_config(system) for system in systems}
        manifests, records = {}, {}
        for system, (out, opened, provider) in runs.items():
            manifests[system] = json.loads(self.script.manifest_path(out).read_text(encoding="utf-8"))
            records[system] = {r["id"]: r for r in self.jsonl(out)}
            (runner, kwargs), = opened
            self.assertEqual(provider.built, [("offline-model", 0.0, 7)])  # sampling bound from the manifest
            self.assertIs(kwargs["manifest"]["orchestrator"] is None, system == ADVANCED)
            self.assertEqual(runner.orchestrator, resolved[system])
        # Manifest v4 and provenance: the arms differ in system, config (Advanced) and orchestrator only.
        for system, manifest in manifests.items():
            self.assertEqual(manifest["manifest_version"], 4)
            expected = resolved[system]
            self.assertEqual(manifest["orchestrator"], None if expected is None else expected.model_dump())
            self.assertEqual(manifest["config"], dataclasses.asdict(experiment_config(system)))
        self.assertEqual(manifests[FIXED]["orchestrator"], {"policy": "python_default", "max_replans": 1,
                                                            "max_reasks": 1})
        self.assertEqual(dict(manifests[DYNAMIC]["orchestrator"], policy="python_default"),
                         manifests[FIXED]["orchestrator"])
        self.assertEqual({k for k in manifests[FIXED] if manifests[FIXED][k] != manifests[DYNAMIC][k]},
                         {"system", "orchestrator"})
        self.assertEqual({k for k in manifests[FIXED] if manifests[FIXED][k] != manifests[ADVANCED][k]},
                         {"system", "config", "orchestrator"})
        self.assertEqual(len({manifest_id(m) for m in manifests.values()}), 3)
        # Records: one per question, bound to the manifest; the adaptive ones carry P7 and the locator count.
        for system in systems:
            self.assertEqual(list(records[system]), list(E2E_QUESTIONS))
            for record in records[system].values():
                self.assertEqual(record["manifest_id"], manifest_id(manifests[system]))
                self.assertEqual(record["semantic_fingerprint"], manifests[system]["semantic"]["fingerprint"])
                if system == ADVANCED:
                    self.assertFalse({"orchestrator", "orchestration"} & set(record))
                    self.assertNotIn("locator_calls", record["telemetry"])
                else:
                    self.assertEqual(record["orchestrator"], manifests[system]["orchestrator"])
                    self.assertEqual(set(record["orchestration"]), P7_KEYS)
                    self.assertEqual(record["telemetry"]["locator_calls"], 0)  # no locator demand here
        self.assertEqual({i: (r["status"], r["reason"]) for i, r in records[ADVANCED].items()},
                         {1: ("answered", None), 2: ("refused", "data_not_gathered"), 3: ("refused", "gates_failed"),
                          4: ("error", "exception:RuntimeError")})
        for system in (FIXED, DYNAMIC):
            self.assertEqual({i: (r["status"], r["reason"]) for i, r in records[system].items()},
                             {1: ("answered", None), 2: ("answered", None), 3: ("refused", "evidence_omitted"),
                              4: ("error", "exception:RuntimeError")})
            # Question-scoped orchestration state: each record holds only its own question's decisions.
            self.assertEqual({i: decided(r) for i, r in records[system].items()},
                             {1: [], 2: [("F3", "gather")],
                              3: [("F4", "repair"), ("F6", "repair"), ("F6", "repair"), ("F6", "refuse")], 4: []})
            error = records[system][4]
            self.assertEqual(error["orchestration"]["used"]["solves"], 1)  # the snapshot of the error path
            self.assertEqual(error["telemetry"]["tokens"]["failed_calls"], 1)
            self.assertFalse(error["telemetry"]["tokens"]["complete"])
        # Fixed versus Dynamic (§11.4) through the whole pipeline: only the permitted fields differ.
        for i in E2E_QUESTIONS:
            fixed, dyn = records[FIXED][i], records[DYNAMIC][i]
            self.assertEqual(strip_permitted(dict(fixed, manifest_id=None)), strip_permitted(dict(dyn, manifest_id=None)))
            consulted = [d for d in dyn["orchestration"]["decisions"] if d["decider"] == "llm"]
            self.assertEqual(dyn["telemetry"]["llm_calls"], fixed["telemetry"]["llm_calls"] + len(consulted))
            self.assertEqual(dyn["telemetry"]["llm_calls_by_stage"].get(ORCH, 0), len(consulted))
        self.assertGreater(sum(r["telemetry"]["llm_calls_by_stage"].get(ORCH, 0) for r in records[DYNAMIC].values()),
                           0)
        # Per-call usage sidecar: one row per LLM call, reconciled with its record by the script's own resume check.
        for system, (out, _, _) in runs.items():
            calls = self.script.calls_path(out)
            rows = self.jsonl(calls)
            kept, dropped = self.script.reconcile_usage_rows(calls, {str(i): r for i, r in records[system].items()})
            self.assertEqual((len(kept), dropped), (len(rows), 0))
            self.assertEqual(len(rows), sum(r["telemetry"]["llm_calls"] for r in records[system].values()))
            self.assertLessEqual({row["schema"] for row in rows},  # LLM stages only: locator invocations are not rows
                                 {"QueryPlan", "MetricChoices", "PointerAnswer", "SolutionDraft", ORCH})
            self.assertEqual(sum(row["schema"] == ORCH for row in rows),
                             sum(r["telemetry"]["llm_calls_by_stage"].get(ORCH, 0) for r in records[system].values()))
            for record in records[system].values():
                own = [row for row in rows if row["id"] == record["id"]]
                tokens = record["telemetry"]["tokens"]
                self.assertEqual((tokens["input"], tokens["output"]),
                                 (sum(r["input_tokens"] for r in own), sum(r["output_tokens"] for r in own)))
            # Resume: the production reconciliation accepts every record and row; nothing is re-run. The records
            # are untouched; the sidecar is rewritten (``write_usage_rows``) with exactly the same rows.
            before = (out.read_bytes(), rows)
            _, opened, _ = self.run_arm(system, "--resume")
            self.assertEqual((out.read_bytes(), self.jsonl(calls)), before)
        # Scoring: the three pairs (Advanced–Dynamic, Fixed–Dynamic, Advanced–Fixed), version-4 outputs.
        outs = {system: runs[system][0] for system in systems}
        retrieval_metrics = [f"{prefix}{metric}@{k}" for prefix in ("", "initial_")
                             for metric in ("recall", "precision") for k in score.K_VALUES]
        for a, b in ((ADVANCED, DYNAMIC), (FIXED, DYNAMIC), (ADVANCED, FIXED)):
            with self.subTest(pair=(a, b)):
                scored = self.score(outs[a], outs[b], self.tmp / f"score-{a}-{b}")
                summary, rows = scored["summary"], scored["rows"]
                self.assertEqual({label: i["manifest_version"] for label, i in summary["identity"].items()},
                                 {a: 4, b: 4})
                by = {(row["run"], row["id"]): row for row in rows}
                for system in (a, b):
                    self.assertEqual({i: by[(system, i)]["correct"] for i in E2E_QUESTIONS}, E2E_CORRECT[system])
                    for i in E2E_QUESTIONS:
                        row, record = by[(system, i)], records[system][i]
                        for k in score.K_VALUES:
                            if system == ADVANCED or record["orchestration"]["initial_retrieval_calls"] == len(
                                    record["retrieval"]):
                                self.assertEqual(row[f"initial_recall@{k}"], row[f"recall@{k}"])
                    for i in (1, 2):  # known positives: every ranked chunk lies on the gold evidence page
                        row = by[(system, i)]
                        self.assertEqual({m: row[m] for m in retrieval_metrics},
                                         dict.fromkeys(retrieval_metrics, 1.0), (system, i))
                        self.assertEqual(row["citation_page_precision"],
                                         1.0 if records[system][i]["status"] == "answered" else None, (system, i))
                bootstrap = summary["paired_bootstrap"]
                diffs = [int(by[(b, i)]["correct"]) - int(by[(a, i)]["correct"]) for i in E2E_QUESTIONS]
                self.assertEqual((bootstrap["metric"], bootstrap["questions"], bootstrap["seed"],
                                  bootstrap["resamples"]), ("answer_accuracy", 4, 0, 500))
                self.assertEqual(bootstrap["difference"], sum(diffs) / len(diffs))
                self.assertLessEqual(bootstrap["low"], bootstrap["difference"])
                self.assertLessEqual(bootstrap["difference"], bootstrap["high"])
                again = self.score(outs[a], outs[b], self.tmp / f"again-{a}-{b}")  # P16: reproducible
                self.assertEqual(again["summary"]["paired_bootstrap"], bootstrap)
                self.assertEqual(again["rows"], rows)
        # The adaptive gather of question 2 made retrieval calls after the initial boundary (§10.5 A5).
        for system in (FIXED, DYNAMIC):
            record = records[system][2]
            boundary = record["orchestration"]["initial_retrieval_calls"]
            self.assertIsInstance(boundary, int)
            self.assertLess(boundary, len(record["retrieval"]))
            self.assertEqual([call["ranked"] for call in record["retrieval"][boundary:]],
                             [["ACB22C:table:2"]] * (len(record["retrieval"]) - boundary))  # the same table again


if __name__ == "__main__":
    unittest.main()
