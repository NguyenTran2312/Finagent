"""Fixed versus scripted Dynamic: the isolation contract (spec §11.4; §11.8 "Fixed and scripted Dynamic"; plan
Task 12).

The Dynamic arm runs the real ``LlmPolicy`` over ``FixedEchoLlm``, a scripted orchestrator that always returns the
Fixed default action for the observation in its prompt; its decision calls get a usage stub. Both arms go through
the golden harness (``run_scenario``) with the same scripted replies, stores and retrievers. Only the §11.4
permitted fields may differ; ``strip_permitted`` removes exactly those, and everything else must be equal. No
model, network or paid call.
"""

import copy
import json
import types
import unittest
from unittest import mock

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from config.settings import ParaphraseSettings
from src.agent.adaptive import AdaptiveAgent
from src.agent.experiment import experiment_config
from src.agent.llm import CountingLlm, LlmUnavailable
from src.agent.policy import FixedPolicy, LlmPolicy, OrchestratorDecision, default_choice, render
from src.extraction.extractor import LeafExtractor
from src.query_paraphrase import QueryParaphraser, QueryPlan
from src.semantic import default_layer
from tests import golden_harness
from tests.agent_fixtures import ScriptedLlm
from tests.golden_harness import FIXTURE_ORCHESTRATOR, SCENARIOS, RecordingLlm, Scenario, adaptive_agent, run_scenario
from tests.test_agent_adaptive import (
    ACB_PLAN,
    AVG_CODE,
    AVG_NEED,
    AVG_VALUE,
    CHANGE_CODE,
    CHANGE_PLAN,
    IE21,
    IE22,
    IE23,
    IE_2022_CODE,
    IE_2023_CODE,
    IE_2023_VALUE,
    LOOKUP_PLAN,
    NOT_PRESENT,
    PLAN_2021,
    Q_2021,
    Q_ACB,
    Q_CHANGE,
    Q_LOOKUP,
    blank_prior_store,
    sol,
)
from tests.test_agent_experiment import _UsageStub
from tests.test_extraction_extractor import default_store, templates, tree
from tests.test_query_validation import REGISTRY, SETTINGS

ORCH = OrchestratorDecision.__name__
FIXED, DYNAMIC = "fixed_adaptive_rag", "dynamic_agentic_rag"
CODE_2021_2022 = ('def solution():\n    return answer(fact("interest_expense", "VJC", 2021)'
                  ' - fact("interest_expense", "VJC", 2022), "ty")\n')


def observation_of(prompt: str) -> dict:
    """The O1 observation of a decision prompt (between the ``<observation>`` lines, P12)."""
    return json.loads(prompt.split("<observation>\n", 1)[1].split("\n</observation>", 1)[0])


class FixedEchoLlm(ScriptedLlm):
    """``OrchestratorDecision`` prompts get ``default_choice`` over the observation parsed from the prompt (target
    indices for ``locate``); every other schema takes the scripted replies, in order."""

    def __init__(self, *replies):
        super().__init__(*replies)
        self.observations: list[dict] = []

    def __call__(self, prompt, schema):
        if schema is not OrchestratorDecision:
            return super().__call__(prompt, schema)
        observed = observation_of(prompt)
        self.observations.append(observed)
        eligible = tuple((t["leaf"], t["ticker"], t["year"], t["scope"]) for t in observed["locator"]["targets"])
        choice = default_choice(observed["fork"], tuple(observed["legal"]), eligible)
        return OrchestratorDecision(action=choice.action, targets=[eligible.index(k) for k in choice.targets or ()])


class DecisionUsageStub(_UsageStub):
    """``_UsageStub`` with a row for the orchestrator schema (§11.4: decision calls get a usage stub)."""

    def __call__(self, prompt, schema):
        if schema is not OrchestratorDecision:
            return super().__call__(prompt, schema)
        usage = {"input_tokens": 70, "output_tokens": 7, "total_tokens": 77} if self.report else None
        message = AIMessage(content="", usage_metadata=usage) if usage else AIMessage(content="")
        self.usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))


def dynamic_agent(system: str, llm: CountingLlm, store, retriever) -> AdaptiveAgent:
    """``adaptive_agent``'s wiring for the Dynamic arm: the same components, ``LlmPolicy`` over the agent's LLM."""
    orchestrator = FIXTURE_ORCHESTRATOR[system]
    layer = default_layer()
    paraphraser = QueryParaphraser(lambda prompt: llm(prompt, QueryPlan), provider_errors=(LlmUnavailable,),
                                   semantic=layer, settings=ParaphraseSettings())

    def extractor_factory(locator):
        return LeafExtractor(store, layer.tree, layer.templates, fallback=locator, retriever=retriever)

    return AdaptiveAgent(paraphraser, layer.tree, layer.templates, extractor_factory, llm,
                         experiment_config(system), orchestrator, semantic=layer,
                         policy=LlmPolicy(llm, orchestrator.max_reasks))


class Kept:
    """Wraps a ``build`` so the test keeps each ``AgentRun`` (its orchestration record) the runner consumed."""

    def __init__(self, build):
        self.build, self.runs = build, []

    def __call__(self, *args):
        agent = self.build(*args)
        kept = self

        class Agent:
            @property
            def locator_calls(self):  # the wrapped agent's authoritative counter (plan Task 13, revision 4)
                return agent.locator_calls

            @property
            def orchestration(self):  # the wrapped agent's public P7 snapshot (Task 13 review finding 1)
                return agent.orchestration

            def run(self, question, qa_history=()):
                result = agent.run(question, qa_history)
                kept.runs.append(result)
                return result

        return Agent()


# Scenarios that open the adaptive forks the harness scenarios do not reach (F3, F5 after gather, F6), and the
# §11.8 unauthorized ones. Each is a harness ``Scenario`` (default semantic layer, same runner).
ADAPTIVE = {
    "adaptive_gather": lambda: Scenario(Q_ACB, (), (ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED)), default_store(),
                                        None, None),
    "adaptive_gather_then_unmet": lambda: Scenario(
        Q_ACB, (), (ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), NOT_PRESENT, *[sol(AVG_CODE, "1", AVG_NEED)] * 3),
        blank_prior_store(), None, None),
    "adaptive_g1": lambda: Scenario(Q_CHANGE, (), (CHANGE_PLAN, sol(CHANGE_CODE, "5", IE23, IE22),
                                                   *[sol(IE_2023_CODE, IE_2023_VALUE, IE23)] * 3),
                                    default_store(), None, None),
    "unauthorized_only": lambda: Scenario(Q_LOOKUP, (), (LOOKUP_PLAN, *[sol(IE_2022_CODE, "-1383.64", IE22)] * 4),
                                          default_store(), None, None),
    "unauthorized_with_ungathered": lambda: Scenario(
        Q_ACB, (), (ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED, IE22)), default_store(), None, None),
    "unauthorized_with_unmet": lambda: Scenario(
        Q_2021, (), (PLAN_2021, *[sol(CODE_2021_2022, "1", IE21, IE22)] * 4), default_store(), None, None),
}
# ``_UsageStub`` has token rows for QueryPlan and MetricChoices only, so a scenario that reaches SolutionDraft runs
# without usage; the harness's ``usage_reported`` and ``usage_missing`` scenarios carry the decision row (F1).
ADAPTIVE_SCENARIOS = list(ADAPTIVE)
UNAUTHORIZED = ("unauthorized_only", "unauthorized_with_ungathered", "unauthorized_with_unmet")


def run_arm(system: str, name: str) -> tuple[dict, list]:
    """One arm through ``run_scenario``: the golden record, calls and retrieval log, and the kept runs."""
    build = Kept(adaptive_agent if system == FIXED else dynamic_agent)
    with mock.patch.dict(SCENARIOS, ADAPTIVE), mock.patch.object(golden_harness, "ScriptedLlm", FixedEchoLlm), \
            mock.patch.object(golden_harness, "_UsageStub", DecisionUsageStub):
        return run_scenario(system, name, build=build), build.runs


def decision_calls(result: dict) -> int:
    return [schema for schema, _ in result["calls"]].count(ORCH)


def non_orchestrator_calls(result: dict) -> list:
    return [call for call in result["calls"] if call[0] != ORCH]


def strip_permitted(record: dict) -> dict:
    """The record without exactly the §11.4 permitted fields: ``system``, ``orchestrator.policy``, each decision's
    ``decider``, ``call`` and ``valid``, the orchestrator-schema rows of ``llm_calls_by_stage`` and
    ``tokens_by_stage``, ``telemetry.tokens`` (the sum of those rows: ``IsolationTest.assertTokens`` checks it
    against the orchestrator row), ``telemetry.llm_calls`` and ``telemetry.seconds``. ``orchestrator`` and
    ``orchestration`` reach records in Task 13; until then they are absent and nothing is removed for them."""
    record = copy.deepcopy(record)
    del record["system"]
    if record.get("orchestrator") is not None:
        del record["orchestrator"]["policy"]
    for entry in (record.get("orchestration") or {}).get("decisions", ()):
        for key in ("decider", "call", "valid"):
            del entry[key]
    telemetry = record["telemetry"]
    for key in ("llm_calls", "seconds", "tokens"):
        telemetry.pop(key, None)
    for key in ("llm_calls_by_stage", "tokens_by_stage"):
        if telemetry.get(key) is not None:
            telemetry[key].pop(ORCH, None)
    return record


def strip_decisions(orchestration: dict) -> dict:
    """The P7 orchestration record without each decision's ``decider``, ``call`` and ``valid`` (§11.4)."""
    orchestration = copy.deepcopy(orchestration)
    for entry in orchestration["decisions"]:
        for key in ("decider", "call", "valid"):
            del entry[key]
    return orchestration


class IsolationTest(unittest.TestCase):  # §11.4
    def assertTokens(self, fixed: dict, dyn: dict) -> None:
        """``telemetry.tokens``: Dynamic = Fixed + the orchestrator row (the stub reports for all or none)."""
        f, d = fixed["telemetry"]["tokens"], dyn["telemetry"]["tokens"]
        if f is None:
            self.assertIsNone(d)
            return
        row = dyn["telemetry"]["tokens_by_stage"].get(ORCH, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                             "complete": True})
        self.assertEqual((d["input"], d["output"], d["total"]),
                         (f["input"] + row["input_tokens"], f["output"] + row["output_tokens"],
                          f["total"] + row["input_tokens"] + row["output_tokens"]))
        missing = 0 if row["complete"] else row["calls"]
        self.assertEqual(d["responses_without_usage"], f["responses_without_usage"] + missing)
        self.assertEqual((d["failed_calls"], d["estimated_cost_usd"]), (f["failed_calls"], f["estimated_cost_usd"]))
        self.assertEqual(d["complete"], f["complete"] and row["complete"])

    def test_fixed_and_scripted_dynamic_differ_only_where_permitted(self):
        names = ADAPTIVE_SCENARIOS + list(SCENARIOS)
        consulted, forks = 0, set()
        for name in names:
            with self.subTest(name):
                (fixed, fixed_runs), (dyn, dyn_runs) = run_arm(FIXED, name), run_arm(DYNAMIC, name)
                self.assertEqual((fixed["record"]["system"], dyn["record"]["system"]), (FIXED, DYNAMIC))
                self.assertEqual(strip_permitted(fixed["record"]), strip_permitted(dyn["record"]))
                self.assertEqual(fixed["retrieval"], dyn["retrieval"])
                self.assertEqual(non_orchestrator_calls(fixed), non_orchestrator_calls(dyn))
                self.assertEqual(decision_calls(fixed), 0)
                calls = decision_calls(dyn)
                self.assertEqual(dyn["record"]["telemetry"]["llm_calls"],
                                 fixed["record"]["telemetry"]["llm_calls"] + calls)
                by_stage = dyn["record"]["telemetry"]["llm_calls_by_stage"]
                self.assertEqual(by_stage.get(ORCH, 0), calls)
                self.assertNotIn(ORCH, fixed["record"]["telemetry"]["llm_calls_by_stage"])
                self.assertTokens(fixed["record"], dyn["record"])
                self.assertEqual(len(fixed_runs), len(dyn_runs))
                if not fixed_runs:  # the agent raised: only the harness's ``exception`` scenario does
                    self.assertEqual(name, "exception")
                    continue
                (fixed_run,), (dyn_run,) = fixed_runs, dyn_runs
                f_orch, d_orch = fixed_run.orchestration, dyn_run.orchestration
                self.assertEqual(strip_decisions(f_orch), strip_decisions(d_orch))  # fork, legal, action, digest
                llm = [d for d in d_orch["decisions"] if d["decider"] == "llm"]
                self.assertEqual(calls, len(llm))  # the echo is always valid: one call per consulted fork
                self.assertEqual([(d["valid"], d["call"]) for d in llm], [(True, i) for i in range(len(llm))])
                self.assertEqual(d_orch["reasks"], 0)
                for f_entry, d_entry in zip(f_orch["decisions"], d_orch["decisions"]):
                    self.assertEqual(f_entry["decider"], "python_default")
                    self.assertEqual(d_entry["decider"], "llm" if len(d_entry["legal"]) > 1 else "python_default")
                consulted += calls
                forks |= {(d["fork"], d["action"]) for d in llm}
        self.assertGreaterEqual(len(names), 27)
        self.assertGreater(consulted, 0)  # not vacuous: every consulted fork kind of the scenarios is exercised
        self.assertLessEqual({("F0", "repair_plan"), ("F1", "refuse"), ("F2", "solve"), ("F2", "locate"),
                              ("F3", "gather"), ("F4", "repair"), ("F5", "refuse"), ("F6", "repair")}, forks)

    def test_unauthorized_scenarios_classify_identically(self):  # §11.8
        for name in UNAUTHORIZED:
            with self.subTest(name):
                observed = {}
                for system in (FIXED, DYNAMIC):
                    policy = RecordingFixed() if system == FIXED else None
                    echo = run_offline(name, system, policy)
                    observed[system] = policy.observations if policy else echo.observations
                fixed, dyn = observed[FIXED], observed[DYNAMIC]
                self.assertTrue(fixed)
                self.assertEqual([render(o) for o in fixed], [render(o) for o in dyn])  # classification and fork
                self.assertTrue(any(a["unauthorized"] for o in fixed for a in o["attempts"]), name)


class RecordingFixed(FixedPolicy):
    def __init__(self):
        self.observations = []

    def choose(self, fork, legal, observation, eligible):
        self.observations.append(observation)
        return super().choose(fork, legal, observation, eligible)


def run_offline(name: str, system: str, policy) -> FixedEchoLlm:
    """``name`` through an ``AdaptiveAgent`` on the test registry (no runner): Fixed records each observation
    its policy saw; Dynamic's echo records each observation it parsed from a decision prompt."""
    scenario = ADAPTIVE[name]()
    echo = FixedEchoLlm(*scenario.replies)
    llm = CountingLlm(RecordingLlm(echo))
    para = QueryParaphraser(lambda p: llm(p, QueryPlan), registry=REGISTRY, settings=SETTINGS,
                            provider_errors=(LlmUnavailable,))
    factory = lambda locator: LeafExtractor(scenario.store, tree, templates, fallback=locator)  # noqa: E731
    orchestrator = FIXTURE_ORCHESTRATOR[system]
    policy = policy if policy is not None else LlmPolicy(llm, orchestrator.max_reasks)
    agent = AdaptiveAgent(para, tree, templates, factory, llm, experiment_config(system), orchestrator,
                          semantic=None, policy=policy)
    agent.run(scenario.question, scenario.qa_history)
    return types.SimpleNamespace(observations=echo.observations)


if __name__ == "__main__":
    unittest.main()
