"""The Dynamic policy: ``LlmPolicy``, its decision schema, prompt and re-ask (plan Task 12; spec §5.5, §11.7).

Every LLM is offline: scripted replies, or ``ToolCallClient``, which feeds scripted tool-call arguments through
LangChain's real ``PydanticToolsParser`` (the parser ``ChatOpenAI`` uses for ``method="function_calling"``). No
network, model or paid call.
"""

import json
import types
import unittest

from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_core.runnables import RunnableLambda

from config.settings import OrchestratorConfig
from src.agent.adaptive import AdaptiveAgent
from src.agent.experiment import experiment_config
from src.agent.llm import CountingLlm, LlmMalformedOutput, LlmUnavailable, openai_llm
from src.agent.policy import (
    Choice,
    LlmPolicy,
    OrchestratorDecision,
    OrchestratorInvalid,
    Policy,
    decision_prompt,
    digest,
    render,
)
from src.extraction.extractor import LeafExtractor
from src.query_paraphrase import QueryParaphraser, QueryPlan
from tests.agent_fixtures import ScriptedLlm
from tests.golden_harness import RecordingLlm
from tests.test_agent_adaptive import (
    ACB_PLAN,
    AVG_CODE,
    AVG_NEED,
    AVG_VALUE,
    IE23,
    IE_2023_CODE,
    LOOKUP_PLAN,
    Q_ACB,
    Q_LOOKUP,
    sol,
)
from tests.test_extraction_extractor import default_store, templates, tree
from tests.test_query_validation import REGISTRY, SETTINGS

DYNAMIC = experiment_config("dynamic_agentic_rag")
IE_KEY = ("interest_expense", "VJC", 2023, "consolidated")
COGS_KEY = ("cost_of_goods_sold", "VJC", 2023, "consolidated")
F2_LEGAL = ("locate", "solve", "refuse")
F4_LEGAL = ("replan", "repair", "refuse")


def decision(action, targets=None):
    return OrchestratorDecision(action=action, targets=[] if targets is None else targets)


def obs(fork="F2", legal=F2_LEGAL, eligible=(IE_KEY, COGS_KEY)):
    """The fields of an O1 observation ``LlmPolicy`` checks against its arguments (the rest is rendered as is)."""
    return {"question": "q?", "fork": fork, "legal": list(legal),
            "locator": {"targets": [{"index": i, "leaf": k[0], "ticker": k[1], "year": k[2], "scope": k[3],
                                     "invocations": 3} for i, k in enumerate(eligible)],
                        "demand": 3 * len(eligible), "remaining": 2}}


def choose(policy, fork="F2", legal=F2_LEGAL, eligible=(IE_KEY, COGS_KEY)):
    return policy.choose(fork, legal, obs(fork, legal, eligible), eligible)


class ToolCallClient:
    """``with_structured_output(schema, method)`` returns ``RunnableLambda(-> AIMessage with one tool call)``
    piped into ``PydanticToolsParser(tools=[schema], first_tool_only=True)``. Each call takes the next scripted
    arguments dict."""

    def __init__(self, *arguments):
        self.arguments = list(arguments)
        self.methods = []

    def with_structured_output(self, schema, method):
        self.methods.append(method)

        def reply(_prompt):
            call = {"name": schema.__name__, "args": self.arguments.pop(0), "id": "call_1", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call])

        return RunnableLambda(reply) | PydanticToolsParser(tools=[schema], first_tool_only=True)


class Raising:
    def __init__(self, error):
        self.error = error

    def __call__(self, prompt, schema):
        raise self.error


class ScriptedDecisions(ScriptedLlm):
    """Scripted replies that also keep each ``(schema, prompt)``."""

    def __init__(self, *replies):
        super().__init__(*replies)
        self.schemas = []

    def __call__(self, prompt, schema):
        self.schemas.append(schema)
        return super().__call__(prompt, schema)


def agent(*replies, max_reasks=1, store=None):
    """An ``AdaptiveAgent`` with ``LlmPolicy`` over the agent's own counted LLM (decision calls included)."""
    recording = RecordingLlm(ScriptedLlm(*replies))
    llm = CountingLlm(recording)
    para = QueryParaphraser(lambda p: llm(p, QueryPlan), registry=REGISTRY, settings=SETTINGS,
                            provider_errors=(LlmUnavailable,))
    store = store if store is not None else default_store()
    factory = lambda locator: LeafExtractor(store, tree, templates, fallback=locator)  # noqa: E731
    policy = LlmPolicy(llm, max_reasks)
    orchestrator = OrchestratorConfig(policy="llm", max_replans=1, max_reasks=max_reasks)
    built = AdaptiveAgent(para, tree, templates, factory, llm, DYNAMIC, orchestrator, semantic=None, policy=policy)
    return types.SimpleNamespace(agent=built, policy=policy, calls=recording.calls)


def schemas(h):
    return [name for name, _ in h.calls]


def decisions(run):
    return [(d["fork"], d["action"], d["decider"], d["valid"], d["call"]) for d in run.orchestration["decisions"]]


class DecisionSchemaTest(unittest.TestCase):
    def test_schema_is_strict_and_closed(self):
        self.assertEqual(OrchestratorDecision.model_validate({"action": "solve"}).targets, [])
        for bad in ({"action": "locate", "targets": [True]}, {"action": "locate", "targets": [1.0]},
                    {"action": "locate", "targets": ["1"]}, {"action": 1}, {"action": "solve", "why": "x"},
                    {"targets": [0]}):
            with self.subTest(bad), self.assertRaises(ValueError):
                OrchestratorDecision.model_validate(bad)

    def test_non_integer_targets_fail_in_the_real_parser(self):  # F3 (plan revision 2)
        for targets in ([True], [1.0], ["1"], [0, False]):
            with self.subTest(targets):
                llm = openai_llm(client=ToolCallClient({"action": "locate", "targets": targets}))
                with self.assertRaises(LlmMalformedOutput):
                    llm("p", OrchestratorDecision)
        client = ToolCallClient({"action": "locate", "targets": [0]})
        ok = openai_llm(client=client)("p", OrchestratorDecision)
        self.assertEqual((ok.action, ok.targets), ("locate", [0]))
        self.assertEqual(client.methods, ["function_calling"])


class PromptTest(unittest.TestCase):
    def test_prompt_lists_the_legal_actions_and_renders_the_observation_between_markers(self):  # P12
        observation = obs()
        prompt = decision_prompt(observation, None)
        self.assertIn("Legal actions: locate, solve, refuse", prompt)
        body = prompt.split("<observation>\n", 1)[1].split("\n</observation>", 1)[0]
        self.assertEqual(body, render(observation))
        self.assertEqual(json.loads(body), observation)
        self.assertTrue(prompt.endswith("</observation>"))
        self.assertEqual(decision_prompt(observation, None), prompt)  # deterministic

    def test_notice_follows_the_observation_only_when_re_asking(self):
        prompt = decision_prompt(obs(), "NOTICE")
        self.assertTrue(prompt.endswith("</observation>\n\nNOTICE"))
        with self.assertRaises(TypeError):
            decision_prompt(obs(), 3)

    def test_re_ask_notice_is_python_built_and_never_echoes_the_reply(self):  # §5.5
        llm = ScriptedDecisions(decision("SECRET-ACTION"), decision("solve"))
        policy = LlmPolicy(llm, 1)
        self.assertEqual(choose(policy), Choice("solve", reasks=1))
        first, second = llm.prompts
        self.assertNotIn("SECRET-ACTION", second)
        notice = second.split("</observation>\n\n", 1)[1]
        self.assertIn("not one of the legal actions", notice)
        self.assertEqual(second, decision_prompt(obs(), notice))
        self.assertEqual(first, decision_prompt(obs(), None))
        self.assertEqual(llm.schemas, [OrchestratorDecision] * 2)


class LlmPolicyTest(unittest.TestCase):
    def test_constructor_contract(self):
        policy = LlmPolicy(ScriptedLlm(), 1)
        self.assertIsInstance(policy, Policy)
        self.assertEqual((policy.decider, policy.calls), ("llm", 0))
        for bad in (True, -1, 2, 1.0, "1"):
            with self.subTest(bad), self.assertRaises((TypeError, ValueError)):
                LlmPolicy(ScriptedLlm(), bad)
        with self.assertRaises(TypeError):
            LlmPolicy(None, 1)

    def test_valid_first_reply(self):
        policy = LlmPolicy(ScriptedLlm(decision("solve")), 1)
        self.assertEqual(choose(policy), Choice("solve"))
        self.assertEqual(policy.calls, 1)
        policy = LlmPolicy(ScriptedLlm(decision("locate", [1, 0])), 1)
        self.assertEqual(choose(policy), Choice("locate", (IE_KEY, COGS_KEY)))  # canonical (eligible) order
        policy = LlmPolicy(ScriptedLlm(decision("locate", [1])), 0)
        self.assertEqual(choose(policy), Choice("locate", (COGS_KEY,)))

    def test_near_miss_replies_are_invalid_not_coerced(self):  # Review Focus 1
        near_misses = {
            "space": decision(" solve"), "case": decision("SOLVE"), "unknown": decision("finalize"),
            "not legal here": decision("repair"), "index out of range": decision("locate", [9]),
            "negative index": decision("locate", [-1]), "repeated index": decision("locate", [0, 0]),
            "locate without targets": decision("locate"), "targets for solve": decision("solve", [0]),
        }
        for name, reply in near_misses.items():
            with self.subTest(name):
                policy = LlmPolicy(ScriptedLlm(reply, decision("solve")), 1)
                self.assertEqual(choose(policy), Choice("solve", reasks=1))  # first invalid → re-ask
                self.assertEqual(policy.calls, 2)
                policy = LlmPolicy(ScriptedLlm(reply, reply), 1)
                with self.assertRaises(OrchestratorInvalid) as raised:  # second invalid → orchestrator_invalid
                    choose(policy)
                self.assertEqual((raised.exception.calls, policy.calls), (2, 2))
        policy = LlmPolicy(ScriptedLlm(decision("repair", [0]), decision("repair", [0])), 1)
        with self.assertRaises(OrchestratorInvalid):  # targets for a non-locate action at a fork without targets
            policy.choose("F4", F4_LEGAL, obs("F4", F4_LEGAL, ()), ())

    def test_strict_targets_still_pass_range_and_legality_checks(self):
        for reply, legal in ((decision("locate", [5]), F2_LEGAL), (decision("solve"), ("locate", "refuse"))):
            with self.subTest(reply=reply, legal=legal):
                policy = LlmPolicy(ScriptedLlm(reply, reply), 1)
                with self.assertRaises(OrchestratorInvalid):
                    choose(policy, legal=legal)

    def test_malformed_output_is_invalid_and_re_asked(self):
        policy = LlmPolicy(ScriptedLlm(LlmMalformedOutput("ValidationError"), decision("refuse")), 1)
        self.assertEqual(choose(policy), Choice("refuse", reasks=1))
        policy = LlmPolicy(ScriptedLlm(*[LlmMalformedOutput("ValidationError")] * 2), 1)
        with self.assertRaises(OrchestratorInvalid) as raised:
            choose(policy)
        self.assertEqual((raised.exception.calls, policy.calls), (2, 2))

    def test_non_integer_targets_are_reasked_then_refused(self):  # F3, through the real parser
        good = {"action": "locate", "targets": [0]}
        policy = LlmPolicy(openai_llm(client=ToolCallClient({"action": "locate", "targets": ["1"]}, good)), 1)
        self.assertEqual(choose(policy), Choice("locate", (IE_KEY,), reasks=1))
        policy = LlmPolicy(openai_llm(client=ToolCallClient(*[{"action": "locate", "targets": [True]}] * 2)), 1)
        with self.assertRaises(OrchestratorInvalid):
            choose(policy)
        self.assertEqual(policy.calls, 2)

    def test_two_invalid_outputs_raise_and_max_reasks_bounds_the_calls(self):  # §5.5, §8.2 item 7
        llm = ScriptedLlm(*[decision("repair")] * 3)
        policy = LlmPolicy(llm, 1)
        with self.assertRaises(OrchestratorInvalid) as raised:
            choose(policy)
        self.assertEqual((raised.exception.calls, policy.calls, len(llm.prompts)), (2, 2, 2))
        llm = ScriptedLlm(decision("repair"), decision("solve"))
        policy = LlmPolicy(llm, 0)  # no re-ask: the first invalid output ends the decision
        with self.assertRaises(OrchestratorInvalid) as raised:
            choose(policy)
        self.assertEqual((raised.exception.calls, policy.calls, len(llm.prompts)), (1, 1, 1))

    def test_unavailable_propagates_with_the_calls_counted(self):  # §5.1: error, never orchestrator_invalid
        policy = LlmPolicy(Raising(LlmUnavailable("TimeoutError")), 1)
        with self.assertRaises(LlmUnavailable) as raised:
            choose(policy)
        self.assertNotIsInstance(raised.exception, LlmMalformedOutput)
        self.assertEqual(policy.calls, 1)
        policy = LlmPolicy(ScriptedLlm(decision("SOLVE"), LlmUnavailable("TimeoutError")), 1)
        with self.assertRaises(LlmUnavailable):
            choose(policy)
        self.assertEqual(policy.calls, 2)

    def test_unexpected_exceptions_propagate_unchanged_and_are_counted(self):
        error = RuntimeError("boom")
        policy = LlmPolicy(Raising(error), 1)
        with self.assertRaises(RuntimeError) as raised:
            choose(policy)
        self.assertIs(raised.exception, error)
        self.assertEqual(policy.calls, 1)

    def test_a_reply_of_another_type_is_invalid(self):
        policy = LlmPolicy(lambda prompt, schema: types.SimpleNamespace(action="solve", targets=[]), 1)
        with self.assertRaises(OrchestratorInvalid):
            choose(policy)
        self.assertEqual(policy.calls, 2)

    def test_counter_spans_decisions(self):
        policy = LlmPolicy(ScriptedLlm(decision("x"), decision("solve"), decision("refuse")), 1)
        self.assertEqual(choose(policy).reasks, 1)
        self.assertEqual(choose(policy).reasks, 0)
        self.assertEqual(policy.calls, 3)

    def test_arguments_are_checked_before_any_call(self):
        llm = ScriptedLlm()
        policy = LlmPolicy(llm, 1)
        cases = {
            "unknown fork": ("F9", F2_LEGAL, obs(), (IE_KEY,)),
            "single legal action": ("F4", ("refuse",), obs("F4", ("refuse",), ()), ()),
            "illegal tuple": ("F2", ("refuse", "solve"), obs(legal=("refuse", "solve")), (IE_KEY,)),
            "observation of another fork": ("F4", F4_LEGAL, obs("F3", F4_LEGAL, ()), ()),
            "observation of other legal actions": ("F2", F2_LEGAL, obs(legal=("solve", "refuse")), (IE_KEY,)),
            "targets differ from eligible": ("F2", F2_LEGAL, obs(eligible=(COGS_KEY, IE_KEY)), (IE_KEY, COGS_KEY)),
            "repeated eligible key": ("F2", F2_LEGAL, obs(eligible=(IE_KEY, IE_KEY)), (IE_KEY, IE_KEY)),
            "locate without eligible": ("F2", F2_LEGAL, obs(eligible=()), ()),
        }
        for name, (fork, legal, observation, eligible) in cases.items():
            with self.subTest(name), self.assertRaises((TypeError, ValueError)):
                policy.choose(fork, legal, observation, eligible)
        self.assertEqual((policy.calls, llm.prompts), (0, []))


class AgentWithLlmPolicyTest(unittest.TestCase):  # the shared controller (Task 11) with the Dynamic policy
    def test_valid_decisions_are_logged_with_call_and_validity(self):
        h = agent(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), decision("Repair"), decision("repair"),
                  sol(IE_2023_CODE, "5", IE23), decision("repair"), sol(IE_2023_CODE, "5", IE23),
                  decision("refuse"))
        run = h.agent.run(Q_LOOKUP)
        self.assertEqual(decisions(run), [("F4", "repair", "llm", False, 1), ("F4", "repair", "llm", True, 2),
                                          ("F4", "refuse", "llm", True, 3)])
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))
        self.assertEqual(run.orchestration["reasks"], 1)
        self.assertEqual(schemas(h).count("OrchestratorDecision"), 4)
        self.assertEqual((h.policy.calls, run.llm_calls), (4, 8))  # QueryPlan + 3 SolutionDraft + 4 decisions

    def test_single_action_fork_makes_no_decision_call(self):  # §5.1 auto-advance
        h = agent(LOOKUP_PLAN, *[sol(IE_2023_CODE, "5", IE23), decision("repair")] * 3, sol(IE_2023_CODE, "5", IE23))
        run = h.agent.run(Q_LOOKUP)
        self.assertEqual(decisions(run)[-1], ("F4", "refuse", "python_default", True, None))
        self.assertEqual(run.orchestration["decisions"][-1]["legal"], ["refuse"])
        self.assertEqual(schemas(h).count("OrchestratorDecision"), 3)
        self.assertEqual(h.policy.calls, 3)

    def test_two_invalid_outputs_refuse_orchestrator_invalid(self):  # §11.7
        h = agent(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), decision("locate", [0]), decision("GATHER"))
        run = h.agent.run(Q_ACB)
        self.assertEqual((run.status, run.reason), ("refused", "orchestrator_invalid"))
        self.assertEqual(decisions(run), [("F3", "refuse", "llm", False, 1)])
        self.assertEqual(run.orchestration["used"]["gathers"], 0)  # gather is never substituted
        self.assertEqual(run.orchestration["reasks"], 1)
        self.assertEqual(schemas(h), ["QueryPlan", "SolutionDraft", "OrchestratorDecision", "OrchestratorDecision"])
        self.assertEqual(run.llm_calls, 4)

    def test_max_reasks_zero_refuses_after_one_invalid_output(self):
        h = agent(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), decision("gather", [0]), max_reasks=0)
        run = h.agent.run(Q_ACB)
        self.assertEqual((run.reason, decisions(run), run.orchestration["reasks"]),
                         ("orchestrator_invalid", [("F3", "refuse", "llm", False, 0)], 0))

    def test_re_asked_valid_reply_is_executed(self):
        h = agent(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), LlmMalformedOutput("ValidationError"),
                  decision("gather"))
        run = h.agent.run(Q_ACB)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(decisions(run), [("F3", "gather", "llm", False, 1)])
        self.assertEqual(run.orchestration["used"]["gathers"], 1)

    def test_llm_unavailable_in_decision_is_error(self):  # §5.1, §11.7
        cases = {"first call": ((LlmUnavailable("TimeoutError"),), 1, 0),
                 "re-ask": ((decision("Gather"), LlmUnavailable("TimeoutError")), 2, 1)}
        for name, (replies, calls, reasks) in cases.items():
            with self.subTest(name):
                h = agent(ACB_PLAN, sol(AVG_CODE, AVG_VALUE, AVG_NEED), *replies)
                run = h.agent.run(Q_ACB)
                self.assertEqual((run.status, run.reason), ("error", "llm_unavailable"))
                self.assertEqual(run.orchestration["decisions"], [])  # no decision logged, none substituted
                self.assertEqual((run.orchestration["reasks"], h.policy.calls), (reasks, calls))
                self.assertEqual(run.llm_calls, 2 + calls)
                self.assertEqual(run.orchestration["used"]["gathers"], 0)

    def test_policy_reused_across_runs_restarts_call_indices(self):
        h = agent(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), decision("x"), decision("refuse"),
                  LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), decision("refuse"))
        first = h.agent.run(Q_LOOKUP)
        second = h.agent.run(Q_LOOKUP)
        self.assertEqual(decisions(first), [("F4", "refuse", "llm", False, 1)])
        self.assertEqual(decisions(second), [("F4", "refuse", "llm", True, 0)])
        self.assertEqual((first.orchestration["reasks"], second.orchestration["reasks"], h.policy.calls), (1, 0, 3))
        self.assertEqual((first.reason, second.reason), ("gates_failed", "gates_failed"))

    def test_decision_prompt_carries_the_controller_observation(self):  # O1 only, between the markers
        h = agent(LOOKUP_PLAN, sol(IE_2023_CODE, "5", IE23), decision("refuse"))
        run = h.agent.run(Q_LOOKUP)
        (prompt,) = [p for s, p in h.calls if s == "OrchestratorDecision"]
        observation = json.loads(prompt.split("<observation>\n", 1)[1].split("\n</observation>", 1)[0])
        self.assertEqual((observation["fork"], observation["legal"]), ("F4", list(F4_LEGAL)))
        self.assertEqual(run.orchestration["decisions"][0]["digest"], digest(observation))
        for secret in ("def solution", "1950", "1.950.254", "claimed", "answer("):  # no value, code or claim
            self.assertNotIn(secret, prompt)


if __name__ == "__main__":
    unittest.main()
