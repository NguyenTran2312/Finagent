"""Advanced RAG baseline: config presets, isolated agentic behaviour, telemetry and the runner."""

import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal as D
from pathlib import Path
from unittest import mock

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from src.agent.agent import ReasoningAgent
from src.agent.experiment import (
    ADAPTIVE_FIELDS,
    SYSTEMS,
    Pricing,
    RetrievalCounter,
    StageCounter,
    ExperimentRunner,
    TokenUsage,
    _git_state,
    clean_tree_problems,
    error_record,
    experiment_config,
    manifest_id,
    open_runner,
    run_manifest,
    run_record,
    shared_fields,
    token_record,
)
from src.agent.factory import build_agent, reset_retriever_cache
from src.agent.metrics import MetricChoices
from src.agent.llm import CountingLlm, LlmMalformedOutput, LlmUnavailable, openai_llm
from src.agent.solver import MALFORMED_DRAFT, NeedModel, SolutionDraft
from src.agent.types import AgentConfig, AgentRun
from src.calculation import Dimension, Quantity
from src.extraction.extractor import LeafExtractor
from src.extraction.retrieval import RankedTable
from src.query_paraphrase import QueryParaphraser, QueryPlan
from src.query_paraphrase.prompts import vocabulary_block
from src.semantic import default_layer
from src.semantic.layer import DEFAULT_METRICS_DIR, DEFAULT_SEMANTIC_DIR, SEMANTIC_FINGERPRINT_VERSION, SemanticLayer
from tests.agent_fixtures import ScriptedLlm
from tests.extraction_fixtures import record
from tests.test_extraction_extractor import default_store, doc, is_rows, is_table, store_of, templates, tree
from tests.test_query_validation import REGISTRY, SETTINGS, plan, sq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADVANCED, AGENTIC = experiment_config("advanced_rag"), experiment_config("agentic_rag")

# --- single hop: one subquery, one fact ---------------------------------------------------------
Q_LOOKUP = "Chi phí lãi vay năm 2023 của VJC là bao nhiêu tỷ đồng?"
LOOKUP_PLAN = QueryPlan.model_validate(
    plan(Q_LOOKUP, sq(ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng")))
BAD_YEAR_PLAN = QueryPlan.model_validate(  # the validator rejects a year absent from the question
    plan(Q_LOOKUP, sq(ticker="VJC", year=2022, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng")))
INTEREST_2023 = NeedModel(node_id="interest_expense", ticker="VJC", year=2023)
INTEREST_2022 = NeedModel(node_id="interest_expense", ticker="VJC", year=2022)
GOOD_CODE = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
CODE_2022 = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2022), "ty")\n'

# --- multi hop: two subqueries (two years) and a calculation -----------------------------------
Q_CHANGE = "Chi phí lãi vay của VJC năm 2023 thay đổi bao nhiêu tỷ đồng so với năm 2022?"
CHANGE_PLAN = QueryPlan.model_validate(plan(
    Q_CHANGE,
    sq("q1", ticker="VJC", year=2023, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng"),
    sq("q2", ticker="VJC", year=2022, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng"),
    operation="calculate",
    relationships=[{"kind": "calculate", "subquery_ids": ["q1", "q2"], "description": None}]))
CHANGE_CODE = ('def solution():\n    return answer(fact("interest_expense", "VJC", 2023)'
               ' - fact("interest_expense", "VJC", 2022), "ty")\n')

# --- metric with a prior-year balance: ROE = PAT / avg(owners_equity[t], owners_equity[t-1]) ----
Q_ROE = "ROE của VJC năm 2023 là bao nhiêu phần trăm?"
ROE_PLAN = QueryPlan.model_validate(plan(Q_ROE, sq(ticker="VJC", year=2023, metric="roe", metric_text="roe", unit="%")))
ROE_CODE = 'def solution():\n    return answer(metric("roe", "VJC", 2023), "percent")\n'
ROE_NEED = NeedModel(node_id="roe", ticker="VJC", year=2023)


def roe_store():
    income = is_rows(2023) + [["60", "Lợi nhuận sau thuế thu nhập doanh nghiệp", "", "1.000.000.000",
                               "900.000.000"]]
    balance = [["Mã số", "", "Thuyết minh", "31.12.2023 VND", "31.12.2022 VND"],
               ["400", "Vốn chủ sở hữu", "", "12.000.000.000", "8.000.000.000"]]
    return store_of((doc("VJC23C", 2023), [is_table("VJC23C", income),
                                          record("VJC23C", 2, 14, balance, kind="balance_sheet")]))


def draft(code=GOOD_CODE, value="-1950.25", unit="ty", needs=(INTEREST_2023,)):
    return SolutionDraft(code=code, claimed_value=value, claimed_unit=unit, needs=list(needs))


def make_agent(*replies, config, store=None):
    scripted = ScriptedLlm(*replies)
    stages = StageCounter(scripted)
    llm = CountingLlm(stages)
    paraphraser = QueryParaphraser(lambda p: llm(p, QueryPlan), registry=REGISTRY, settings=SETTINGS,
                                   provider_errors=(LlmUnavailable,))
    store = store if store is not None else default_store()
    factory = lambda locator: LeafExtractor(store, tree, templates, fallback=locator)
    return ReasoningAgent(paraphraser, tree, templates, factory, llm, config), scripted, stages


def kinds(run):
    return [event.kind for event in run.events]


class ExperimentConfigTest(unittest.TestCase):
    def test_systems_share_every_non_adaptive_field(self):
        self.assertEqual(shared_fields(ADVANCED), shared_fields(AGENTIC))
        self.assertEqual(set(f.name for f in dataclasses.fields(AgentConfig)) - set(shared_fields(ADVANCED)),
                         set(ADAPTIVE_FIELDS))

    def test_both_systems_use_hybrid_rerank_and_the_locator(self):
        for config in (ADVANCED, AGENTIC):
            self.assertEqual((config.retriever_mode, config.locator_enabled), ("hybrid_rerank", True))

    def test_adaptive_fields(self):
        self.assertEqual([getattr(ADVANCED, f) for f in ADAPTIVE_FIELDS], [0, 0, 0])
        self.assertEqual([getattr(AGENTIC, f) for f in ADAPTIVE_FIELDS], [1, 3, 2])

    def test_unknown_system_is_rejected(self):
        self.assertEqual(SYSTEMS, ("advanced_rag", "agentic_rag"))
        with self.assertRaises(ValueError):
            experiment_config("naive_rag")

    def test_agent_config_defaults_keep_the_agentic_behaviour(self):
        config = AgentConfig()
        self.assertEqual((config.max_plan_repairs, config.max_repairs, config.max_gather_rounds), (1, 3, 2))

    def test_agent_config_rejects_invalid_values(self):
        for kwargs in ({"max_repairs": -1}, {"max_gather_rounds": -1}, {"max_plan_repairs": -1},
                       {"max_locator_calls": -1}, {"max_repairs": True}, {"max_repairs": 1.5},
                       {"retriever_mode": "dense"}, {"default_scope": "parent"},
                       {"locator_enabled": "yes"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AgentConfig(**kwargs)


class AdvancedRagPipelineTest(unittest.TestCase):
    def test_single_hop_lookup_answered_with_citation(self):
        agent, scripted, stages = make_agent(LOOKUP_PLAN, draft(), config=ADVANCED)
        run = agent.run(Q_LOOKUP)
        self.assertEqual(run.status, "answered", run.text)
        self.assertTrue(run.text.startswith("Trả lời: -1.950,25 tỷ đồng."), run.text)
        (source,) = run.sources
        self.assertEqual((source.doc_id, source.chunk_id), ("VJC23C", "VJC23C:table:1"))
        self.assertIn(f"{source.row_label} — VJC23C, trang {source.page}", run.text)
        self.assertEqual(kinds(run), ["plan", "metrics", "gather", "solve", "answer"])
        self.assertEqual([(l.leaf_id, l.year, l.outcome) for l in run.evidence],
                         [("interest_expense", 2023, "Found")])
        self.assertEqual(stages.counts, Counter({"QueryPlan": 1, "SolutionDraft": 1}))

    def test_multi_hop_calculation_runs_in_the_sandbox(self):
        agent, _, stages = make_agent(CHANGE_PLAN, draft(code=CHANGE_CODE, value="-566.612950291",
                                                         needs=(INTEREST_2023, INTEREST_2022)),
                                      config=ADVANCED)
        run = agent.run(Q_CHANGE)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(run.answer.value, Quantity(D("-566612950291"), Dimension.MONEY))
        # Both years come from the initial collection (decomposition), none from the solver.
        self.assertEqual(sorted((l.leaf_id, l.year) for l in run.evidence),
                         [("interest_expense", 2022), ("interest_expense", 2023)])
        self.assertEqual(kinds(run).count("gather"), 1)
        self.assertEqual(len(run.sources), 2)
        self.assertEqual(stages.counts, Counter({"QueryPlan": 1, "SolutionDraft": 1}))

    def test_metric_dependencies_with_prior_year_balance_are_collected_up_front(self):
        agent, _, _ = make_agent(ROE_PLAN, draft(code=ROE_CODE, value="10", unit="percent", needs=(ROE_NEED,)),
                                 config=ADVANCED, store=roe_store())
        run = agent.run(Q_ROE)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(run.answer.value, Quantity(D("0.1"), Dimension.RATIO))
        found = {(l.leaf_id, l.year) for l in run.evidence if l.outcome == "Found"}
        self.assertLessEqual({("profit_after_tax", 2023), ("owners_equity", 2023), ("owners_equity", 2022)},
                             found)
        self.assertEqual(kinds(run).count("gather"), 1)  # no solver-driven gathering

    def test_invalid_plan_is_refused_without_repair(self):
        agent, scripted, stages = make_agent(BAD_YEAR_PLAN, config=ADVANCED)
        run = agent.run(Q_LOOKUP)
        self.assertEqual((run.status, run.reason), ("refused", "plan_invalid"))
        self.assertIn("- year 2022 is not in the question", run.text)
        self.assertEqual((run.llm_calls, stages.counts), (1, Counter({"QueryPlan": 1})))
        self.assertEqual(kinds(run), ["answer"])

    def test_agentic_config_repairs_the_same_invalid_plan(self):
        agent, scripted, _ = make_agent(BAD_YEAR_PLAN, LOOKUP_PLAN, draft(), config=AGENTIC)
        run = agent.run(Q_LOOKUP)
        self.assertEqual(run.status, "answered", run.text)
        self.assertIn("year 2022 is not in the question", scripted.prompts[1])

    def test_failed_verification_is_final(self):
        agent, scripted, stages = make_agent(LOOKUP_PLAN, draft(value="5"), config=ADVANCED)
        run = agent.run(Q_LOOKUP)
        self.assertEqual((run.status, run.reason, run.answer), ("refused", "gates_failed", None))
        self.assertIn("agreement", run.text)  # the gate's failure reason is kept
        self.assertEqual(stages.counts["SolutionDraft"], 1)
        (solve,) = [e for e in run.events if e.kind == "solve"]
        self.assertEqual(solve.data["outcome"], "repair")

    def test_agentic_config_regenerates_after_the_same_failure(self):
        agent, scripted, stages = make_agent(LOOKUP_PLAN, draft(value="5"), draft(), config=AGENTIC)
        run = agent.run(Q_LOOKUP)
        self.assertEqual(run.status, "answered", run.text)
        self.assertEqual(stages.counts["SolutionDraft"], 2)
        self.assertIn("Problems found:", scripted.prompts[-1])

    def test_sandbox_failure_is_final(self):
        bad = 'def solution():\n    import os\n    return answer(fact("interest_expense", "VJC", 2023), "ty")\n'
        agent, _, stages = make_agent(LOOKUP_PLAN, draft(code=bad), config=ADVANCED)
        run = agent.run(Q_LOOKUP)
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))
        self.assertIn("import is forbidden", run.text)
        self.assertEqual(stages.counts["SolutionDraft"], 1)

    def test_malformed_solution_is_final(self):
        agent, _, stages = make_agent(LOOKUP_PLAN, LlmMalformedOutput("ValidationError"), config=ADVANCED)
        run = agent.run(Q_LOOKUP)
        self.assertEqual((run.status, run.reason), ("refused", "gates_failed"))
        self.assertIn(MALFORMED_DRAFT, run.text)
        self.assertEqual(stages.counts["SolutionDraft"], 1)

    def test_solver_cannot_gather_after_the_initial_collection(self):
        agent, _, stages = make_agent(LOOKUP_PLAN, draft(code=CODE_2022, needs=(INTEREST_2022,)),
                                      config=ADVANCED)
        run = agent.run(Q_LOOKUP)
        self.assertEqual((run.status, run.reason), ("refused", "data_not_gathered"))
        self.assertTrue(run.text.startswith("Phép tính cần số liệu chưa được thu thập."), run.text)
        self.assertIn("- metric: interest_expense VJC 2022 (hợp nhất)", run.text)
        self.assertEqual([(l.leaf_id, l.year) for l in run.evidence], [("interest_expense", 2023)])
        self.assertEqual(kinds(run).count("gather"), 1)
        self.assertEqual(stages.counts["SolutionDraft"], 1)

    def test_agentic_config_gathers_the_solvers_new_needs(self):
        replies = [draft(code=CODE_2022, needs=(INTEREST_2022,))] * 4
        agent, _, _ = make_agent(LOOKUP_PLAN, *replies, config=AGENTIC)
        run = agent.run(Q_LOOKUP)
        self.assertIn(("interest_expense", 2022), [(l.leaf_id, l.year) for l in run.evidence])
        self.assertEqual(kinds(run).count("gather"), 2)
        self.assertNotEqual(run.reason, "data_not_gathered")

    def test_missing_evidence_is_refused(self):
        question = "Chi phí lãi vay năm 2030 của VJC là bao nhiêu tỷ đồng?"
        missing_plan = QueryPlan.model_validate(
            plan(question, sq(ticker="VJC", year=2030, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng")))
        code = GOOD_CODE.replace("2023", "2030")
        need = NeedModel(node_id="interest_expense", ticker="VJC", year=2030)
        agent, _, stages = make_agent(missing_plan, draft(code=code, needs=(need,)), config=ADVANCED)
        run = agent.run(question)
        self.assertEqual((run.status, run.reason, run.answer, run.sources),
                         ("refused", "facts_missing", None, ()))
        self.assertTrue(run.text.startswith("Không đủ số liệu để trả lời."), run.text)
        self.assertIn("interest_expense VJC 2030 (hợp nhất): ReportMissing", run.text)
        self.assertEqual(stages.counts["SolutionDraft"], 1)

    def test_first_attempt_prompts_are_identical_across_systems(self):
        prompts = []
        for config in (ADVANCED, AGENTIC):
            agent, scripted, _ = make_agent(LOOKUP_PLAN, draft(), config=config)
            self.assertEqual(agent.run(Q_LOOKUP).status, "answered")
            prompts.append(scripted.prompts)
        self.assertEqual(prompts[0], prompts[1])


class TelemetryTest(unittest.TestCase):
    def test_stage_counter_counts_failures_by_schema(self):
        stages = StageCounter(ScriptedLlm(LOOKUP_PLAN, LlmUnavailable("TimeoutError")))
        stages("p", QueryPlan)
        with self.assertRaises(LlmUnavailable):
            stages("p", SolutionDraft)
        self.assertEqual(stages.counts, Counter({"QueryPlan": 1, "SolutionDraft": 1}))

    def test_retrieval_counter_counts_and_delegates(self):
        class Inner:
            mode = "hybrid_rerank"

            def __init__(self):
                self.fail = False

            def rank(self, ticker, scope, report_year, leaf):
                if self.fail:
                    raise RuntimeError("down")
                return (RankedTable("c1", 1),)

        inner, counter = Inner(), RetrievalCounter()
        wrapped = counter(inner)
        self.assertEqual(wrapped.mode, "hybrid_rerank")
        self.assertEqual(wrapped.rank("VJC", "consolidated", 2023, None), (RankedTable("c1", 1),))
        inner.fail = True
        with self.assertRaises(RuntimeError):
            counter(inner).rank("VJC", "consolidated", 2023, None)
        self.assertEqual(counter.calls, 2)

    def test_token_usage_reads_usage_metadata_and_llm_output(self):
        usage = TokenUsage()
        message = AIMessage(content="", usage_metadata={"input_tokens": 10, "output_tokens": 4, "total_tokens": 14})
        usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
        usage.on_llm_end(LLMResult(generations=[[]], llm_output={"token_usage": {"prompt_tokens": 3,
                                                                              "completion_tokens": 2}}))
        usage.on_llm_end(LLMResult(generations=[[]]))
        usage.on_llm_error(TimeoutError())
        self.assertEqual(usage.snapshot(), (13, 6, 2, 1, 1))

    def test_token_usage_is_wired_through_model_callbacks(self):
        usage = TokenUsage()
        message = AIMessage(content="x", usage_metadata={"input_tokens": 7, "output_tokens": 2, "total_tokens": 9})
        GenericFakeChatModel(messages=iter([message]), callbacks=[usage]).invoke("p")
        self.assertEqual(usage.snapshot(), (7, 2, 1, 0, 0))

    def test_token_record_cost_only_when_complete(self):
        pricing = Pricing(D("2"), D("8"))
        complete = token_record((0, 0, 0, 0, 0), (1_000_000, 500_000, 3, 0, 0), pricing)
        self.assertEqual(complete["total"], 1_500_000)
        self.assertEqual(D(complete["estimated_cost_usd"]), D("6"))
        partial = token_record((0, 0, 0, 0, 0), (100, 50, 1, 1, 0), pricing)
        self.assertEqual((partial["complete"], partial["estimated_cost_usd"]), (False, None))
        self.assertIsNone(token_record((5, 5, 1, 0, 0), (5, 5, 1, 0, 1), pricing))  # nothing reported
        self.assertIsNone(token_record((0, 0, 0, 0, 0), (10, 5, 1, 0, 0), None)["estimated_cost_usd"])

    def test_pricing_is_validated(self):
        for values in ((D("-1"), D("1")), (D("NaN"), D("1")), (1, D("1"))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Pricing(*values)

    def test_openai_llm_passes_callbacks_to_the_client_it_builds(self):
        usage = TokenUsage()
        with mock.patch("langchain_openai.ChatOpenAI") as chat:
            openai_llm("m", callbacks=[usage])
        self.assertEqual(chat.call_args.kwargs["callbacks"], [usage])
        self.assertNotIn("temperature", chat.call_args.kwargs)  # provider default unless set
        self.assertNotIn("seed", chat.call_args.kwargs)
        with mock.patch("langchain_openai.ChatOpenAI") as chat:
            openai_llm("m", temperature=0.0, seed=7)
        self.assertEqual((chat.call_args.kwargs["temperature"], chat.call_args.kwargs["seed"]), (0.0, 7))
        for kwargs in ({"callbacks": [usage]}, {"temperature": 0.0}, {"seed": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                openai_llm(client=object(), **kwargs)

    def test_build_agent_wraps_the_shared_retriever(self):
        reset_retriever_cache()
        self.addCleanup(reset_retriever_cache)
        shared, counter = mock.Mock(mode="hybrid_rerank"), RetrievalCounter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("src.retrieval.table_retriever.open_table_retriever", return_value=shared):
                agent = build_agent(ADVANCED, llm=CountingLlm(ScriptedLlm()), db=Path(tmp) / "c.sqlite3",
                                    bm25_dir=Path(tmp) / "bm25", chroma_dir=Path(tmp) / "chroma",
                                    retriever_wrapper=counter)
                retriever = agent._extractor_factory(None)._retriever
        shared.rank.return_value = (RankedTable("c2", 1), RankedTable("c1", 0))
        retriever.rank("VJC", "consolidated", 2023, None)
        shared.rank.assert_called_once_with("VJC", "consolidated", 2023, None)
        self.assertEqual((retriever.mode, counter.calls), ("hybrid_rerank", 1))
        self.assertEqual(counter.log, [{"ticker": "VJC", "scope": "consolidated", "report_year": 2023,
                                        "leaf_id": None, "ranked": ["c1", "c2"]}])
        shared.rank.side_effect = RuntimeError("down")
        with self.assertRaises(RuntimeError):
            retriever.rank("VJC", "consolidated", 2023, None)
        self.assertEqual((counter.calls, counter.log[-1]["error"], counter.log[-1]["ranked"]), (2, "RuntimeError", None))


class RunRecordTest(unittest.TestCase):
    def runner(self, *replies, config=ADVANCED, semantic=None):
        built = {}

        def build(config, *, llm, db, bm25_dir, chroma_dir, retriever_wrapper, semantic=None):
            built.update(config=config, wrapper=retriever_wrapper)
            agent, _, _ = make_agent(config=config)
            # Route the agent's LLM through the runner's counters.
            return ReasoningAgent(QueryParaphraser(lambda p: llm(p, QueryPlan), registry=REGISTRY,
                                                   settings=SETTINGS, provider_errors=(LlmUnavailable,)),
                                  tree, templates, agent._extractor_factory, llm, config)

        runner = open_runner("advanced_rag" if config is ADVANCED else "agentic_rag", db=Path("db"),
                             bm25_dir=Path("bm25"), chroma_dir=Path("chroma"), model="test-model",
                             manifest_id="run-1", llm=ScriptedLlm(*replies), build=build,
                             semantic=semantic or default_layer())
        return runner, built

    def test_exception_keeps_the_calls_made_before_it(self):
        runner, _ = self.runner(LOOKUP_PLAN, RuntimeError("secret"))
        with self.assertLogs("src.agent.experiment", level="ERROR") as logs:
            rec = runner.run(3, Q_LOOKUP)
        self.assertIn("agent run failed for id 3", logs.output[0])
        self.assertEqual((rec["status"], rec["reason"], rec["manifest_id"]),
                         ("error", "exception:RuntimeError", "run-1"))
        telemetry = rec["telemetry"]
        self.assertEqual((telemetry["llm_calls"], telemetry["llm_calls_by_stage"], telemetry["retrieval_calls"],
                          telemetry["tokens"]), (2, {"QueryPlan": 1, "SolutionDraft": 1}, 0, None))
        self.assertGreaterEqual(telemetry["seconds"], 0)
        self.assertNotIn("secret", json.dumps(rec))

    def test_record_of_an_answered_run(self):
        runner, built = self.runner(LOOKUP_PLAN, draft())
        self.assertEqual(built["config"], ADVANCED)
        self.assertIsInstance(built["wrapper"], RetrievalCounter)
        built["wrapper"].log.append({"ranked": ["earlier-question"]})  # not this question's call
        rec = runner.run(7, Q_LOOKUP)
        json.dumps(rec, ensure_ascii=False)  # serializable
        self.assertEqual((rec["id"], rec["system"], rec["model"], rec["status"], rec["reason"],
                          rec["manifest_id"]), (7, "advanced_rag", "test-model", "answered", None, "run-1"))
        self.assertEqual(rec["config"]["max_repairs"], 0)
        self.assertEqual(rec["answer"], {"kind": "quantity", "value": {"value": "-1950254195864",
                                                                       "dimension": "money"},
                                         "unit": "ty", "display": "-1.950,25 tỷ đồng"})
        self.assertEqual([(s["chunk_id"], bool(s["raw_text"])) for s in rec["sources"]], [("VJC23C:table:1", True)])
        self.assertEqual(rec["retrieval"], [])
        self.assertEqual([(e["leaf_id"], e["outcome"], e["value"]) for e in rec["evidence"]],
                         [("interest_expense", "Found", "-1950254195864")])
        self.assertEqual(rec["calculation"], {"code": GOOD_CODE, "attempts": 1})
        self.assertEqual(rec["verification"], {"passed": True, "attempts": [
            {"number": 1, "outcome": "passed", "problems": []}]})
        telemetry = rec["telemetry"]
        self.assertEqual((telemetry["llm_calls"], telemetry["retrieval_calls"], telemetry["tokens"],
                          telemetry["solver_gather_rounds"]), (2, 0, None, 0))
        self.assertEqual(telemetry["llm_calls_by_stage"], {"QueryPlan": 1, "SolutionDraft": 1})

    def test_counters_are_per_question(self):
        runner, _ = self.runner(LOOKUP_PLAN, draft(), BAD_YEAR_PLAN)
        runner.run(1, Q_LOOKUP)
        rec = runner.run(2, Q_LOOKUP)
        self.assertEqual((rec["status"], rec["reason"]), ("refused", "plan_invalid"))
        self.assertEqual(rec["telemetry"]["llm_calls_by_stage"], {"QueryPlan": 1})
        self.assertEqual((rec["calculation"], rec["verification"]["passed"]),
                         ({"code": None, "attempts": 0}, False))

    def test_every_record_carries_fingerprint(self):
        layer = default_layer()
        runner, _ = self.runner(LOOKUP_PLAN, draft(), semantic=layer)
        ok = runner.run(1, Q_LOOKUP)
        with self.assertLogs("src.agent.experiment", level="ERROR"):
            failed = runner.run(2, Q_LOOKUP)  # the scripted LLM is exhausted: the agent raises
        self.assertEqual(ok["status"], "answered")
        self.assertEqual(failed["status"], "error")
        self.assertEqual({ok["semantic_fingerprint"], failed["semantic_fingerprint"]}, {layer.fingerprint})

    def test_open_runner_passes_one_layer_to_build(self):
        layer, seen = default_layer(), {}
        open_runner("advanced_rag", db=Path("db"), bm25_dir=Path("bm25"), chroma_dir=Path("chroma"),
                    llm=ScriptedLlm(), semantic=layer, build=lambda *a, **k: seen.update(k))
        self.assertIs(seen["semantic"], layer)

    def test_hybrid_retrieval_requires_a_chroma_dir(self):
        with self.assertRaises(ValueError):
            open_runner("advanced_rag", db=Path("db"), bm25_dir=Path("bm25"), chroma_dir=None,
                        llm=ScriptedLlm(), build=lambda *a, **k: None)

    def test_error_record_keeps_only_the_class_name(self):
        rec = error_record(question_id=1, question="q", system="advanced_rag", config=ADVANCED, model="m",
                           error=RuntimeError("secret"), seconds=0.5)
        self.assertEqual((rec["status"], rec["reason"]), ("error", "exception:RuntimeError"))
        self.assertNotIn("secret", json.dumps(rec))


class _UsageStub:
    """Structured LLM that reports usage per schema through a TokenUsage, as a model callback would."""

    def __init__(self, usage, *, report=True):
        self.usage, self.report = usage, report

    def __call__(self, prompt, schema):
        tokens = {"QueryPlan": (100, 10), "MetricChoices": (50, 5)}[schema.__name__]
        if self.report:
            message = AIMessage(content="", usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                                                            "total_tokens": sum(tokens)})
        else:
            message = AIMessage(content="")
        self.usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))


class _CallingAgent:
    def __init__(self, stages, schemas):
        self.stages, self.schemas = stages, schemas

    def run(self, question, qa_history=()):
        for schema in self.schemas:
            self.stages("p", schema)
        return AgentRun("refused", "", "x", None, (), (), 0, 0.0)


def _tokens_runner(stages, agent_schemas, usage):
    return ExperimentRunner("advanced_rag", _CallingAgent(stages, agent_schemas), config=ADVANCED, model="m",
                            stages=stages, retrieval=RetrievalCounter(), usage=usage,
                            semantic_fingerprint="f" * 64)


class TokensByStageTest(unittest.TestCase):
    def runner(self, schemas):
        usage = TokenUsage()
        return _tokens_runner(StageCounter(_UsageStub(usage), usage), schemas, usage)

    def test_tokens_by_stage_sums_to_total(self):
        rec = self.runner([QueryPlan, MetricChoices, QueryPlan]).run(1, "q")
        by_stage = rec["telemetry"]["tokens_by_stage"]
        self.assertEqual(by_stage, {
            "MetricChoices": {"calls": 1, "input_tokens": 50, "output_tokens": 5, "complete": True},
            "QueryPlan": {"calls": 2, "input_tokens": 200, "output_tokens": 20, "complete": True}})
        tokens = rec["telemetry"]["tokens"]
        self.assertEqual(sum(v["input_tokens"] for v in by_stage.values()), tokens["input"])
        self.assertEqual(sum(v["output_tokens"] for v in by_stage.values()), tokens["output"])

    def test_tokens_are_per_record(self):
        runner = self.runner([QueryPlan])
        runner.run(1, "q")
        self.assertEqual(runner.run(2, "q")["telemetry"]["tokens_by_stage"]["QueryPlan"]["input_tokens"], 100)

    def test_tokens_without_usage_are_incomplete(self):
        usage = TokenUsage()
        reported, silent = _UsageStub(usage), _UsageStub(usage, report=False)
        stages = StageCounter(lambda p, s: (silent if usage.reported else reported)(p, s), usage)
        rec = _tokens_runner(stages, [QueryPlan, QueryPlan], usage).run(1, "q")
        self.assertEqual(rec["telemetry"]["tokens_by_stage"],
                         {"QueryPlan": {"calls": 2, "input_tokens": 100, "output_tokens": 10, "complete": False}})

    def test_no_usage_means_no_stage_tokens(self):
        stages = StageCounter(lambda p, s: None)
        rec = _tokens_runner(stages, [QueryPlan], None).run(1, "q")
        self.assertIsNone(rec["telemetry"]["tokens_by_stage"])

    def test_record_has_no_per_call_list(self):
        rec = self.runner([QueryPlan, MetricChoices]).run(1, "q")
        for value in rec["telemetry"]["tokens_by_stage"].values():
            self.assertEqual(set(value), {"calls", "input_tokens", "output_tokens", "complete"})

    def test_failed_call_is_counted_and_incomplete(self):
        usage = TokenUsage()

        def failing(prompt, schema):
            usage.on_llm_error(TimeoutError())
            raise LlmUnavailable("TimeoutError")

        stages = StageCounter(failing, usage)
        with self.assertRaises(LlmUnavailable):
            stages("p", QueryPlan)
        self.assertEqual(stages.tokens["QueryPlan"], [1, 0, 0, 0, 0, 1])


def _index_dirs(root: Path) -> None:
    """A database file, a BM25 directory with its pickle and manifest, and a Chroma directory."""
    (root / "db.sqlite3").write_bytes(b"")
    (root / "bm25").mkdir()
    (root / "bm25" / "bm25-table.pkl").write_bytes(b"pickle")
    (root / "bm25" / "bm25-table.json").write_text('{"document_count": 1}', encoding="utf-8")
    (root / "chroma").mkdir()


class ManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        _index_dirs(self.tmp)
        self.questions = self.tmp / "q.jsonl"
        self.questions.write_text('{"id": 1, "question": "x"}\n', encoding="utf-8")

    def manifest(self, system="advanced_rag", **overrides):
        kwargs = dict(model="m", temperature=None, seed=None, pricing=None, questions=self.questions,
                      db=self.tmp / "db.sqlite3", bm25_dir=self.tmp / "bm25", chroma_dir=self.tmp / "chroma",
                      repo_root=PROJECT_ROOT)
        kwargs.update(overrides)
        return run_manifest(system, **kwargs)

    def test_manifest_records_code_data_indexes_and_parameters(self):
        manifest = self.manifest(temperature=0.0, seed=7, pricing=Pricing(D("1"), D("2")))
        json.dumps(manifest)
        self.assertEqual(manifest["config"], dataclasses.asdict(ADVANCED))
        self.assertEqual(manifest["llm"], {"provider": "openai", "model": "m", "timeout": 60, "max_retries": 1,
                                           "temperature": 0.0, "seed": 7})
        self.assertEqual(manifest["pricing"], {"input_per_mtok": "1", "output_per_mtok": "2"})
        self.assertRegex(manifest["code"]["commit"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(manifest["code"]["dirty"], bool)
        self.assertEqual(manifest["dataset"]["sha256"], hashlib.sha256(self.questions.read_bytes()).hexdigest())
        self.assertEqual(manifest["corpus"]["size"], 0)
        self.assertIsNotNone(manifest["bm25"]["manifest_sha256"])
        self.assertEqual(manifest["bm25"]["pickle"]["size"], 6)
        self.assertEqual(manifest["chroma"]["name"], "chroma")
        self.assertEqual(manifest["retrieval"], {"k": 10, "depth": 20, "fp16": True, "rrf_constant": 60})
        self.assertEqual(manifest["models"], {"embedding": "BAAI/bge-m3", "reranker": "BAAI/bge-reranker-base"})

    def test_manifest_id_changes_with_any_input(self):
        base = manifest_id(self.manifest())
        self.assertEqual(base, manifest_id(self.manifest()))
        self.assertNotEqual(base, manifest_id(self.manifest("agentic_rag")))
        self.assertNotEqual(base, manifest_id(self.manifest(temperature=0.0)))
        self.questions.write_text('{"id": 1, "question": "y"}\n', encoding="utf-8")
        self.assertNotEqual(base, manifest_id(self.manifest()))

    def test_manifest_has_semantic_identity(self):
        layer = default_layer()
        manifest = self.manifest(semantic=layer)
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["semantic"], {"fingerprint": layer.fingerprint,
                                                "version": SEMANTIC_FINGERPRINT_VERSION,
                                                "vocabulary_chars": len(vocabulary_block(layer))})
        self.assertEqual(manifest["semantic"]["version"], 1)
        self.assertIs(manifest["code"]["official"], False)
        self.assertIs(self.manifest(semantic=layer, official=True)["code"]["official"], True)

    def test_changed_fingerprint_changes_manifest_id(self):
        metrics, semantic = self.tmp / "metrics", self.tmp / "semantic"
        shutil.copytree(DEFAULT_METRICS_DIR, metrics)
        shutil.copytree(DEFAULT_SEMANTIC_DIR, semantic)
        original = SemanticLayer.load(metrics, semantic)
        path = metrics / "corporate_leaves.yaml"
        text = path.read_text(encoding="utf-8")
        self.assertIn("doanh thu bán hàng và cung cấp dịch vụ,", text)
        path.write_text(text.replace("doanh thu bán hàng và cung cấp dịch vụ,", "doanh thu bán hàng dịch vụ,", 1),
                        encoding="utf-8", newline="\n")
        changed = SemanticLayer.load(metrics, semantic)
        self.assertNotEqual(original.fingerprint, changed.fingerprint)
        first, second = self.manifest(semantic=original), self.manifest(semantic=changed)
        self.assertNotEqual(manifest_id(first), manifest_id(second))
        self.assertEqual(_load_script()._manifest_differences(first, second), ["semantic"])

    def test_manifest_defaults_to_the_default_layer(self):
        self.assertEqual(self.manifest()["semantic"]["fingerprint"], default_layer().fingerprint)

    def test_git_state_is_none_outside_a_repository(self):
        manifest = self.manifest(repo_root=self.tmp)
        git = {key: value for key, value in manifest["code"].items() if key != "official"}  # official is a flag
        self.assertEqual(git, {"commit": None, "dirty": None, "untracked": None})


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class OfficialRunTest(unittest.TestCase):
    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.repo, ignore_errors=True))
        self.git("init", "-q")
        (self.repo / ".gitignore").write_text("outputs/\n", encoding="utf-8")
        (self.repo / "a.txt").write_text("one\n", encoding="utf-8")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "x")

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True)

    def test_tracked_changes(self):
        (self.repo / "a.txt").write_text("two\n", encoding="utf-8")
        self.assertEqual(clean_tree_problems(self.repo), ["tracked changes"])

    def test_untracked_files(self):
        (self.repo / "new.txt").write_text("x", encoding="utf-8")
        self.assertEqual(clean_tree_problems(self.repo), ["untracked files"])

    def test_clean_tree_ignores_ignored_paths(self):
        (self.repo / "outputs").mkdir()
        (self.repo / "outputs" / "x.jsonl").write_text("{}", encoding="utf-8")
        self.assertEqual(clean_tree_problems(self.repo), [])

    def test_not_a_repository(self):
        other = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(other, ignore_errors=True))
        self.assertEqual(clean_tree_problems(other), ["git unavailable"])

    def test_git_state_reports_untracked(self):
        self.assertIs(_git_state(self.repo)["untracked"], False)
        (self.repo / "new.txt").write_text("x", encoding="utf-8")
        state = _git_state(self.repo)
        self.assertEqual((state["dirty"], state["untracked"]), (False, True))


def _load_script():
    spec = importlib.util.spec_from_file_location("run_experiment", PROJECT_ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeRunner:
    """Stands in for ExperimentRunner; records carry the manifest id the script opened it with."""

    config, model = ADVANCED, "m"

    def __init__(self):
        self.calls = []
        self.manifest_id = None

    def open(self, *args, manifest_id=None, **kwargs):
        self.manifest_id = manifest_id
        return self

    def run(self, question_id, question, qa_history=()):
        self.calls.append((question_id, question, qa_history))
        return {"id": question_id, "status": "answered", "reason": None, "manifest_id": self.manifest_id}


class RunExperimentScriptTest(unittest.TestCase):
    def setUp(self):
        self.script = _load_script()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        _index_dirs(self.tmp)
        self.questions = self.tmp / "q.jsonl"
        self.questions.write_text(
            json.dumps({"id": 1, "question": "Câu một?", "answer": "GOLD", "program": "GOLD"}) + "\n"
            + json.dumps({"id": 2, "question": "Câu hai?"}) + "\n", encoding="utf-8")
        self.out = self.tmp / "out.jsonl"
        self.stderr = ""
        self.problems = []

    def argv(self, *extra, system="advanced_rag"):
        return ["--system", system, "--questions", str(self.questions), "--out", str(self.out),
                "--db", str(self.tmp / "db.sqlite3"), "--bm25-dir", str(self.tmp / "bm25"),
                "--chroma-dir", str(self.tmp / "chroma"), *extra]

    def main(self, *extra, system="advanced_rag"):
        runner, stderr = FakeRunner(), io.StringIO()
        # Git is real in ManifestTest; here it only slows the tests down (about 2 s per call).
        with mock.patch.object(self.script, "open_runner", side_effect=runner.open) as opener, \
                mock.patch.object(self.script, "clean_tree_problems", side_effect=lambda root: list(self.problems)), \
                mock.patch("src.agent.experiment._git_state",
                           return_value={"commit": "c" * 40, "dirty": False, "untracked": False}), \
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), \
                redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            try:
                code = self.script.main(self.argv(*extra, system=system))
            finally:
                self.stderr = stderr.getvalue()
        return code, runner, opener

    def records(self):
        return [json.loads(line) for line in self.out.read_text(encoding="utf-8").splitlines()]

    def sidecar(self):
        return json.loads((self.tmp / "out.jsonl.manifest.json").read_text(encoding="utf-8"))

    def append(self, text):
        with open(self.out, "a", encoding="utf-8") as handle:
            handle.write(text)

    def test_read_questions_drops_every_other_field(self):
        items = self.script.read_questions(self.questions)
        self.assertEqual(items, [{"id": 1, "question": "Câu một?", "qa_history": []},
                                 {"id": 2, "question": "Câu hai?", "qa_history": []}])

    def test_read_questions_rejects_bad_lines(self):
        for line in ('{"question": "x"}', '{"id": 1, "question": " "}', '{"id": 1, "question": "x", "qa_history": 1}'):
            self.questions.write_text(line + "\n", encoding="utf-8")
            with self.subTest(line=line), self.assertRaises(ValueError):
                self.script.read_questions(self.questions)
        self.questions.write_text('{"id": 1, "question": "a"}\n{"id": "1", "question": "b"}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.script.read_questions(self.questions)

    def test_runs_every_question_and_never_passes_gold_fields(self):
        code, runner, opener = self.main("--temperature", "0", "--seed", "3")
        self.assertEqual(code, 0)
        self.assertEqual(opener.call_args.args, ("advanced_rag",))
        self.assertEqual((opener.call_args.kwargs["temperature"], opener.call_args.kwargs["seed"]), (0.0, 3))
        self.assertEqual(runner.calls, [(1, "Câu một?", []), (2, "Câu hai?", [])])
        self.assertEqual([r["id"] for r in self.records()], [1, 2])
        self.assertNotIn("GOLD", self.out.read_text(encoding="utf-8"))

    def test_writes_the_manifest_and_stamps_every_record(self):
        self.main()
        manifest = self.sidecar()
        self.assertEqual((manifest["system"], manifest["llm"]["temperature"]), ("advanced_rag", None))
        self.assertEqual({r["manifest_id"] for r in self.records()}, {manifest_id(manifest)})

    def test_refuses_a_non_empty_output_and_resumes(self):
        self.main("--limit", "1")
        with self.assertRaises(SystemExit):
            self.main()
        _, runner, _ = self.main("--resume")
        self.assertEqual([c[0] for c in runner.calls], [2])
        self.assertEqual([r["id"] for r in self.records()], [1, 2])

    def test_resume_refuses_another_system_or_parameters(self):
        self.main("--limit", "1")
        for extra, system in (((), "agentic_rag"), (("--temperature", "0"), "advanced_rag")):
            with self.subTest(extra=extra, system=system):
                with self.assertRaises(SystemExit):
                    self.main("--resume", *extra, system=system)
                self.assertIn("manifest differs", self.stderr)
        self.assertEqual([r["id"] for r in self.records()], [1])

    def test_resume_refuses_records_of_another_run(self):
        self.main("--limit", "1")
        self.append(json.dumps({"id": 2, "status": "answered", "reason": None, "manifest_id": "other"}) + "\n")
        with self.assertRaises(SystemExit):
            self.main("--resume")
        self.assertIn("belongs to another run", self.stderr)

    def test_resume_refuses_a_missing_manifest(self):
        self.main("--limit", "1")
        (self.tmp / "out.jsonl.manifest.json").unlink()
        with self.assertRaises(SystemExit):
            self.main("--resume")
        self.assertIn("is missing", self.stderr)

    def test_resume_removes_only_an_incomplete_final_line(self):
        self.main("--limit", "1")
        self.append('{"id": 2, "status": "ans')  # interrupted write
        _, runner, _ = self.main("--resume")
        self.assertIn("removed an incomplete final line", self.stderr)
        self.assertEqual([c[0] for c in runner.calls], [2])
        self.assertEqual([r["id"] for r in self.records()], [1, 2])

    def test_resume_refuses_a_malformed_complete_line(self):
        self.main("--limit", "1")
        self.append("not json\n")
        with self.assertRaises(SystemExit):
            self.main("--resume")
        self.assertIn("not a JSON record", self.stderr)

    def test_official_refuses_dirty_tree(self):
        self.problems = ["tracked changes"]
        with self.assertRaises(SystemExit) as caught:
            self.main("--official")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("tracked changes", self.stderr)
        self.assertFalse(self.out.exists())

    def test_official_clean_tree_runs_and_is_labelled(self):
        code, _, _ = self.main("--official")
        self.assertEqual((code, self.sidecar()["code"]["official"]), (0, True))

    def test_non_official_dirty_tree_runs(self):
        self.problems = ["tracked changes"]
        code, _, _ = self.main()
        self.assertEqual(code, 0)
        self.assertIs(self.sidecar()["code"]["official"], False)
        self.assertEqual([r["id"] for r in self.records()], [1, 2])

    def test_official_resume_refuses_once_dirty(self):
        self.main("--official", "--limit", "1")
        self.problems = ["tracked changes"]
        with self.assertRaises(SystemExit):
            self.main("--official", "--resume")
        self.assertIn("tracked changes", self.stderr)
        self.assertEqual([r["id"] for r in self.records()], [1])

    def test_resume_refuses_when_official_flag_changes(self):
        self.main("--limit", "1")
        with self.assertRaises(SystemExit):
            self.main("--official", "--resume")
        self.assertIn("manifest differs", self.stderr)
        self.assertIn("code", self.stderr)

    def test_layer_is_loaded_once_and_shared(self):
        _, _, opener = self.main()
        self.assertIs(opener.call_args.kwargs["semantic"], default_layer())
        self.assertEqual(self.sidecar()["semantic"]["fingerprint"], default_layer().fingerprint)

    def test_rejects_bad_arguments(self):
        for extra in (("--ids", "9"), ("--input-price-per-mtok", "1"), ("--temperature", "3")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.main(*extra)


if __name__ == "__main__":
    unittest.main()
