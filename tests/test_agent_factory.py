from pathlib import Path
import dataclasses
import pkgutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import src.agent
from config.settings import ParaphraseSettings
from src.agent.agent import ReasoningAgent
from src.agent.factory import build_agent, reset_retriever_cache
from src.agent.llm import CountingLlm
from src.agent.experiment import experiment_config
from src.agent.types import AgentConfig
from src.extraction.extractor import LeafExtractor
from src.semantic import default_layer
from tests.agent_fixtures import ScriptedLlm, planner_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AgentFactoryTests(unittest.TestCase):
    def setUp(self):
        reset_retriever_cache()
        self.addCleanup(reset_retriever_cache)

    def test_retriever_is_shared_across_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("src.retrieval.table_retriever.open_table_retriever",
                            return_value=object()) as opener:
                agents = [build_agent(AgentConfig(retriever_mode="bm25", max_repairs=n),
                                      llm=CountingLlm(ScriptedLlm()), db=Path(tmp) / "c.sqlite3",
                                      bm25_dir=Path(tmp) / "bm25", chroma_dir=None) for n in (1, 2)]
                extractors = [a._extractor_factory(None) for a in agents]
                self.assertEqual(opener.call_count, 1)
                self.assertIs(extractors[0]._retriever, extractors[1]._retriever)

    def test_build_agent_without_retriever_touches_no_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with mock.patch("src.retrieval.table_retriever.open_table_retriever") as opener:
                agent = build_agent(AgentConfig(retriever_mode="none"),
                                    llm=CountingLlm(ScriptedLlm()), db=missing / "corpus.sqlite3",
                                    bm25_dir=missing / "bm25", chroma_dir=missing / "chroma")
                self.assertIsInstance(agent, ReasoningAgent)
                self.assertIsInstance(agent._extractor_factory(None), LeafExtractor)
                opener.assert_not_called()

    def test_retriever_opens_once_and_lazily_for_bm25(self):
        sentinel = object()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("src.retrieval.table_retriever.open_table_retriever",
                            return_value=sentinel) as opener:
                agent = build_agent(AgentConfig(retriever_mode="bm25"),
                                    llm=CountingLlm(ScriptedLlm()), db=Path(tmp) / "c.sqlite3",
                                    bm25_dir=Path(tmp) / "bm25", chroma_dir=None)
                opener.assert_not_called()
                first, second = agent._extractor_factory(None), agent._extractor_factory(None)
                self.assertEqual(opener.call_count, 1)
                self.assertIs(first._retriever, sentinel)
                self.assertIs(second._retriever, sentinel)
                self.assertEqual(opener.call_args.kwargs["mode"], "bm25")

    def test_build_agent_shares_one_layer(self):
        layer = default_layer()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("src.retrieval.table_retriever.open_table_retriever", return_value=object()):
                agents = [build_agent(experiment_config(system), llm=CountingLlm(ScriptedLlm()),
                                      db=Path(tmp) / "c.sqlite3", bm25_dir=Path(tmp) / "bm25",
                                      chroma_dir=None, semantic=layer)
                          for system in ("advanced_rag", "agentic_rag")]
        for agent in agents:
            self.assertIs(agent._paraphraser._semantic, layer)
            self.assertIs(agent._semantic, layer)
        default_agent = build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()),
                                    db=Path("x.sqlite3"), bm25_dir=Path("bm25"), chroma_dir=None)
        self.assertIs(default_agent._semantic, layer)

    def test_build_agent_passes_the_given_planner_settings_to_the_paraphraser(self):
        settings = ParaphraseSettings(max_subqueries=2)
        with planner_env(max_subqueries="5"):
            given = build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()),
                                db=Path("x.sqlite3"), bm25_dir=Path("bm25"), chroma_dir=None,
                                paraphrase_settings=settings)
            default = build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()),
                                  db=Path("x.sqlite3"), bm25_dir=Path("bm25"), chroma_dir=None)
        self.assertIs(given._paraphraser._settings, settings)
        # Without settings the paraphraser resolves them itself, as before.
        self.assertEqual(default._paraphraser._settings.max_subqueries, 5)

    def test_build_agent_rejects_unknown_default_scope(self):
        with self.assertRaises(ValueError):
            config = dataclasses.replace(experiment_config("advanced_rag"), default_scope="quarterly")
            build_agent(config, llm=CountingLlm(ScriptedLlm()), db=Path("x.sqlite3"),
                        bm25_dir=Path("bm25"), chroma_dir=None, semantic=default_layer())

    def test_build_agent_rejects_scope_the_layer_does_not_define(self):
        layer = default_layer()
        with mock.patch.object(layer, "scope_terms", return_value={"separate": ()}):
            with self.assertRaises(ValueError):
                build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()),
                            db=Path("x.sqlite3"), bm25_dir=Path("bm25"), chroma_dir=None, semantic=layer)

    def test_build_agent_uses_the_given_max_replans(self):  # plan Task 13, F1: the given object sets Q_r
        from config.settings import OrchestratorConfig
        from src.agent.adaptive import AdaptiveAgent
        from src.agent.orchestrator import Budget
        from src.agent.policy import FixedPolicy, LlmPolicy

        def built(system, orchestrator, **kwargs):
            config = dataclasses.replace(experiment_config(system), retriever_mode="none")
            return build_agent(config, llm=llm, db=Path("x.sqlite3"), bm25_dir=Path("bm25"), chroma_dir=None,
                               orchestrator=orchestrator, **kwargs)

        llm = CountingLlm(ScriptedLlm())
        for policy, system in (("python_default", "fixed_adaptive_rag"), ("llm", "dynamic_agentic_rag")):
            for replans in (0, 2):
                with self.subTest(policy=policy, max_replans=replans):
                    orchestrator = OrchestratorConfig(policy=policy, max_replans=replans, max_reasks=0)
                    agent = built(system, orchestrator)
                    self.assertIsInstance(agent, AdaptiveAgent)
                    self.assertIs(agent._orchestrator, orchestrator)
                    self.assertEqual(Budget.initial(agent._config, agent._orchestrator).replans, replans)
                    if policy == "llm":
                        self.assertIsInstance(agent._policy, LlmPolicy)
                        self.assertIs(agent._policy._llm, llm)  # decision calls go through the runner's counters
                        self.assertEqual(agent._policy._max_reasks, 0)
                    else:
                        self.assertIsInstance(agent._policy, FixedPolicy)
        counter = lambda: 0  # noqa: E731
        fixed = OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1)
        self.assertIs(built("fixed_adaptive_rag", fixed, retrieval_calls=counter)._retrieval_calls, counter)

    def test_build_agent_without_orchestrator_keeps_the_reasoning_agent(self):
        from src.agent.adaptive import AdaptiveAgent

        agent = build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()),
                            db=Path("x.sqlite3"), bm25_dir=Path("bm25"), chroma_dir=None)
        self.assertIs(type(agent), ReasoningAgent)
        self.assertNotIsInstance(agent, AdaptiveAgent)
        with self.assertRaises(ValueError):  # a retrieval counter without an orchestrator would be ignored
            build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()), db=Path("x.sqlite3"),
                        bm25_dir=Path("bm25"), chroma_dir=None, retrieval_calls=lambda: 0)
        with self.assertRaises(TypeError):
            build_agent(AgentConfig(retriever_mode="none"), llm=CountingLlm(ScriptedLlm()), db=Path("x.sqlite3"),
                        bm25_dir=Path("bm25"), chroma_dir=None, orchestrator={"policy": "llm"})

    def test_agent_package_imports_are_light(self):
        names = ["src.agent"] + [m.name for m in pkgutil.iter_modules(src.agent.__path__, "src.agent.")]
        self.assertIn("src.agent.factory", names)
        code = (
            "import importlib, sys\n"
            f"for name in {names!r}:\n    importlib.import_module(name)\n"
            "heavy = [m for m in ('streamlit', 'torch', 'chromadb', 'langchain_openai') if m in sys.modules]\n"
            "assert not heavy, heavy\n"
        )
        env_path = f"{PROJECT_ROOT}{';' if sys.platform == 'win32' else ':'}{PROJECT_ROOT / 'src'}"
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, env={**__import__("os").environ, "PYTHONPATH": env_path})
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
