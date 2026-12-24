"""Task 14: manifest version 4, the bound orchestrator config and the adaptive entry points (spec §9.1, §10.5,
§11.4 "Manifest" row, §11.9; plan P2a, P13, F1).

Offline: scripted LLMs, temporary files, no model, index, database or network. The CLI tests run
``scripts/run_experiment.py``'s ``main``; those named ``real_runner`` keep the real ``open_runner``, ``build_agent``
and ``ExperimentRunner`` and replace only the OpenAI client.
"""

import dataclasses
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from config.settings import (
    ORCHESTRATOR_POLICIES,
    OrchestratorConfig,
    load_orchestrator_config,
    recorded_orchestrator_config,
)
from src.agent.adaptive import AdaptiveAgent
from src.agent.agent import ReasoningAgent
from src.agent.factory import build_agent as real_build_agent
from src.agent.experiment import (
    ADAPTIVE_SYSTEMS,
    ALL_SYSTEMS,
    MANIFEST_VERSION,
    SYSTEMS,
    ExperimentRunner,
    experiment_config,
    manifest_id,
    open_runner,
    run_manifest,
)
from src.agent.orchestrator import Budget
from src.agent.policy import FixedPolicy, LlmPolicy, OrchestratorDecision
from src.semantic import default_layer
from src.semantic.layer import DEFAULT_METRICS_DIR, DEFAULT_SEMANTIC_DIR, SemanticLayer
from tests.agent_fixtures import ScriptedLlm
from tests.test_agent_experiment import BAD_YEAR_PLAN, PROJECT_ROOT, Q_LOOKUP, FakeRunner, _index_dirs, _load_script, bound
from tests.test_score_experiment import PLANNER, gold, money, ratio, record, score

VARIABLE = "FINAGENT_ORCHESTRATOR_MAX_REPLANS"
FIXED, DYNAMIC = "fixed_adaptive_rag", "dynamic_agentic_rag"


def block(system, **values):
    """The orchestrator config of an adaptive ``system``: the loader's defaults, then ``values``."""
    return OrchestratorConfig(**{"policy": ORCHESTRATOR_POLICIES[system], "max_replans": 1, "max_reasks": 1, **values})


@contextmanager
def orchestrator_env(value=None):
    """``FINAGENT_ORCHESTRATOR_MAX_REPLANS`` set to ``value`` (unset when None) inside the block only."""
    with mock.patch.dict(os.environ):
        os.environ.pop(VARIABLE, None)
        if value is not None:
            os.environ[VARIABLE] = value
        yield


class _TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))


# --- the manifest writer ---------------------------------------------------------------------------------------
class ManifestWriterTest(_TempDir):
    def setUp(self):
        super().setUp()
        _index_dirs(self.tmp)
        self.questions = self.tmp / "q.jsonl"
        self.questions.write_text('{"id": 1, "question": "x"}\n', encoding="utf-8")

    def manifest(self, system, git=True, **overrides):
        kwargs = dict(model="m", temperature=None, seed=None, pricing=None, questions=self.questions,
                      db=self.tmp / "db.sqlite3", bm25_dir=self.tmp / "bm25", chroma_dir=self.tmp / "chroma",
                      repo_root=PROJECT_ROOT, semantic=default_layer())
        kwargs.update(overrides)
        if git:  # the real git state (as ManifestTest does), for tests that compare the code block
            return run_manifest(system, **kwargs)
        with mock.patch("src.agent.experiment._git_state",
                        return_value={"commit": "c" * 40, "dirty": False, "untracked": False}):
            return run_manifest(system, **kwargs)

    def test_each_arm_writes_version_4_with_its_orchestrator_block(self):
        self.assertEqual(MANIFEST_VERSION, 4)
        with orchestrator_env():
            for system in ALL_SYSTEMS:
                with self.subTest(system=system):
                    manifest = self.manifest(system, git=False)
                    self.assertEqual(manifest["manifest_version"], 4)
                    self.assertIn("orchestrator", manifest)
                    expected = load_orchestrator_config(system)
                    self.assertEqual(manifest["orchestrator"], None if expected is None else expected.model_dump())
                    self.assertEqual(recorded_orchestrator_config(manifest), expected)  # the strict reader accepts it
                    self.assertEqual((manifest["system"], manifest["config"]),
                                     (system, dataclasses.asdict(experiment_config(system))))
                    json.dumps(manifest, allow_nan=False)

    def test_fixed_and_dynamic_manifests_differ_only_in_system_policy_and_id(self):  # §11.4 "Manifest" row
        with orchestrator_env():
            fixed, dynamic = self.manifest(FIXED), self.manifest(DYNAMIC)
        self.assertEqual({key for key in fixed.keys() | dynamic.keys() if fixed.get(key) != dynamic.get(key)},
                         {"system", "orchestrator"})
        self.assertEqual({key for key in fixed["orchestrator"] if fixed["orchestrator"][key] != dynamic["orchestrator"][key]},
                         {"policy"})
        self.assertEqual((fixed["orchestrator"]["policy"], dynamic["orchestrator"]["policy"]), ("python_default", "llm"))
        self.assertEqual(fixed["code"], dynamic["code"])  # the same commit
        self.assertEqual(fixed["config"], dataclasses.asdict(experiment_config("agentic_rag")))
        self.assertNotEqual(manifest_id(fixed), manifest_id(dynamic))
        with orchestrator_env("0"):  # the same holds for any shared Q_r
            fixed, dynamic = self.manifest(FIXED, git=False), self.manifest(DYNAMIC, git=False)
        self.assertEqual({key for key in fixed if fixed[key] != dynamic[key]}, {"system", "orchestrator"})
        self.assertEqual(fixed["orchestrator"]["max_replans"], 0)

    def test_manifest_id_changes_with_max_replans(self):
        with orchestrator_env():
            given = {manifest_id(self.manifest(FIXED, git=False, orchestrator=block(FIXED, max_replans=n)))
                     for n in (0, 1, 2)}
            default = manifest_id(self.manifest(FIXED, git=False))
        self.assertEqual(len(given), 3)
        self.assertIn(default, given)  # the loader's default is max_replans 1
        for value in ("0", "2"):
            with self.subTest(value=value), orchestrator_env(value):
                self.assertIn(manifest_id(self.manifest(FIXED, git=False)), given)
                self.assertNotEqual(manifest_id(self.manifest(FIXED, git=False)), default)

    def test_given_block_is_recorded_as_is(self):
        with orchestrator_env("0"):  # a given block wins over the environment
            for system in ADAPTIVE_SYSTEMS:
                with self.subTest(system=system):
                    config = block(system, max_replans=2, max_reasks=0)
                    self.assertEqual(self.manifest(system, git=False, orchestrator=config)["orchestrator"],
                                     config.model_dump())

    def test_given_block_of_other_policy_or_type_raises(self):
        cases = {FIXED: (block(DYNAMIC), block(FIXED).model_dump(), "python_default",
                         OrchestratorConfig.model_construct(policy="python_default", max_replans=True, max_reasks=1)),
                 DYNAMIC: (block(FIXED),),
                 "advanced_rag": (block(FIXED),), "agentic_rag": (block(DYNAMIC),)}
        for system, values in cases.items():
            for value in values:
                with self.subTest(system=system, value=value), \
                        mock.patch("src.agent.experiment._git_state") as git, self.assertRaises(ValueError):
                    self.manifest(system, git=True, orchestrator=value)
                git.assert_not_called()

    def test_unorchestrated_systems_ignore_the_variable_and_record_null(self):
        for value in ("1.5", "-1", "", "2"):
            with orchestrator_env(value):
                for system in SYSTEMS:
                    with self.subTest(value=value, system=system):
                        self.assertIsNone(self.manifest(system, git=False)["orchestrator"])

    def test_invalid_variable_is_refused_for_adaptive_systems(self):
        for value in ("1.5", "-1", "", "true"):
            for system in ADAPTIVE_SYSTEMS:
                with self.subTest(value=value, system=system), orchestrator_env(value), self.assertRaises(ValueError):
                    self.manifest(system, git=False)

    def test_changed_fingerprint_changes_manifest_id(self):  # an adaptive v4 manifest keeps the fingerprint in its id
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
        with orchestrator_env():
            first = self.manifest(FIXED, git=False, semantic=original)
            second = self.manifest(FIXED, git=False, semantic=changed)
        self.assertEqual(first["orchestrator"], second["orchestrator"])
        self.assertNotEqual(manifest_id(first), manifest_id(second))


# --- the runner binding ----------------------------------------------------------------------------------------
class _Built:
    """A ``build`` stand-in that keeps its keyword arguments and returns a placeholder agent."""

    def __init__(self):
        self.kwargs = None

    def __call__(self, config, **kwargs):
        self.kwargs = dict(kwargs, config=config)
        return mock.Mock(name="agent")


class RunnerBindingTest(unittest.TestCase):
    def open(self, system, build=None, **kwargs):
        kwargs.setdefault("llm", ScriptedLlm())
        return open_runner(system, db=Path("missing.sqlite3"), bm25_dir=Path("missing-bm25"),
                           chroma_dir=Path("missing-chroma"), model="test-model", build=build,
                           semantic=default_layer(), **kwargs)

    def adaptive_manifest(self, system, **values):
        return bound(system=system, orchestrator=block(system, **values).model_dump())

    def test_bound_runner_uses_the_recorded_block_not_the_environment(self):
        for system in ADAPTIVE_SYSTEMS:
            manifest = self.adaptive_manifest(system, max_replans=2)
            for env in ("0", None, "1.5"):  # the environment is never read for a bound runner
                with self.subTest(system=system, env=env), orchestrator_env(env):
                    built = _Built()
                    runner = self.open(system, build=built, manifest=manifest, manifest_id=manifest_id(manifest))
                    self.assertEqual(built.kwargs["orchestrator"].model_dump(), manifest["orchestrator"])
                    self.assertIs(runner.orchestrator, built.kwargs["orchestrator"])  # one object
                    self.assertEqual(runner.orchestrator.max_replans, 2)
                    self.assertEqual(runner.manifest_id, manifest_id(manifest))
                    self.assertEqual((runner.system, runner.config), (system, experiment_config(system)))

    def test_bound_runner_builds_the_policy_and_budget_it_records(self):  # the real build_agent
        for system, policy in ((FIXED, FixedPolicy), (DYNAMIC, LlmPolicy)):
            for replans in (0, 2):
                with self.subTest(system=system, max_replans=replans), orchestrator_env("1"):
                    manifest = self.adaptive_manifest(system, max_replans=replans, max_reasks=0)
                    runner = self.open(system, manifest=manifest)
                    agent = runner._agent
                    self.assertIsInstance(agent, AdaptiveAgent)
                    self.assertIs(agent._orchestrator, runner.orchestrator)
                    self.assertEqual(agent._orchestrator.model_dump(), manifest["orchestrator"])
                    self.assertIsInstance(agent._policy, policy)
                    self.assertEqual(Budget.initial(agent._config, agent._orchestrator).replans, replans)
                    if policy is LlmPolicy:
                        self.assertEqual(agent._policy._max_reasks, 0)
        for system in SYSTEMS:
            with self.subTest(system=system):
                runner = self.open(system, manifest=bound(system=system))
                self.assertIs(type(runner._agent), ReasoningAgent)
                self.assertIsNone(runner.orchestrator)

    def test_given_equal_block_is_the_bound_object(self):  # run_experiment.py passes the object it recorded
        config = block(FIXED, max_replans=2)
        manifest = bound(system=FIXED, orchestrator=config.model_dump())
        built = _Built()
        runner = self.open(FIXED, build=built, manifest=manifest, orchestrator=config)
        self.assertIs(runner.orchestrator, config)
        self.assertIs(built.kwargs["orchestrator"], config)

    def test_bound_runner_with_a_different_given_block_raises(self):
        manifest = self.adaptive_manifest(FIXED, max_replans=2)
        for given in (block(FIXED, max_replans=0), block(FIXED, max_replans=2, max_reasks=0), block(DYNAMIC, max_replans=2),
                      block(FIXED, max_replans=2).model_dump(),
                      OrchestratorConfig.model_construct(policy="python_default", max_replans=2.0, max_reasks=1)):
            with self.subTest(given=given), mock.patch("src.agent.llm.openai_llm") as client:
                build = mock.Mock()
                with self.assertRaises(ValueError) as caught:
                    self.open(FIXED, build=build, manifest=manifest, orchestrator=given, llm=None)
                self.assertIn("orchestrator", str(caught.exception))
                build.assert_not_called()
                client.assert_not_called()

    def test_runner_bound_to_other_block_raises(self):  # a recorded block is not this runner's
        cases = [(DYNAMIC, self.adaptive_manifest(FIXED)), (FIXED, self.adaptive_manifest(DYNAMIC)),
                 ("agentic_rag", self.adaptive_manifest(FIXED)), (FIXED, bound(system="agentic_rag")),
                 ("advanced_rag", bound(system="advanced_rag", orchestrator=block(FIXED).model_dump()))]
        for system, manifest in cases:
            with self.subTest(system=system, recorded=manifest["system"]):
                build = mock.Mock()
                with self.assertRaises(ValueError):
                    self.open(system, build=build, manifest=manifest)
                build.assert_not_called()

    def test_binding_with_schema_invalid_block_raises_before_equality(self):
        good = block(FIXED).model_dump()
        bad = {"missing field": {"policy": "python_default", "max_replans": 1},
               "extra field": dict(good, extra=1), "boolean": dict(good, max_replans=True),
               "float": dict(good, max_replans=1.0), "negative": dict(good, max_replans=-1),
               "reasks 2": dict(good, max_reasks=2), "swapped policy": dict(good, policy="llm"),
               "not a mapping": "python_default", "null": None}
        for name, value in bad.items():
            # model "other" would fail the equality checks; the orchestrator check must come first
            manifest = bound(system=FIXED, model="other", orchestrator=value)
            with self.subTest(name), self.assertRaises(ValueError) as caught:
                self.open(FIXED, build=mock.Mock(), manifest=manifest)
            self.assertIn("orchestrator", str(caught.exception))
            self.assertNotIn("model", str(caught.exception))
        for value in ({}, False, good):  # unorchestrated manifests must record exactly null
            manifest = bound(system="advanced_rag", model="other", orchestrator=value)
            with self.subTest(advanced=value), self.assertRaises(ValueError) as caught:
                self.open("advanced_rag", build=mock.Mock(), manifest=manifest)
            self.assertIn("orchestrator", str(caught.exception))
            self.assertNotIn("model", str(caught.exception))

    def test_v4_manifest_without_orchestrator_key_cannot_bind(self):
        for system in ALL_SYSTEMS:
            manifest = {key: value for key, value in bound(system=system).items() if key != "orchestrator"}
            with self.subTest(system=system), self.assertRaises(ValueError) as caught:
                self.open(system, build=mock.Mock(), manifest=manifest)
            self.assertIn("orchestrator", str(caught.exception))

    def test_v3_manifest_cannot_bind_any_runner(self):
        for system in ALL_SYSTEMS:
            manifest = dict(bound(system=system), manifest_version=3)
            with self.subTest(system=system), self.assertRaises(ValueError) as caught:
                self.open(system, build=mock.Mock(), manifest=manifest)
            self.assertIn("version", str(caught.exception))

    def test_standalone_runner_resolves_the_environment_once(self):
        for system in ADAPTIVE_SYSTEMS:
            with self.subTest(system=system), orchestrator_env("2"):
                built = _Built()
                runner = self.open(system, build=built)
                self.assertEqual(runner.orchestrator, load_orchestrator_config(system))
                self.assertEqual(runner.orchestrator.max_replans, 2)
                self.assertIs(built.kwargs["orchestrator"], runner.orchestrator)
                given = block(system, max_replans=0)
                built = _Built()
                self.assertIs(self.open(system, build=built, orchestrator=given).orchestrator, given)
                self.assertIs(built.kwargs["orchestrator"], given)
        for system in SYSTEMS:  # their build gets neither keyword (the existing fakes accept neither)
            with self.subTest(system=system), orchestrator_env("1.5"):
                built = _Built()
                runner = self.open(system, build=built)
                self.assertIsNone(runner.orchestrator)
                self.assertNotIn("orchestrator", built.kwargs)
                self.assertNotIn("retrieval_calls", built.kwargs)

    def test_standalone_runner_refuses_a_wrong_given_block(self):
        for system, given in ((FIXED, block(DYNAMIC)), (DYNAMIC, block(FIXED)), (FIXED, block(FIXED).model_dump()),
                              ("advanced_rag", block(FIXED)), ("agentic_rag", block(DYNAMIC))):
            with self.subTest(system=system, given=given), mock.patch("src.agent.llm.openai_llm") as client:
                build = mock.Mock()
                with self.assertRaises(ValueError):
                    self.open(system, build=build, orchestrator=given, llm=None)
                build.assert_not_called()
                client.assert_not_called()
        with orchestrator_env("1.5"), self.assertRaises(ValueError):  # invalid variable, standalone adaptive runner
            self.open(FIXED, build=mock.Mock())

    def test_retrieval_calls_reads_the_runner_counter(self):  # plan P13
        built = _Built()
        runner = self.open(DYNAMIC, build=built, manifest=self.adaptive_manifest(DYNAMIC))
        counter = built.kwargs["retrieval_calls"]
        self.assertIs(built.kwargs["retriever_wrapper"], runner._retrieval)
        self.assertEqual(counter(), 0)
        runner._retrieval.calls += 3
        self.assertEqual(counter(), 3)


# --- run_experiment.py ----------------------------------------------------------------------------------------
class RunExperimentV4Test(_TempDir):
    def setUp(self):
        super().setUp()
        self.script = _load_script()
        _index_dirs(self.tmp)
        self.questions = self.tmp / "q.jsonl"
        self.questions.write_text(json.dumps({"id": 1, "question": Q_LOOKUP}, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
        self.stderr = ""

    def out(self, name="out.jsonl"):
        return self.tmp / name

    def argv(self, system, out, *extra):
        return ["--system", system, "--questions", str(self.questions), "--out", str(out),
                "--db", str(self.tmp / "db.sqlite3"), "--bm25-dir", str(self.tmp / "bm25"),
                "--chroma-dir", str(self.tmp / "chroma"), *extra]

    def main(self, system, out, *extra, env=None, real_runner=False, llm=None):
        """``main`` with a FakeRunner (or, with ``real_runner``, the real open_runner over the scripted ``llm``).
        Returns ``(exit code, FakeRunner or None, open_runner spy, run_manifest spy)``."""
        fake, stderr = FakeRunner(), io.StringIO()
        real_open = self.script.open_runner
        opened = []

        def open_real(*args, **kwargs):
            opened.append(real_open(*args, **kwargs))
            return opened[-1]

        with orchestrator_env(env), \
                mock.patch.object(self.script, "open_runner", side_effect=open_real if real_runner else fake.open) as opener, \
                mock.patch.object(self.script, "run_manifest", wraps=self.script.run_manifest) as writer, \
                mock.patch.object(self.script, "clean_tree_problems", return_value=[]), \
                mock.patch("src.agent.experiment._git_state",
                           return_value={"commit": "c" * 40, "dirty": False, "untracked": False}), \
                mock.patch("src.agent.llm.openai_llm", return_value=llm) as client, \
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), \
                redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            try:
                code = self.script.main(self.argv(system, out, *extra))
            except SystemExit as exit_:
                code = exit_.code
            finally:
                self.stderr = stderr.getvalue()
        self.opened, self.client = opened, client
        return code, (None if real_runner else fake), opener, writer

    def sidecar(self, out):
        return json.loads(out.with_name(out.name + ".manifest.json").read_text(encoding="utf-8"))

    def lines(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_every_system_is_a_cli_choice_and_nothing_else(self):
        for system in ALL_SYSTEMS:
            with self.subTest(system=system):
                out = self.out(f"{system}.jsonl")
                code, _, opener, _ = self.main(system, out)
                self.assertEqual(code, 0, self.stderr)
                self.assertEqual(opener.call_args.args, (system,))
                self.assertEqual(self.sidecar(out)["system"], system)
        for system in ("naive_rag", "Fixed_Adaptive_Rag", ""):
            with self.subTest(system=system):
                code, _, opener, _ = self.main(system, self.out("bad.jsonl"))
                self.assertEqual(code, 2)
                self.assertIn("--system", self.stderr)
                opener.assert_not_called()
                self.assertFalse(self.out("bad.jsonl").exists())

    def test_non_default_max_replans_propagate_end_to_end(self):  # F1: one resolved object, CLI to runner
        for system in ADAPTIVE_SYSTEMS:
            for value in (0, 2):
                with self.subTest(system=system, max_replans=value):
                    out = self.out(f"{system}-{value}.jsonl")
                    code, _, opener, writer = self.main(system, out, env=str(value))
                    self.assertEqual(code, 0, self.stderr)
                    recorded = self.sidecar(out)
                    self.assertEqual(recorded["orchestrator"], block(system, max_replans=value).model_dump())
                    given = opener.call_args.kwargs["orchestrator"]
                    self.assertIsInstance(given, OrchestratorConfig)
                    self.assertEqual(given.max_replans, value)
                    self.assertIs(writer.call_args.kwargs["orchestrator"], given)  # the same object both ways
                    self.assertEqual(opener.call_args.kwargs["manifest"], recorded)
                    self.assertEqual(opener.call_args.kwargs["manifest_id"], manifest_id(recorded))

    def test_unorchestrated_systems_ignore_the_variable_and_record_null(self):
        for system in SYSTEMS:
            for env in ("1.5", "-1", None):
                with self.subTest(system=system, env=env):
                    out = self.out(f"{system}-{env}.jsonl")
                    code, _, opener, writer = self.main(system, out, env=env)
                    self.assertEqual(code, 0, self.stderr)
                    self.assertIsNone(self.sidecar(out)["orchestrator"])
                    self.assertIsNone(opener.call_args.kwargs["orchestrator"])
                    self.assertIsNone(writer.call_args.kwargs["orchestrator"])

    def test_invalid_variable_is_a_parser_error(self):
        for system in ADAPTIVE_SYSTEMS:
            for env in ("1.5", "-1", "", "x"):
                with self.subTest(system=system, env=env):
                    out = self.out("bad.jsonl")
                    code, _, opener, writer = self.main(system, out, env=env)
                    self.assertEqual(code, 2)
                    self.assertIn("FINAGENT_ORCHESTRATOR_", self.stderr)
                    if env == "1.5":
                        self.assertIn(VARIABLE, self.stderr)
                    opener.assert_not_called()
                    writer.assert_not_called()
                    self.assertEqual(sorted(p.name for p in self.tmp.iterdir() if p.name.startswith("bad")), [])

    def test_resume_with_a_changed_max_replans_is_refused(self):
        out = self.out()
        self.questions.write_text(json.dumps({"id": 1, "question": "Câu một?"}) + "\n"
                                  + json.dumps({"id": 2, "question": "Câu hai?"}) + "\n", encoding="utf-8")
        code, fake, _, _ = self.main(FIXED, out, "--limit", "1", env="1")
        self.assertEqual((code, len(fake.calls)), (0, 1))
        before = {path.name: path.read_bytes() for path in self.tmp.iterdir() if path.name.startswith("out.jsonl")}
        for env in ("0", "2"):
            with self.subTest(env=env):
                code, fake, opener, _ = self.main(FIXED, out, "--resume", env=env)
                self.assertEqual(code, 2)
                self.assertIn("orchestrator", self.stderr)
                self.assertNotIn("config", self.stderr)
                opener.assert_not_called()
                self.assertEqual(fake.calls, [])
                self.assertEqual({p.name: p.read_bytes() for p in self.tmp.iterdir() if p.name.startswith("out.jsonl")},
                                 before)
        code, fake, opener, _ = self.main(FIXED, out, "--resume", env="1")  # the same block continues the run
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual([call[0] for call in fake.calls], [2])
        self.assertEqual(opener.call_args.kwargs["orchestrator"].max_replans, 1)

    def test_resume_with_another_arm_is_refused(self):
        out = self.out()
        self.assertEqual(self.main(FIXED, out)[0], 0)
        code, fake, opener, _ = self.main(DYNAMIC, out, "--resume")
        self.assertEqual(code, 2)
        for text in ("orchestrator", "system"):
            self.assertIn(text, self.stderr)
        opener.assert_not_called()

    def test_resuming_a_v3_run_is_refused(self):
        for system in ALL_SYSTEMS:
            with self.subTest(system=system):
                out = self.out(f"{system}.jsonl")
                self.assertEqual(self.main(system, out)[0], 0)
                sidecar = out.with_name(out.name + ".manifest.json")
                saved = {key: value for key, value in self.sidecar(out).items() if key != "orchestrator"}
                saved["manifest_version"] = 3
                sidecar.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                before = (out.read_bytes(), sidecar.read_bytes())
                code, fake, opener, _ = self.main(system, out, "--resume")
                self.assertEqual(code, 2)
                self.assertIn("manifest version 3", self.stderr)
                opener.assert_not_called()
                self.assertEqual((out.read_bytes(), sidecar.read_bytes()), before)

    # --- the real open_runner, build_agent and ExperimentRunner ------------------------------------------------
    def test_real_runner_executes_each_adaptive_arm_with_the_recorded_block(self):
        replies = {FIXED: (BAD_YEAR_PLAN, BAD_YEAR_PLAN),  # F0: the Python default repairs once, then refuses
                   DYNAMIC: (BAD_YEAR_PLAN, OrchestratorDecision(action="refuse"))}  # F0: the LLM decides
        stages = {FIXED: {"QueryPlan": 2}, DYNAMIC: {"OrchestratorDecision": 1, "QueryPlan": 1}}
        for system in ADAPTIVE_SYSTEMS:
            with self.subTest(system=system), mock.patch("src.agent.factory.build_agent",
                                                         wraps=real_build_agent) as build:
                out = self.out(f"{system}.jsonl")
                code, _, opener, writer = self.main(system, out, env="2", real_runner=True,
                                                    llm=ScriptedLlm(*replies[system]))
                self.assertEqual(code, 0, self.stderr)
                manifest = self.sidecar(out)
                self.assertEqual((manifest["manifest_version"], manifest["system"]), (4, system))
                self.assertEqual(manifest["orchestrator"], block(system, max_replans=2).model_dump())
                runner = self.opened[0]
                config = writer.call_args.kwargs["orchestrator"]
                self.assertIs(runner.orchestrator, config)  # the object the manifest was written from
                self.assertIs(build.call_args.kwargs["orchestrator"], config)
                agent = runner._agent
                self.assertIsInstance(agent, AdaptiveAgent)
                self.assertIs(agent._orchestrator, config)
                self.assertIsInstance(agent._policy, FixedPolicy if system == FIXED else LlmPolicy)
                self.assertEqual(Budget.initial(agent._config, agent._orchestrator).replans, 2)
                (rec,) = self.lines(out)
                self.assertEqual((rec["status"], rec["reason"], rec["system"]), ("refused", "plan_invalid", system))
                self.assertEqual(rec["manifest_id"], manifest_id(manifest))
                self.assertEqual(rec["orchestrator"], manifest["orchestrator"])
                self.assertEqual(rec["config"], manifest["config"])
                self.assertEqual(rec["telemetry"]["llm_calls_by_stage"], stages[system])
                self.assertEqual(rec["telemetry"]["locator_calls"], 0)
                decision = rec["orchestration"]["decisions"][0]
                self.assertEqual((decision["fork"], decision["decider"]),
                                 ("F0", "python_default" if system == FIXED else "llm"))
                rows = self.lines(out.with_name(out.name + ".calls.jsonl"))
                self.assertEqual(len(rows), rec["telemetry"]["llm_calls"])
                self.client.assert_called_once()
                self.assertEqual((self.client.call_args.kwargs["temperature"], self.client.call_args.kwargs["seed"]),
                                 (None, None))

    def test_real_runner_keeps_advanced_and_legacy_unorchestrated(self):
        for system in SYSTEMS:
            replies = (BAD_YEAR_PLAN,) if system == "advanced_rag" else (BAD_YEAR_PLAN, BAD_YEAR_PLAN)
            with self.subTest(system=system), mock.patch("src.agent.factory.build_agent",
                                                         wraps=real_build_agent) as build:
                out = self.out(f"{system}.jsonl")
                code, _, _, _ = self.main(system, out, env="1.5", real_runner=True, llm=ScriptedLlm(*replies))
                self.assertEqual(code, 0, self.stderr)
                self.assertIsNone(self.sidecar(out)["orchestrator"])
                self.assertNotIn("orchestrator", build.call_args.kwargs)
                self.assertNotIn("retrieval_calls", build.call_args.kwargs)
                self.assertIs(type(self.opened[0]._agent), ReasoningAgent)
                (rec,) = self.lines(out)
                self.assertEqual((rec["status"], rec["reason"]), ("refused", "plan_invalid"))
                for key in ("orchestrator", "orchestration"):
                    self.assertNotIn(key, rec)
                self.assertNotIn("locator_calls", rec["telemetry"])

    def test_real_runner_artifacts_are_accepted_by_the_scorer(self):  # runner, manifest and scorer agree
        gold_file = self.tmp / "gold.jsonl"
        gold_file.write_text(json.dumps(gold(1, question=Q_LOOKUP), ensure_ascii=False) + "\n", encoding="utf-8")
        replies = {FIXED: (BAD_YEAR_PLAN, BAD_YEAR_PLAN), DYNAMIC: (BAD_YEAR_PLAN, OrchestratorDecision(action="refuse")),
                   "advanced_rag": (BAD_YEAR_PLAN,)}
        runs = {}
        for system, llm_replies in replies.items():
            runs[system] = self.out(f"{system}.jsonl")
            code, _, _, _ = self.main(system, runs[system], real_runner=True, llm=ScriptedLlm(*llm_replies))
            self.assertEqual(code, 0, self.stderr)
        for a, b in ((FIXED, DYNAMIC), ("advanced_rag", DYNAMIC), ("advanced_rag", FIXED)):
            with self.subTest(pair=(a, b)), redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(score.main(["--gold", str(gold_file), "--run", str(runs[a]), "--run", str(runs[b])]), 0)
            self.assertIn(f"## Paired comparison: {a} vs {b} (exploratory)", printed.getvalue())


# --- the scorer ------------------------------------------------------------------------------------------------
class ScorerV4Test(_TempDir):
    def setUp(self):
        super().setUp()
        self.gold = self.tmp / "gold.jsonl"
        self.gold.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (
            gold(1), gold(2, value="21.34", unit="%", comparison={"mode": "math_isclose", "relative_tolerance": "1e-9",
                                                                    "absolute_tolerance": "1e-8"}))),
            encoding="utf-8")

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = score.main([str(a) for a in argv])
            except SystemExit as exit_:
                code = exit_.code
        return code, out.getvalue(), err.getvalue()

    def run_file(self, name, system, *, orchestrator=..., record_orchestrator=..., version=4, official=True,
                 planner=PLANNER, drop=(), manifest_system=..., bind=True, **values):
        """A two-record run of ``system`` and its manifest sidecar. ``orchestrator``: the manifest's block (default:
        the system's own, ``values`` applied); ``record_orchestrator``: the records' field (default: the block for
        adaptive systems, absent otherwise); ``drop``: manifest keys left out. Records of adaptive systems also carry
        the P7 ``orchestration`` mapping the runner writes (no retrieval call, so an initial boundary of 0)."""
        config = dataclasses.asdict(experiment_config(system))
        if orchestrator is ...:
            orchestrator = block(system, **values).model_dump() if system in ADAPTIVE_SYSTEMS else None
        rows = [record(1, answer=money(208253201298), system=system, config=config, fingerprint="f" * 64),
                record(2, answer=ratio("0.2134"), system=system, config=config, fingerprint="f" * 64)]
        if record_orchestrator is ...:
            record_orchestrator = orchestrator if system in ADAPTIVE_SYSTEMS else ...
        for row in rows:
            if record_orchestrator is not ...:
                row["orchestrator"] = record_orchestrator
            if system in ADAPTIVE_SYSTEMS:
                row["orchestration"] = {"decisions": [], "plans": [{"version": 0, "status": "active", "reason": None,
                                                                    "fingerprint": "0" * 64,
                                                                    "execution_equivalent": None}],
                                        "used": {"plan_repairs": 0, "replans": 0, "solves": 1, "gathers": 0},
                                        "reasks": 0, "initial_retrieval_calls": 0}
        manifest = {"manifest_version": version, "system": system if manifest_system is ... else manifest_system,
                    "config": config, "llm": {"provider": "openai", "model": "test-model"},
                    "code": {"commit": "c" * 40, "dirty": False, "untracked": False, "official": official},
                    "semantic": {"fingerprint": "f" * 64, "version": 1, "vocabulary_chars": 1},
                    "paraphrase": planner, "orchestrator": orchestrator}
        for key in drop:
            manifest.pop(key, None)
        if manifest_system is None:
            manifest.pop("system")
        for row in rows:
            row["manifest_id"] = manifest_id(manifest) if bind else "another-run"
        path = self.tmp / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        path.with_name(path.name + ".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def assert_refused(self, *runs, texts=()):
        code, out, _ = self.main("--gold", self.gold, *[arg for run in runs for arg in ("--run", run)])
        self.assertIsInstance(code, str)  # a SystemExit message, never a score
        for text in texts:
            self.assertIn(text, code)
        self.assertEqual(out, "")
        return code

    def test_each_arm_v4_run_with_valid_block_is_accepted(self):
        for system in ALL_SYSTEMS:
            with self.subTest(system=system):
                run = self.run_file(f"{system}.jsonl", system)
                code, out, err = self.main("--gold", self.gold, "--run", run)
                self.assertEqual(code, 0, err)
                self.assertIn("| Answer accuracy | 100.0% |", out)
                self.assertIn("manifest_version=4", out)
                _, _, identity = score.load_run(run, score.load_gold(self.gold))
                self.assertEqual(identity.manifest_version, 4)
                expected = load_orchestrator_config(system)
                self.assertEqual(identity.orchestrator, None if expected is None else block(system).model_dump())

    def test_advanced_v4_null_block_and_records_without_field_accepted(self):
        run = self.run_file("adv.jsonl", "advanced_rag")
        self.assertNotIn("orchestrator", json.loads(run.read_text(encoding="utf-8").splitlines()[0]))
        code, _, err = self.main("--gold", self.gold, "--run", run)
        self.assertEqual(code, 0, err)
        run = self.run_file("adv-null.jsonl", "advanced_rag", record_orchestrator=None)  # an explicit null too
        self.assertEqual(self.main("--gold", self.gold, "--run", run)[0], 0)

    def test_v4_manifest_without_orchestrator_key_is_refused(self):
        for system in ALL_SYSTEMS:
            with self.subTest(system=system):
                self.assert_refused(self.run_file(f"{system}.jsonl", system, drop=("orchestrator",)),
                                    texts=("orchestrator", f"{system}.jsonl.manifest.json"))

    def test_v4_record_contradicting_its_manifest_block_is_refused(self):
        cases = {"other q_r": dict(record_orchestrator=block(FIXED, max_replans=2).model_dump()),
                 "missing field": dict(record_orchestrator=...), "null": dict(record_orchestrator=None),
                 "other policy": dict(record_orchestrator=block(DYNAMIC).model_dump()),
                 "boolean": dict(record_orchestrator=dict(block(FIXED).model_dump(), max_replans=True))}
        for name, kwargs in cases.items():
            with self.subTest(name):
                run = self.run_file("fixed.jsonl", FIXED, **kwargs)
                if kwargs["record_orchestrator"] is ...:  # adaptive records always carry the block
                    rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
                    for row in rows:
                        row.pop("orchestrator", None)
                    run.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                self.assert_refused(run, texts=("orchestrator", "contradicts its manifest"))
        run = self.run_file("adv.jsonl", "advanced_rag", record_orchestrator=block(FIXED).model_dump())
        self.assert_refused(run, texts=("orchestrator", "contradicts its manifest"))

    def test_versions_5_string_4_and_true_are_unsupported(self):
        for version in (5, "4", True):
            with self.subTest(version=version):
                self.assert_refused(self.run_file("r.jsonl", FIXED, version=version),
                                    texts=("unsupported manifest version",))

    def test_present_sidecar_with_null_or_float_version_is_refused(self):
        for version, drop in ((None, ()), (4.0, ()), (4, ("manifest_version",))):
            with self.subTest(version=version, drop=drop):
                self.assert_refused(self.run_file("r.jsonl", FIXED, version=version, drop=drop),
                                    texts=("unsupported manifest version",))

    def test_two_unmanifested_runs_compare_exploratory_without_type_error(self):
        config = dataclasses.asdict(experiment_config("advanced_rag"))
        a, b = self.tmp / "a.jsonl", self.tmp / "b.jsonl"
        for path, system in ((a, "advanced_rag"), (b, DYNAMIC)):
            rows = [record(1, answer=money(208253201298), system=system, config=config, manifest=path.stem),
                    record(2, answer=ratio("0.2134"), system=system, config=config, manifest=path.stem)]
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertEqual(code, 0, err)
        self.assertIn("(exploratory)", out)

    def test_v3_with_v4_is_refused(self):
        a = self.run_file("adv.jsonl", "advanced_rag", version=3)
        b = self.run_file("dyn.jsonl", DYNAMIC)
        self.assert_refused(a, b, texts=("manifest versions differ", "adv.jsonl: 3", "dyn.jsonl: 4"))

    def test_two_v4_runs_with_different_planner_settings_refused(self):
        a = self.run_file("adv.jsonl", "advanced_rag")
        b = self.run_file("dyn.jsonl", DYNAMIC, planner=dict(PLANNER, max_subqueries=1))
        self.assert_refused(a, b, texts=("planner settings differ", "max_subqueries"))

    def test_two_official_v4_runs_with_equal_planner_compared(self):
        for a_system, b_system in (("advanced_rag", DYNAMIC), (FIXED, DYNAMIC), ("advanced_rag", FIXED)):
            with self.subTest(pair=(a_system, b_system)):
                a = self.run_file("a.jsonl", a_system)
                b = self.run_file("b.jsonl", b_system)
                code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
                self.assertEqual(code, 0, err)
                self.assertIn(f"## Paired comparison: {a_system} vs {b_system} (official)", out)
        a, b = self.run_file("a.jsonl", FIXED), self.run_file("b.jsonl", DYNAMIC, official=False)
        code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
        self.assertEqual(code, 0, err)
        self.assertIn("(exploratory)", out)

    def test_fixed_dynamic_blocks_differing_in_q_r_refused(self):
        for values in ({"max_replans": 2}, {"max_replans": 0}, {"max_reasks": 0}):
            with self.subTest(values=values):
                a = self.run_file("fixed.jsonl", FIXED)
                b = self.run_file("dyn.jsonl", DYNAMIC, **values)
                self.assert_refused(a, b, texts=("orchestrator", "fixed.jsonl", "dyn.jsonl"))
        a, b = self.run_file("r1.jsonl", FIXED), self.run_file("r2.jsonl", FIXED, max_replans=2)  # repeated runs too
        self.assert_refused(a, b, texts=("orchestrator",))

    def test_scorer_refuses_fixed_dynamic_pair_with_max_replans_0_and_2(self):
        a = self.run_file("fixed.jsonl", FIXED, max_replans=0)
        b = self.run_file("dyn.jsonl", DYNAMIC, max_replans=2)
        self.assert_refused(a, b, texts=("orchestrator", "max_replans"))

    def test_fixed_dynamic_blocks_differing_only_in_policy_compared(self):
        for values in ({}, {"max_replans": 0}, {"max_replans": 2, "max_reasks": 0}):
            with self.subTest(values=values):
                a = self.run_file("fixed.jsonl", FIXED, **values)
                b = self.run_file("dyn.jsonl", DYNAMIC, **values)
                code, out, err = self.main("--gold", self.gold, "--run", a, "--run", b)
                self.assertEqual(code, 0, err)
                self.assertIn(f"## Paired comparison: {FIXED} vs {DYNAMIC} (official)", out)

    def test_unorchestrated_v4_block_missing_empty_false_or_mapping_refused(self):
        for system in SYSTEMS:
            for value in ({}, False, block(FIXED).model_dump(), 0, ""):
                with self.subTest(system=system, value=value):
                    self.assert_refused(self.run_file("r.jsonl", system, orchestrator=value, record_orchestrator=...),
                                        texts=("orchestrator",))
            with self.subTest(system=system, value="missing"):
                self.assert_refused(self.run_file("r.jsonl", system, drop=("orchestrator",)), texts=("orchestrator",))

    def test_adaptive_block_schema_errors_refused_before_equality(self):
        good = block(FIXED).model_dump()
        bad = {"missing": {"policy": "python_default", "max_replans": 1}, "extra": dict(good, extra=1),
               "boolean": dict(good, max_replans=True), "float": dict(good, max_replans=1.0),
               "negative": dict(good, max_replans=-1), "reasks 2": dict(good, max_reasks=2),
               "string": dict(good, max_replans="1"), "null": None, "list": [good]}
        for name, value in bad.items():
            with self.subTest(name):
                # unbound records (another manifest id) would fail the id check; the schema check must come first
                run = self.run_file("r.jsonl", FIXED, orchestrator=value, record_orchestrator=value, bind=False)
                code = self.assert_refused(run, texts=("orchestrator",))
                self.assertNotIn("manifest id", code)

    def test_swapped_policy_refused(self):
        for system, other in ((FIXED, DYNAMIC), (DYNAMIC, FIXED)):
            with self.subTest(system=system):
                swapped = block(other).model_dump()
                self.assert_refused(self.run_file("r.jsonl", system, orchestrator=swapped, record_orchestrator=swapped),
                                    texts=("policy",))
        unknown = dict(block(FIXED).model_dump(), policy="random")
        self.assert_refused(self.run_file("r.jsonl", FIXED, orchestrator=unknown, record_orchestrator=unknown),
                            texts=("orchestrator",))

    def test_missing_or_unknown_system_refused(self):
        for manifest_system in (None, "naive_rag", "", 1):
            with self.subTest(manifest_system=manifest_system):
                self.assert_refused(self.run_file("r.jsonl", FIXED, manifest_system=manifest_system),
                                    texts=("system",))

    def test_v3_manifest_with_orchestrator_key_scored_as_today(self):
        for value in ("junk", {}, None, block(FIXED).model_dump()):
            with self.subTest(value=value):
                run = self.run_file("r.jsonl", "advanced_rag", version=3, orchestrator=value, record_orchestrator=...)
                code, out, err = self.main("--gold", self.gold, "--run", run)
                self.assertEqual(code, 0, err)
                self.assertIn("manifest_version=3", out)
                _, _, identity = score.load_run(run, score.load_gold(self.gold))
                self.assertIsNone(identity.orchestrator)


if __name__ == "__main__":
    unittest.main()
