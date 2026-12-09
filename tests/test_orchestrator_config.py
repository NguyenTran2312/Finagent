"""Task 9: the orchestrator configuration, the four systems, the adaptive presets and the new refusal codes.

Spec §9.1 (arms), §10.5 (the manifest-v4 ``orchestrator`` block) and §11.7 (the two adaptive arms differ only in
their policy). Nothing here builds an agent, reads a manifest file or calls a model.
"""

import dataclasses
import os
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from config.settings import (
    ORCHESTRATOR_POLICIES,
    UNORCHESTRATED_SYSTEMS,
    OrchestratorConfig,
    ParaphraseSettings,
    load_orchestrator_config,
    recorded_orchestrator_config,
)
from src.agent.answer import refusal_text
from src.agent.experiment import (
    ADAPTIVE_FIELDS,
    ADAPTIVE_SYSTEMS,
    ALL_SYSTEMS,
    MANIFEST_VERSION,
    SYSTEMS,
    experiment_config,
    manifest_id,
    open_runner,
    run_manifest,
    shared_fields,
)

VARIABLE = "FINAGENT_ORCHESTRATOR_MAX_REPLANS"
MISSING = object()
GOOD = {"policy": "python_default", "max_replans": 1, "max_reasks": 1}


def manifest(system, orchestrator=MISSING):
    value = {"manifest_version": 4, "system": system}
    if orchestrator is not MISSING:
        value["orchestrator"] = orchestrator
    return value


def drop(field):
    return {k: v for k, v in GOOD.items() if k != field}


def extra(**fields):
    return {**GOOD, **fields}


class _IsolatedEnvironment(unittest.TestCase):
    """Every test starts without any FINAGENT_ORCHESTRATOR_* variable; the environment is restored after it."""

    def setUp(self):
        kept = {k: v for k, v in os.environ.items() if not k.startswith("FINAGENT_ORCHESTRATOR_")}
        patcher = mock.patch.dict(os.environ, kept, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)


class OrchestratorConfigModelTest(unittest.TestCase):
    def test_model_has_no_defaults(self):
        with self.assertRaises(ValidationError):
            OrchestratorConfig()
        for field in GOOD:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                OrchestratorConfig(**drop(field))

    def test_model_is_frozen_and_closed(self):
        config = OrchestratorConfig(**GOOD)
        with self.assertRaises(ValidationError):
            config.max_replans = 2
        self.assertEqual(config.max_replans, 1)
        with self.assertRaises(ValidationError):
            OrchestratorConfig(**extra(max_gather_rounds=2))

    def test_quota_bounds_and_zero_quotas(self):
        for max_replans in (0, 1, 2, 7):
            with self.subTest(max_replans=max_replans):
                self.assertEqual(OrchestratorConfig(**extra(max_replans=max_replans)).max_replans, max_replans)
        for max_reasks in (0, 1):
            with self.subTest(max_reasks=max_reasks):
                self.assertEqual(OrchestratorConfig(**extra(max_reasks=max_reasks)).max_reasks, max_reasks)
        for bad in ({"max_replans": -1}, {"max_reasks": -1}, {"max_reasks": 2},
                    {"max_replans": True}, {"max_reasks": False}, {"max_replans": 1.0}, {"max_replans": "1"},
                    {"max_reasks": None}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                OrchestratorConfig(**extra(**bad))

    def test_policy_values(self):
        for policy in ("python_default", "llm"):
            self.assertEqual(OrchestratorConfig(**extra(policy=policy)).policy, policy)
        for bad in ("LLM", "python", "", None, 1):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                OrchestratorConfig(**extra(policy=bad))


class RecordedOrchestratorConfigTest(unittest.TestCase):
    def assertRefused(self, value, pattern=None):
        with self.assertRaises(ValueError) as caught:
            recorded_orchestrator_config(value)
        self.assertNotIsInstance(caught.exception, ValidationError)  # every failure is a plain ValueError
        if pattern is not None:
            self.assertRegex(str(caught.exception), pattern)

    def test_unorchestrated_systems_require_explicit_null(self):
        for system in UNORCHESTRATED_SYSTEMS:
            for bad in (MISSING, {}, False, 0, "", {"policy": "llm", "max_replans": 1, "max_reasks": 1}):
                with self.subTest(system=system, bad=bad):
                    self.assertRefused(manifest(system, bad), "orchestrator")
            self.assertIsNone(recorded_orchestrator_config(manifest(system, None)))

    def test_adaptive_block_is_strict(self):
        for bad in (drop("max_reasks"), drop("max_replans"), drop("policy"), extra(x=1),
                    extra(max_replans=True), extra(max_replans=1.0), extra(max_replans="1"), extra(max_replans=-1),
                    extra(max_reasks=2), extra(max_reasks=-1), extra(max_reasks=True), extra(max_replans=None)):
            with self.subTest(bad=bad):
                self.assertRefused(manifest("fixed_adaptive_rag", bad), "orchestrator")

    def test_adaptive_block_must_be_a_mapping(self):
        for system in ADAPTIVE_SYSTEMS:
            for bad in (MISSING, None, [], [("policy", "llm")], "llm", 1, False):
                with self.subTest(system=system, bad=bad):
                    self.assertRefused(manifest(system, bad), "orchestrator")

    def test_policy_must_be_the_systems_own(self):
        self.assertRefused(manifest("fixed_adaptive_rag", extra(policy="llm")), "policy")
        self.assertRefused(manifest("dynamic_agentic_rag", GOOD), "policy")
        for system in ADAPTIVE_SYSTEMS:
            for bad in ("LLM", "python", ""):
                with self.subTest(system=system, bad=bad):
                    self.assertRefused(manifest(system, extra(policy=bad)), "orchestrator")
        self.assertEqual(recorded_orchestrator_config(manifest("dynamic_agentic_rag", extra(policy="llm"))),
                         OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1))

    def test_missing_or_unknown_system_is_refused(self):
        self.assertRefused({"manifest_version": 4, "orchestrator": None}, "system")
        for system in ("naive_rag", "", "Advanced_RAG", " agentic_rag", None, 1, ["advanced_rag"]):
            with self.subTest(system=system):
                self.assertRefused(manifest(system, None), "system")
                self.assertRefused(manifest(system, GOOD), "system")

    def test_manifest_must_be_a_mapping(self):
        for bad in (None, [], "advanced_rag", [("system", "advanced_rag"), ("orchestrator", None)]):
            with self.subTest(bad=bad):
                self.assertRefused(bad, "manifest")

    def test_reader_accepts_non_default_max_replans(self):
        for value in (0, 2):
            self.assertEqual(recorded_orchestrator_config(manifest("fixed_adaptive_rag",
                             extra(max_replans=value))).max_replans, value)

    def test_reader_keeps_zero_quotas_and_does_not_touch_the_manifest(self):
        block = extra(max_replans=0, max_reasks=0)
        value = manifest("fixed_adaptive_rag", block)
        snapshot = {**value, "orchestrator": dict(block)}
        self.assertEqual(recorded_orchestrator_config(value),
                         OrchestratorConfig(policy="python_default", max_replans=0, max_reasks=0))
        self.assertEqual(value, snapshot)


class LoadOrchestratorConfigTest(_IsolatedEnvironment):
    def test_loader_defaults_environment_and_overrides(self):
        self.assertEqual(load_orchestrator_config("dynamic_agentic_rag"),
                         OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1))
        self.assertEqual(load_orchestrator_config("fixed_adaptive_rag"),
                         OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1))
        for text, value in (("0", 0), (" 2 ", 2), ("5", 5)):
            with self.subTest(text=text), mock.patch.dict(os.environ, {VARIABLE: text}):
                self.assertEqual(load_orchestrator_config("fixed_adaptive_rag").max_replans, value)
        for text in ("1.5", "true", "-1", "", " ", "one", "1e0"):
            with self.subTest(text=text), mock.patch.dict(os.environ, {VARIABLE: text}), \
                    self.assertRaises(ValueError):
                load_orchestrator_config("fixed_adaptive_rag")
        self.assertEqual(load_orchestrator_config("fixed_adaptive_rag", max_replans=2).max_replans, 2)

    def test_a_non_integer_variable_is_named_in_the_error(self):
        for text in ("1.5", "true", ""):
            with self.subTest(text=text), mock.patch.dict(os.environ, {VARIABLE: text}), \
                    self.assertRaisesRegex(ValueError, VARIABLE):
                load_orchestrator_config("dynamic_agentic_rag")

    def test_an_explicit_override_wins_over_the_environment_and_zero_is_not_unspecified(self):
        with mock.patch.dict(os.environ, {VARIABLE: "2"}):
            self.assertEqual(load_orchestrator_config("dynamic_agentic_rag").max_replans, 2)
            self.assertEqual(load_orchestrator_config("dynamic_agentic_rag", max_replans=0).max_replans, 0)
            self.assertEqual(load_orchestrator_config("dynamic_agentic_rag", max_replans=3).max_replans, 3)
        self.assertEqual(load_orchestrator_config("dynamic_agentic_rag", max_replans=0).max_replans, 0)
        self.assertEqual(load_orchestrator_config("dynamic_agentic_rag", max_reasks=0),
                         OrchestratorConfig(policy="llm", max_replans=1, max_reasks=0))
        with mock.patch.dict(os.environ, {VARIABLE: "0"}):
            self.assertEqual(load_orchestrator_config("fixed_adaptive_rag").max_replans, 0)

    def test_a_bad_environment_value_is_refused_even_with_an_explicit_override(self):  # the planner pattern
        with mock.patch.dict(os.environ, {VARIABLE: "bad"}), self.assertRaisesRegex(ValueError, VARIABLE):
            load_orchestrator_config("fixed_adaptive_rag", max_replans=1)

    def test_invalid_overrides_are_refused_without_coercion(self):
        for bad in ({"max_replans": True}, {"max_replans": 1.0}, {"max_replans": "1"}, {"max_replans": -1},
                    {"max_reasks": 2}, {"max_reasks": -1}, {"max_reasks": False}, {"max_replans": None},
                    {"max_gather_rounds": 2}, {"Max_Replans": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_orchestrator_config("dynamic_agentic_rag", **bad)

    def test_a_policy_override_must_be_the_systems_own(self):
        self.assertEqual(load_orchestrator_config("fixed_adaptive_rag", policy="python_default").policy,
                         "python_default")
        self.assertEqual(load_orchestrator_config("dynamic_agentic_rag", policy="llm").policy, "llm")
        for system, bad in (("fixed_adaptive_rag", "llm"), ("dynamic_agentic_rag", "python_default"),
                            ("dynamic_agentic_rag", "LLM"), ("fixed_adaptive_rag", None)):
            with self.subTest(system=system, bad=bad), self.assertRaisesRegex(ValueError, "policy"):
                load_orchestrator_config(system, policy=bad)

    def test_unorchestrated_systems_resolve_to_none_and_refuse_overrides(self):
        with mock.patch.dict(os.environ, {VARIABLE: "2"}):
            self.assertIsNone(load_orchestrator_config("advanced_rag"))
        with self.assertRaises(ValueError):
            load_orchestrator_config("agentic_rag", max_replans=2)
        for system in UNORCHESTRATED_SYSTEMS:
            for overrides in ({"max_replans": 0}, {"max_reasks": 1}, {"policy": "llm"}, {"policy": None}):
                with self.subTest(system=system, overrides=overrides), self.assertRaises(ValueError):
                    load_orchestrator_config(system, **overrides)
            self.assertIsNone(load_orchestrator_config(system))

    def test_unorchestrated_systems_never_read_the_variable(self):
        with mock.patch.dict(os.environ, {VARIABLE: "not an integer"}):
            for system in UNORCHESTRATED_SYSTEMS:
                self.assertIsNone(load_orchestrator_config(system))

    def test_unknown_system_is_refused(self):
        for system in ("naive_rag", "", "Fixed_Adaptive_Rag", "dynamic_agentic_rag ", None, 1, ["agentic_rag"]):
            with self.subTest(system=system), self.assertRaisesRegex(ValueError, "system"):
                load_orchestrator_config(system)

    def test_only_the_approved_variable_is_read(self):
        with mock.patch.dict(os.environ, {"FINAGENT_ORCHESTRATOR_MAX_REASKS": "0",
                                          "FINAGENT_ORCHESTRATOR_POLICY": "llm"}):
            self.assertEqual(load_orchestrator_config("fixed_adaptive_rag"),
                             OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1))

    def test_the_environment_is_read_at_each_call_and_never_changed(self):
        before = dict(os.environ)
        first = load_orchestrator_config("dynamic_agentic_rag")
        with mock.patch.dict(os.environ, {VARIABLE: "3"}):
            inside = dict(os.environ)
            self.assertEqual(load_orchestrator_config("dynamic_agentic_rag").max_replans, 3)
            self.assertEqual(dict(os.environ), inside)
        self.assertEqual(dict(os.environ), before)
        self.assertNotIn(VARIABLE, os.environ)
        again = load_orchestrator_config("dynamic_agentic_rag")
        self.assertEqual((first, again), (OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1),) * 2)

    def test_no_shared_mutable_state(self):
        load_orchestrator_config("fixed_adaptive_rag", max_replans=4)
        self.assertEqual(load_orchestrator_config("fixed_adaptive_rag").max_replans, 1)
        with self.assertRaises(TypeError):
            ORCHESTRATOR_POLICIES["fixed_adaptive_rag"] = "llm"
        self.assertEqual(dict(ORCHESTRATOR_POLICIES),
                         {"fixed_adaptive_rag": "python_default", "dynamic_agentic_rag": "llm"})


class SystemsAndPresetsTest(_IsolatedEnvironment):
    def test_system_tuples(self):
        self.assertEqual(SYSTEMS, ("advanced_rag", "agentic_rag"))
        self.assertEqual(ADAPTIVE_SYSTEMS, ("fixed_adaptive_rag", "dynamic_agentic_rag"))
        self.assertEqual(ALL_SYSTEMS, SYSTEMS + ADAPTIVE_SYSTEMS)
        self.assertEqual(UNORCHESTRATED_SYSTEMS, SYSTEMS)
        self.assertEqual(tuple(ORCHESTRATOR_POLICIES), ADAPTIVE_SYSTEMS)

    def test_fixed_and_dynamic_configs_differ_only_in_policy(self):
        fixed = load_orchestrator_config("fixed_adaptive_rag").model_dump()
        dynamic = load_orchestrator_config("dynamic_agentic_rag").model_dump()
        self.assertEqual({k for k in fixed if fixed[k] != dynamic[k]}, {"policy"})
        self.assertEqual((fixed["policy"], dynamic["policy"]), ("python_default", "llm"))
        with mock.patch.dict(os.environ, {VARIABLE: "0"}):
            fixed = load_orchestrator_config("fixed_adaptive_rag").model_dump()
            dynamic = load_orchestrator_config("dynamic_agentic_rag").model_dump()
        self.assertEqual({k for k in fixed if fixed[k] != dynamic[k]}, {"policy"})

    def test_adaptive_agent_configs_equal_agentic_rag_and_differ_from_advanced_in_adaptive_fields(self):
        advanced, agentic = experiment_config("advanced_rag"), experiment_config("agentic_rag")
        for system in ADAPTIVE_SYSTEMS:
            with self.subTest(system=system):
                config = experiment_config(system)
                self.assertEqual(config, agentic)
                self.assertEqual(shared_fields(config), shared_fields(advanced))
                self.assertEqual([getattr(config, f) for f in ADAPTIVE_FIELDS], [1, 3, 2])
                self.assertTrue(all(getattr(config, f) != getattr(advanced, f) for f in ADAPTIVE_FIELDS))

    def test_experiment_config_accepts_every_system_and_nothing_else(self):
        self.assertEqual([dataclasses.asdict(experiment_config(s)) == dataclasses.asdict(experiment_config(s))
                          for s in ALL_SYSTEMS], [True] * 4)
        self.assertEqual([getattr(experiment_config("advanced_rag"), f) for f in ADAPTIVE_FIELDS], [0, 0, 0])
        for bad in ("naive_rag", "", "Fixed_Adaptive_Rag"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                experiment_config(bad)


class AdaptiveExecutionRefusedTest(unittest.TestCase):
    """The two adaptive-entry guards of Task 9 are replaced (plan Task 14): ``run_manifest`` and ``open_runner``
    accept the adaptive systems only with their own orchestrator block, which reaches the agent and the runner; an
    adaptive system never runs as the legacy agent or under a manifest without its block. Anything else is refused
    before the LLM client or the agent is built. (Class name kept from Task 9.)"""

    def legacy_shaped_manifest(self, system):
        """The misleading manifest the unguarded Task 9 run_manifest wrote: this system, the agentic config, no
        orchestrator block."""
        return {"manifest_version": MANIFEST_VERSION, "system": system,
                "config": dataclasses.asdict(experiment_config(system)),
                "llm": {"model": "m", "temperature": None, "seed": None},
                "semantic": {"fingerprint": "0" * 64}, "paraphrase": ParaphraseSettings().model_dump()}

    def adaptive_manifest(self, system, **values):
        """A version-4 manifest of ``system`` with its own orchestrator block (the loader's defaults, ``values``)."""
        block = {"policy": ORCHESTRATOR_POLICIES[system], "max_replans": 1, "max_reasks": 1, **values}
        return dict(self.legacy_shaped_manifest(system), orchestrator=block)

    def effects(self):
        """Patches of everything a run_manifest or open_runner call touches before it returns."""
        names = ("src.agent.llm.openai_llm", "src.semantic.default_layer", "src.agent.experiment._planner_settings",
                 "src.agent.experiment._bind_to_manifest", "src.agent.experiment._git_state",
                 "src.agent.experiment._sha256", "src.agent.experiment._file_identity")
        stack = ExitStack()
        self.addCleanup(stack.close)
        return {name.rsplit(".", 1)[1]: stack.enter_context(mock.patch(name)) for name in names}

    def assert_refused(self, call, *texts, allowed=()):
        """``call(build)`` raises ValueError naming ``texts``; neither ``build`` nor any effect (except ``allowed``)
        was called."""
        effects = self.effects()
        build = mock.Mock()
        with self.assertRaises(ValueError) as caught:
            call(build)
        for text in texts:
            self.assertIn(text, str(caught.exception))
        build.assert_not_called()
        for name, patched in effects.items():
            if name not in allowed:
                with self.subTest(effect=name):
                    patched.assert_not_called()

    def open(self, system, build, **kwargs):
        return open_runner(system, db=Path("missing.sqlite3"), bm25_dir=Path("missing-bm25"),
                           chroma_dir=Path("missing-chroma"), model="m", build=build, **kwargs)

    def write_manifest(self, system, **kwargs):
        return run_manifest(system, model="m", temperature=None, seed=None, pricing=None, questions=Path("missing.jsonl"),
                            db=Path("missing.sqlite3"), bm25_dir=Path("missing-bm25"),
                            chroma_dir=Path("missing-chroma"), repo_root=Path("missing-repo"), **kwargs)

    def test_run_manifest_records_both_adaptive_systems_with_their_block(self):
        for system in ADAPTIVE_SYSTEMS:
            with self.subTest(system=system), mock.patch.dict(os.environ, {VARIABLE: "2"}), \
                    mock.patch("src.agent.experiment._git_state", return_value={}), \
                    mock.patch("src.agent.experiment._sha256", return_value="0" * 64), \
                    mock.patch("src.agent.experiment._file_identity", return_value={}):
                manifest = self.write_manifest(system, paraphrase_settings=ParaphraseSettings())
                self.assertEqual((manifest["manifest_version"], manifest["system"], manifest["config"]),
                                 (4, system, dataclasses.asdict(experiment_config(system))))
                self.assertEqual(manifest["orchestrator"], load_orchestrator_config(system).model_dump())
                self.assertEqual(recorded_orchestrator_config(manifest).max_replans, 2)

    def test_run_manifest_refuses_a_foreign_block_before_any_effect(self):
        fixed, dynamic = load_orchestrator_config("fixed_adaptive_rag"), load_orchestrator_config("dynamic_agentic_rag")
        for system, given in (("fixed_adaptive_rag", dynamic), ("dynamic_agentic_rag", fixed),
                              ("fixed_adaptive_rag", fixed.model_dump()), ("agentic_rag", fixed)):
            with self.subTest(system=system, given=given):
                self.assert_refused(lambda build: self.write_manifest(system, orchestrator=given), system)

    def test_open_runner_builds_the_adaptive_agent_when_called_directly(self):
        for system in ADAPTIVE_SYSTEMS:
            with self.subTest(system=system), mock.patch.dict(os.environ, {VARIABLE: "0"}), \
                    mock.patch("src.agent.llm.openai_llm") as client:
                build = mock.Mock()
                runner = self.open(system, build, semantic=mock.Mock(fingerprint="f"),
                                   paraphrase_settings=ParaphraseSettings())
                client.assert_called_once()
                self.assertEqual(build.call_args.args, (experiment_config(system),))
                given = build.call_args.kwargs["orchestrator"]
                self.assertEqual(given, load_orchestrator_config(system))
                self.assertEqual(given.max_replans, 0)
                self.assertIs(runner.orchestrator, given)
                self.assertTrue(callable(build.call_args.kwargs["retrieval_calls"]))
                self.assertEqual((runner.system, runner.config), (system, experiment_config(system)))
            with self.subTest(system=system, given="foreign"):  # refused before the client or the agent
                other = "dynamic_agentic_rag" if system == "fixed_adaptive_rag" else "fixed_adaptive_rag"
                self.assert_refused(lambda build: self.open(system, build, orchestrator=load_orchestrator_config(other),
                                                            semantic=mock.Mock(fingerprint="f"),
                                                            paraphrase_settings=ParaphraseSettings()),
                                    system, allowed=("_planner_settings",))

    def test_open_runner_binds_both_adaptive_systems_to_a_supplied_manifest(self):
        for system in ADAPTIVE_SYSTEMS:
            manifest = self.adaptive_manifest(system, max_replans=2)
            for kwargs in ({"manifest": manifest}, {"manifest": manifest, "manifest_id": manifest_id(manifest)}):
                with self.subTest(system=system, kwargs=sorted(kwargs)), mock.patch.dict(os.environ, {VARIABLE: "0"}), \
                        mock.patch("src.agent.llm.openai_llm") as client:
                    build = mock.Mock()
                    runner = self.open(system, build, semantic=mock.Mock(fingerprint="0" * 64), **kwargs)
                    client.assert_called_once()
                    self.assertEqual(build.call_args.kwargs["orchestrator"].model_dump(), manifest["orchestrator"])
                    self.assertIs(runner.orchestrator, build.call_args.kwargs["orchestrator"])
                    self.assertEqual(runner.manifest_id, manifest_id(manifest))
            for bad in (self.legacy_shaped_manifest(system), self.legacy_shaped_manifest("agentic_rag")):
                with self.subTest(system=system, recorded=bad["system"], block="missing"), \
                        mock.patch("src.agent.llm.openai_llm") as client:
                    build = mock.Mock()
                    with self.assertRaisesRegex(ValueError, "orchestrator"):
                        self.open(system, build, manifest=bad, semantic=mock.Mock(fingerprint="0" * 64))
                    client.assert_not_called()
                    build.assert_not_called()

    def test_supported_systems_are_unaffected(self):
        for system in SYSTEMS:
            with self.subTest(system=system), mock.patch("src.agent.llm.openai_llm") as client:
                build = mock.Mock()
                runner = self.open(system, build, semantic=mock.Mock(fingerprint="f"),
                                   paraphrase_settings=ParaphraseSettings())
                self.assertEqual((runner.system, runner.config), (system, experiment_config(system)))
                client.assert_called_once()
                self.assertEqual(build.call_args.args, (experiment_config(system),))
            with self.subTest(system=system, entry="run_manifest"), \
                    mock.patch("src.agent.experiment._git_state", return_value={}), \
                    mock.patch("src.agent.experiment._sha256", return_value="0" * 64), \
                    mock.patch("src.agent.experiment._file_identity", return_value={}):
                manifest = run_manifest(system, model="m", temperature=None, seed=None, pricing=None,
                                        questions=Path("missing.jsonl"), db=Path("missing.sqlite3"),
                                        bm25_dir=Path("missing-bm25"), chroma_dir=Path("missing-chroma"),
                                        repo_root=Path("missing-repo"), paraphrase_settings=ParaphraseSettings())
                self.assertEqual((manifest["system"], manifest["config"]),
                                 (system, dataclasses.asdict(experiment_config(system))))

    def test_an_adaptive_manifest_still_cannot_bind_a_supported_runner(self):
        for system in ADAPTIVE_SYSTEMS:
            with self.subTest(system=system), mock.patch("src.agent.llm.openai_llm") as client, \
                    self.assertRaisesRegex(ValueError, "system"):
                self.open("agentic_rag", mock.Mock(), manifest=self.adaptive_manifest(system),
                          semantic=mock.Mock(fingerprint="0" * 64))
            client.assert_not_called()


class RefusalCodesTest(unittest.TestCase):
    def test_new_refusal_codes_have_texts(self):
        self.assertEqual(refusal_text("evidence_omitted", ()),
                         "Phép tính sửa lại đã bỏ sót số liệu mà lần tính trước cần.")
        self.assertEqual(refusal_text("orchestrator_invalid", ("x",)),
                         "Bộ điều phối trả về lựa chọn không hợp lệ.\n- x")

    def test_existing_refusal_texts_are_unchanged(self):
        expected = {
            "plan_invalid": "Không phân tích được câu hỏi.",
            "metric_unmapped": "Không xác định được chỉ tiêu cần tính.",
            "facts_missing": "Không đủ số liệu để trả lời.",
            "gates_failed": "Không tạo được phép tính vượt qua kiểm tra.",
            "data_not_gathered": "Phép tính cần số liệu chưa được thu thập.",
            "clarify": "Câu hỏi cần làm rõ thêm.",
            "llm_unavailable": "Không gọi được mô hình ngôn ngữ, vui lòng thử lại.",
        }
        for code, text in expected.items():
            with self.subTest(code=code):
                self.assertEqual(refusal_text(code, ()), text)


if __name__ == "__main__":
    unittest.main()
