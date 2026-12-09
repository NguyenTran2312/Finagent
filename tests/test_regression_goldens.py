"""Advanced RAG and legacy ``agentic_rag`` against the goldens recorded at d735b2c (spec §11.1, §11.2, §10.5).

Goldens are recorded once, with ``FINAGENT_RECORD_GOLDENS=1``: ``setUpModule`` then writes every
golden before any test loads one, and refuses to overwrite an existing file. Without the variable
the tests only compare.
"""

import copy
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tests.golden_harness import (
    MANIFEST_PATH_FIELDS,
    SCENARIOS,
    SCORER_CASES,
    canonical,
    golden_manifest,
    golden_path,
    load_golden,
    normalize_paths,
    record_golden,
    recording,
    run_scenario,
    scorer_case,
)

SYSTEMS = ("advanced_rag", "agentic_rag")


def setUpModule():
    if not recording():
        return
    for system in SYSTEMS:
        for name in SCENARIOS:
            record_golden(system, name, run_scenario(system, name))
        record_golden(system, "manifest", golden_manifest(system))
    for case in SCORER_CASES:
        record_golden("scorer", case, scorer_case(case))


class _GoldenCase(unittest.TestCase):
    def golden(self, system, name):
        path = golden_path(system, name)
        self.assertTrue(path.is_file(), f"golden {path} is missing; goldens are recorded once, at d735b2c")
        return load_golden(system, name)

    def assertMatchesGolden(self, actual, system, name):
        expected = self.golden(system, name)
        self.assertEqual(actual, expected)
        self.assertEqual(canonical(actual), canonical(expected))


class AdvancedGoldenTest(_GoldenCase):
    def test_records_prompts_and_retrieval_match_d735b2c(self):
        for system in SYSTEMS:
            for name in SCENARIOS:
                with self.subTest(system=system, scenario=name):
                    self.assertMatchesGolden(run_scenario(system, name), system, name)

    def test_manifest_matches_d735b2c_except_code(self):
        # §11.1 R0: besides the code block, only version 4's delta: manifest_version 3 -> 4 and the added
        # orchestrator key, null for Advanced and legacy (§10.5). The goldens stay as recorded.
        for system in SYSTEMS:
            with self.subTest(system):
                actual = golden_manifest(system)
                self.assertEqual((actual["manifest_version"], actual["orchestrator"]), (4, None))
                self.assertEqual(self.golden(system, "manifest")["manifest_version"], 3)
                self.assertNotIn("orchestrator", self.golden(system, "manifest"))
                self.assertMatchesGolden(self.v4_delta(actual), system, "manifest")

    @staticmethod
    def v4_delta(manifest):
        """``manifest`` without version 4's delta (spec §11.1 R0): version 3 and no orchestrator key."""
        out = {key: value for key, value in manifest.items() if key != "orchestrator"}
        out["manifest_version"] = 3
        return out

    def test_locator_skipped_scenario_reaches_the_cap(self):
        golden = self.golden("advanced_rag", "locator_skipped")
        self.assertEqual(sum(s == "PointerAnswer" for s, _ in golden["calls"]), 6)
        self.assertIn("locator_skipped", {e["tool"] for e in golden["record"]["evidence"]})

    def test_records_carry_no_manifest_id(self):
        for system in SYSTEMS:
            self.assertIsNone(self.golden(system, "lookup")["record"]["manifest_id"])

    def test_normalization_touches_only_listed_path_fields(self):
        changes = {"corpus.size": (("corpus", "size"), lambda v: v + 1),
                   "corpus.mtime_ns": (("corpus", "mtime_ns"), lambda v: v + 1),
                   "bm25.manifest_sha256": (("bm25", "manifest_sha256"), lambda v: "0" * 64)}
        for system in SYSTEMS:
            actual = self.v4_delta(golden_manifest(system))  # equal to the golden before any change
            golden = self.golden(system, "manifest")
            self.assertEqual(canonical(actual), canonical(golden))
            for label, (path, change) in changes.items():
                with self.subTest(system=system, field=label):
                    altered = copy.deepcopy(golden)
                    *parents, leaf = path
                    node = altered
                    for key in parents:
                        node = node[key]
                    node[leaf] = change(node[leaf])
                    self.assertNotEqual(actual, altered)
                    self.assertNotEqual(canonical(actual), canonical(altered))

    def test_normalize_paths_rewrites_the_root_prefix_of_listed_fields_only(self):
        root = Path(tempfile.gettempdir()).resolve() / "golden-root"
        inside = str(root / "bm25" / "bm25-table.pkl")
        document = {"corpus": {"path": str(root / "corpus.sqlite3"), "size": 3},
                    "bm25": {"pickle": {"path": inside}, "name": inside},
                    "dataset": {"path": str(root) + "-other" + os.sep + "q.jsonl"},
                    "chroma": {"path": "D:/elsewhere/chroma"}}
        out = normalize_paths(document, root, MANIFEST_PATH_FIELDS)
        self.assertEqual(out, {"corpus": {"path": "<inputs>/corpus.sqlite3", "size": 3},
                               "bm25": {"pickle": {"path": "<inputs>/bm25/bm25-table.pkl"}, "name": inside},
                               "dataset": {"path": str(root) + "-other" + os.sep + "q.jsonl"},
                               "chroma": {"path": "D:/elsewhere/chroma"}})
        self.assertEqual(document["corpus"]["path"], str(root / "corpus.sqlite3"))  # a copy is returned


class HistoricalScorerGoldenTest(_GoldenCase):
    def test_historical_scorer_outputs_match_d735b2c(self):
        for case in SCORER_CASES:
            with self.subTest(case=case):
                self.assertMatchesGolden(scorer_case(case), "scorer", case)


# --- scenario character: each scenario reaches the path it is named after ----------------------
_REFUSALS = {
    "plan_invalid": ("refused", "plan_invalid"),
    "data_not_gathered": ("refused", "data_not_gathered"),
    "gates_failed": ("refused", "gates_failed"),
    "facts_missing": ("refused", "facts_missing"),
    "metric_unmapped": ("refused", "metric_unmapped"),
    "clarify": ("clarify", "clarify"),
    "llm_unavailable": ("error", "llm_unavailable"),
    "exception": ("error", "exception:RuntimeError"),
    "locator_rejected": ("refused", "facts_missing"),
    "locator_fallback_error": ("refused", "facts_missing"),
    "locator_skipped": ("refused", "facts_missing"),
    "usage_reported": ("refused", "metric_unmapped"),
    "usage_missing": ("refused", "metric_unmapped"),
}
_ANSWERED = ("lookup", "change", "roe", "retriever_found", "retriever_table_error", "retriever_unknown_chunk",
             "locator_found", "next_year_fallback")


class ScenarioCharacterTest(unittest.TestCase):
    """Runs the scenarios live, so it also holds before any golden exists."""

    @classmethod
    def setUpClass(cls):
        cls.runs = {(system, name): run_scenario(system, name) for system in SYSTEMS for name in SCENARIOS}

    def advanced(self, name):
        return self.runs["advanced_rag", name]

    def test_every_scenario_is_classified(self):
        self.assertEqual(set(_REFUSALS) | set(_ANSWERED), set(SCENARIOS))
        self.assertFalse(set(_REFUSALS) & set(_ANSWERED))

    def test_scripted_replies_never_run_out(self):
        for (system, name), out in self.runs.items():
            with self.subTest(system=system, scenario=name):
                self.assertNotEqual(out["record"]["reason"], "exception:AssertionError")
                self.assertEqual(out["layer"], "runtime")

    def test_advanced_reaches_each_named_outcome(self):
        for name in SCENARIOS:
            record = self.advanced(name)["record"]
            with self.subTest(scenario=name):
                expected = _REFUSALS.get(name, ("answered", None))
                self.assertEqual((record["status"], record["reason"]), expected)

    def test_retriever_scenarios(self):
        found = self.advanced("retriever_found")["retrieval"]
        self.assertEqual([(e["leaf_id"], e["ranked"]) for e in found], [("interest_expense", ["VJC23C:table:1"])])
        self.assertNotIn("error", found[0])
        failed = self.advanced("retriever_table_error")["retrieval"]
        self.assertEqual([(e["ranked"], e["error"]) for e in failed], [(None, "TableRetrievalError")])
        unknown = self.advanced("retriever_unknown_chunk")
        self.assertEqual([e["ranked"] for e in unknown["retrieval"]], [["XYZ:table:9", "VJC23C:table:1"]])
        self.assertEqual([s["chunk_id"] for s in unknown["record"]["sources"]], ["VJC23C:table:1"])
        for name in SCENARIOS:
            if not name.startswith("retriever_"):
                with self.subTest(scenario=name):
                    self.assertEqual(self.advanced(name)["retrieval"], [])

    def test_locator_scenarios(self):
        def pointer_calls(name):
            return Counter(schema for schema, _ in self.advanced(name)["calls"])["PointerAnswer"]

        found = self.advanced("locator_found")["record"]["evidence"]
        self.assertEqual([(e["outcome"], e["tool"]) for e in found], [("Found", "locator")])
        rejected = self.advanced("locator_rejected")["record"]["evidence"]
        self.assertEqual([(e["outcome"], e["reason"]) for e in rejected], [("NotFound", "llm_pointer_rejected")])
        # The fallback error is swallowed by the locator (a warning d735b2c records do not carry):
        # the call is made, the run is not an error and the leaf stays NotFound.
        failed = self.advanced("locator_fallback_error")["record"]["evidence"]
        self.assertEqual([(e["outcome"], e["reason"]) for e in failed], [("NotFound", "no_row")])
        for name in ("locator_found", "locator_rejected", "locator_fallback_error"):
            with self.subTest(scenario=name):
                self.assertEqual(pointer_calls(name), 1)
        skipped = self.advanced("locator_skipped")["record"]["evidence"]
        self.assertEqual(pointer_calls("locator_skipped"), 6)
        self.assertIn("locator_skipped", {e["tool"] for e in skipped})
        self.assertGreaterEqual(len(skipped), 7)

    def test_next_year_fallback_reads_the_next_report(self):
        evidence = self.advanced("next_year_fallback")["record"]["evidence"]
        self.assertEqual([(e["year"], e["doc_id"]) for e in evidence], [(2023, "VJC24C")])

    def test_usage_scenarios(self):
        reported = self.advanced("usage_reported")["record"]["telemetry"]
        self.assertEqual((reported["tokens"]["total"], reported["tokens"]["complete"]), (165, True))
        self.assertTrue(all(row["complete"] for row in reported["tokens_by_stage"].values()))
        missing = self.advanced("usage_missing")["record"]["telemetry"]
        self.assertIsNone(missing["tokens"])
        self.assertEqual({name: row["complete"] for name, row in missing["tokens_by_stage"].items()},
                         {"MetricChoices": False, "QueryPlan": False})
        for name in SCENARIOS:
            if not name.startswith("usage_"):
                with self.subTest(scenario=name):
                    telemetry = self.advanced(name)["record"]["telemetry"]
                    self.assertEqual((telemetry["tokens"], telemetry["tokens_by_stage"]), (None, None))


if __name__ == "__main__":
    unittest.main()
