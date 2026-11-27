import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from src.extraction.templates import TickerTemplates
from src.semantic import SemanticLayer
from src.semantic.entities import EntityRegistry
from src.semantic.layer import SEMANTIC_FINGERPRINT_VERSION, fingerprint_document

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "config" / "metrics"
SEMANTIC_DIR = ROOT / "config" / "semantic"
COMPANIES_CSV = ROOT / "data" / "code_stock.csv"
LEAVES = "corporate_leaves.yaml"


def read(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write(path: Path, data) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                    encoding="utf-8", newline="\n")


def node(entries: list, node_id: str) -> dict:
    return next(e for e in entries if e["id"] == node_id)


class FingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = SemanticLayer.load()

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.tmp = Path(self._dir.name)
        self.metrics = self.tmp / "metrics"
        self.semantic = self.tmp / "semantic"
        shutil.copytree(METRICS_DIR, self.metrics)
        shutil.copytree(SEMANTIC_DIR, self.semantic)

    def load(self, **injected) -> SemanticLayer:
        return SemanticLayer.load(self.metrics, self.semantic, **injected)

    def edit_leaf(self, change) -> None:
        entries = read(self.metrics / LEAVES)
        change(node(entries, "net_revenue"))
        write(self.metrics / LEAVES, entries)

    def test_same_inputs_same_fingerprint(self):
        again = SemanticLayer.load()
        self.assertRegex(self.base.fingerprint, r"^[0-9a-f]{64}$")
        self.assertEqual(self.base.fingerprint, again.fingerprint)

    def test_hash_seed_independent(self):
        code = "from src.semantic import SemanticLayer; print(SemanticLayer.load().fingerprint)"
        outputs = []
        for seed in ("1", "2"):
            env = {**os.environ, "PYTHONHASHSEED": seed,
                   "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
            result = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=ROOT, env=env,
                                    capture_output=True, text=True, encoding="utf-8", timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs.append(result.stdout.strip())
        self.assertRegex(outputs[0], r"^[0-9a-f]{64}$")
        self.assertEqual(outputs[0], outputs[1])

    def test_formatting_does_not_change_fingerprint(self):
        for path in [*self.metrics.glob("*.yaml"), *self.semantic.glob("*.yaml")]:
            text = yaml.safe_dump(read(path), allow_unicode=True, sort_keys=False, indent=4)
            text = "# an added comment\n" + text
            path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        self.assertEqual(self.load().fingerprint, self.base.fingerprint)

    def test_equal_injected_objects_same_fingerprint(self):
        reordered = EntityRegistry(dict(reversed(list(self.base.entities._names.items()))))
        templates = TickerTemplates(dict(reversed(self.base.templates.items())))
        layer = self.load(registry=reordered, templates=templates)
        self.assertEqual(layer.fingerprint, self.base.fingerprint)

    def test_each_definition_change_changes_fingerprint(self):
        fingerprints = {}

        def record(name, **injected):
            fingerprints[name] = self.load(**injected).fingerprint

        self.edit_leaf(lambda n: n["aliases"].append("một bí danh mới"))
        record("alias")
        shutil.copyfile(METRICS_DIR / LEAVES, self.metrics / LEAVES)
        self.edit_leaf(lambda n: n.update(label_vi=n["label_vi"] + " X"))
        record("label")
        shutil.copyfile(METRICS_DIR / LEAVES, self.metrics / LEAVES)
        self.edit_leaf(lambda n: n.update(description="một mô tả mới"))
        record("description")
        shutil.copyfile(METRICS_DIR / LEAVES, self.metrics / LEAVES)
        self.edit_leaf(lambda n: n.update(scope_aliases={"consolidated": ["doanh thu hn"]}))
        record("scope term")
        shutil.copyfile(METRICS_DIR / LEAVES, self.metrics / LEAVES)

        ticker = self.base.entities.definition()["companies"][0][0]
        write(self.semantic / "fiscal_year_ends.yaml", {ticker: {2023: "06-30"}})
        record("fye")
        shutil.copyfile(SEMANTIC_DIR / "fiscal_year_ends.yaml",
                        self.semantic / "fiscal_year_ends.yaml")

        dims = read(self.semantic / "dimensions.yaml")
        dims["scopes"]["consolidated"]["aliases"].append("hợp nhất toàn tập đoàn")
        write(self.semantic / "dimensions.yaml", dims)
        record("dimension scope alias")
        shutil.copyfile(SEMANTIC_DIR / "dimensions.yaml", self.semantic / "dimensions.yaml")

        csv_path = self.tmp / "code_stock.csv"
        shutil.copyfile(COMPANIES_CSV, csv_path)
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            handle.write("ZZZ,CTCP Thử Nghiệm\n")
        record("csv row", registry=EntityRegistry.from_csv(csv_path))

        items = dict(self.base.templates.items())
        first = next(iter(items))
        items[first] = "securities" if items[first] != "securities" else "bank"
        record("template", templates=TickerTemplates(items))

        for name, value in fingerprints.items():
            self.assertNotEqual(value, self.base.fingerprint, name)
        self.assertEqual(len(set(fingerprints.values())), len(fingerprints), fingerprints)

    def test_injected_aliases_change_fingerprint(self):
        companies = dict(self.base.entities._names)
        plain = EntityRegistry(companies)
        aliased = EntityRegistry(companies, aliases={"sữa": "VNM"})
        self.assertNotEqual(plain.resolve("sữa"), aliased.resolve("sữa"))
        self.assertNotEqual(self.load(registry=plain).fingerprint,
                            self.load(registry=aliased).fingerprint)

    def test_non_calculation_template_changes_fingerprint(self):
        items = dict(self.base.templates.items())
        items["FTS"] = "securities"
        one = TickerTemplates(items)
        items["FTS"] = "insurance"
        other = TickerTemplates(items)
        self.assertNotEqual(self.load(templates=one).fingerprint,
                            self.load(templates=other).fingerprint)

    def test_golden_fingerprint(self):
        metrics = self.tmp / "golden_metrics"
        semantic = self.tmp / "golden_semantic"
        metrics.mkdir()
        shutil.copytree(SEMANTIC_DIR, semantic)
        write(semantic / "fiscal_year_ends.yaml", {})
        leaf = {"statement_kind": "income_statement", "period_kind": "flow",
                "source": "statement", "dimension": "money"}
        write(metrics / "corporate_leaves.yaml", [
            {"id": "a", "label_vi": "Chỉ tiêu a", "aliases": ["chỉ tiêu a"], "codes": ["01"], **leaf},
            {"id": "b", "label_vi": "Chỉ tiêu b", "aliases": ["chỉ tiêu b"], "codes": ["02"], **leaf},
        ])
        write(metrics / "bank_leaves.yaml", [])
        write(metrics / "derived.yaml", [
            {"id": "c", "label_vi": "Chỉ tiêu c", "aliases": ["chỉ tiêu c"],
             "templates": ["corporate"], "dimension": "ratio", "display": "percent",
             "formulas": ["a / b"]},
        ])
        layer = SemanticLayer.load(metrics, semantic,
                                   registry=EntityRegistry({"AAA": "CTCP Aaa"}),
                                   templates=TickerTemplates({"AAA": "corporate"}))
        self.assertEqual(fingerprint_document(layer)["version"], 1)
        self.assertEqual(SEMANTIC_FINGERPRINT_VERSION, 1)
        # Changing this value requires bumping SEMANTIC_FINGERPRINT_VERSION when the encoding
        # changes. An edit to the shipped config/semantic/dimensions.yaml also changes this value
        # and needs a re-pin, not a version bump; the version tracks the encoding (spec 5.8).
        self.assertEqual(layer.fingerprint, "cf2df7f698affa21d319b75f7a0e1974e5d8d082f2d55a581148f348a7fb4d5d")

    def test_fingerprint_document_encoding(self):
        metrics = self.tmp / "enc_metrics"
        semantic = self.tmp / "enc_semantic"
        metrics.mkdir()
        semantic.mkdir()
        leaf = {"statement_kind": "income_statement", "period_kind": "flow",
                "source": "statement", "dimension": "money"}
        write(metrics / "corporate_leaves.yaml", [
            {"id": "b", "label_vi": "Chỉ tiêu b", "aliases": ["chỉ tiêu b"], "codes": ["02"],
             "parent": "a", **leaf},
            {"id": "a", "label_vi": "Chỉ tiêu a", "aliases": ["chỉ tiêu a"], "codes": ["01"],
             "description": "Mô tả a", "scope_aliases": {"consolidated": ["a hợp nhất"]}, **leaf},
        ])
        write(metrics / "bank_leaves.yaml", [])
        write(metrics / "derived.yaml", [
            {"id": "c", "label_vi": "Chỉ tiêu c", "aliases": ["chỉ tiêu c"],
             "templates": ["corporate"], "dimension": "ratio", "display": "percent",
             "expected_range": [0, "1.50"], "formulas": ["a / b"]},
        ])
        (semantic / "dimensions.yaml").write_text(
            "scopes:\n"
            "  separate: {label_vi: Riêng, aliases: [riêng]}\n"
            "  consolidated: {label_vi: Hợp nhất, aliases: [hợp nhất]}\n"
            "periods:\n"
            "  annual:\n"
            "    words: [năm]\n"
            "    phrases: [cuối năm]\n"
            "    explicit: [cả năm]\n"
            "  fiscal_year_end_dates: true\n", encoding="utf-8", newline="\n")
        write(semantic / "fiscal_year_ends.yaml", {"AAA": {2023: "06-30"}})
        layer = SemanticLayer.load(
            metrics, semantic,
            registry=EntityRegistry({"AAA": "CTCP Aaa"}, aliases={"sữa": "AAA"}),
            templates=TickerTemplates({"AAA": "corporate"}))
        common = {"template": "corporate", "statement_kind": "income_statement",
                  "period_kind": "flow", "source": "statement", "dimension": "money"}
        self.assertEqual(fingerprint_document(layer), {
            "version": 1,
            "leaves": [
                {"id": "a", "label_vi": "Chỉ tiêu a", "aliases": ["chỉ tiêu a"], "codes": ["01"],
                 "parent": None, "description": "Mô tả a",
                 "scope_aliases": [["consolidated", ["a hợp nhất"]]], **common},
                {"id": "b", "label_vi": "Chỉ tiêu b", "aliases": ["chỉ tiêu b"], "codes": ["02"],
                 "parent": "a", "description": None, "scope_aliases": [], **common},
            ],
            "derived": [
                {"id": "c", "label_vi": "Chỉ tiêu c", "aliases": ["chỉ tiêu c"],
                 "templates": ["corporate"], "dimension": "ratio", "display": "percent",
                 "formulas": ["a / b"], "expected_range": ["0", "1.50"],
                 "description": None, "scope_aliases": []},
            ],
            "dimensions": {
                "scopes": [
                    {"id": "consolidated", "label_vi": "Hợp nhất", "aliases": ["hợp nhất"]},
                    {"id": "separate", "label_vi": "Riêng", "aliases": ["riêng"]},
                ],
                "annual": {"words": ["nam"], "phrases": ["cuoi nam"], "explicit": ["ca nam"]},
            },
            "fiscal_year_ends": [["AAA", 2023, "06-30"]],
            "entities": {
                "companies": [["AAA", "CTCP Aaa"]],
                "keys": [["aaa", ["AAA"]], ["ctcp aaa", ["AAA"]], ["sua", ["AAA"]]],
            },
            "templates": [["AAA", "corporate"]],
        })


if __name__ == "__main__":
    unittest.main()
