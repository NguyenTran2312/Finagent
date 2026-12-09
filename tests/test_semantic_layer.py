import inspect
import io
import shutil
import tempfile
import unicodedata
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import yaml

from src.calculation.metric_tree import TreeError
from src.preprocess.cleaner import fold_text
from src.semantic import MetricMatch, SemanticError, SemanticLayer
from src.semantic import check as check_module

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "config" / "metrics"
SEMANTIC_DIR = ROOT / "config" / "semantic"

LAYER = SemanticLayer.load()

# Today's scope labels, frozen on 2026-11-27 from the current validator:
# _labels(_METRIC_PHRASES.sub(" ", fold_text(p)), _SCOPES) in src/query_paraphrase/validator.py,
# over the scope phrases of tests/test_query_validation.py. Phrases with the F2 scoped aliases
# ("lnst hợp nhất", "lợi nhuận sau thuế hợp nhất") are left out: their value depends on Task 6 YAML.
TODAY_SCOPES = {
    "báo cáo hợp nhất": {"consolidated"},
    "báo cáo riêng": {"separate"},
    "hợp nhất": {"consolidated"},
    "LNST thuộc cổ đông công ty mẹ": set(),
    "Lãi tiền gửi năm 2018 của công ty mẹ VJC?": {"separate"},
    "Doanh thu hợp nhất VJC năm 2023": {"consolidated"},
    "Doanh thu VJC năm 2023 là bao nhiêu?": set(),
    "LNST thuộc cổ đông công ty mẹ VJC 2023": set(),
    "LNST thuộc cổ đông công ty mẹ VJC năm 2022?": set(),
    "LNST thuộc cổ đông công ty mẹ VJC năm 2023": set(),
    "LNST hợp nhất của VJC năm 2023": set(),
    "Doanh thu VJC 2023 báo cáo riêng": {"separate"},
    "Chênh lệch doanh thu năm 2020 của công ty mẹ CTCP Vincom Retail và công ty mẹ "
    "Tổng Công ty Phát triển Đô thị Kinh Bắc là bao nhiêu triệu đồng?": {"separate"},
    "Tổng tiền trả trước cho người bán ngắn hạn của công ty mẹ PC1 cuối năm 2023 "
    "là bao nhiêu triệu đồng?": {"separate"},
    "Tổng giá trị hàng tồn kho của công ty mẹ HUT vào cuối năm 2024 là bao nhiêu?": {"separate"},
}


def read_entries(path: Path) -> list:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_entries(path: Path, data) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                    encoding="utf-8", newline="\n")


def node(entries: list, node_id: str) -> dict:
    return next(e for e in entries if e["id"] == node_id)


def edit(file: str, change):
    """An edit of one metrics YAML file: change(entries) mutates the parsed list in place."""
    def apply(metrics: Path, semantic: Path) -> None:
        path = metrics / file
        entries = read_entries(path)
        change(entries)
        write_entries(path, entries)
    return apply


def load_edited(*edits) -> SemanticLayer:
    with tempfile.TemporaryDirectory() as tmp:
        metrics, semantic = Path(tmp) / "metrics", Path(tmp) / "semantic"
        shutil.copytree(METRICS_DIR, metrics)
        shutil.copytree(SEMANTIC_DIR, semantic)
        for apply in edits:
            apply(metrics, semantic)
        return SemanticLayer.load(metrics, semantic, registry=LAYER.entities,
                                  templates=LAYER.templates)


def fye(text: str):
    def apply(metrics: Path, semantic: Path) -> None:
        (semantic / "fiscal_year_ends.yaml").write_text(text, encoding="utf-8", newline="\n")
    return apply


def add_alias(file: str, node_id: str, alias: str):
    return edit(file, lambda entries: node(entries, node_id)["aliases"].append(alias))


def add_derived(**entry):
    return edit("derived.yaml", lambda entries: entries.append(entry))


class SemanticLayerTest(unittest.TestCase):
    def test_f3_bank_parent_share_is_inapplicable(self):
        match = LAYER.resolve_metric("lợi nhuận sau thuế thuộc cổ đông công ty mẹ", "bank")
        self.assertEqual(match, MetricMatch("inapplicable", "profit_after_tax_parent_share", None))
        self.assertNotEqual(match.node_id, "profit_after_tax")

    def test_f9_labels_are_recognized(self):
        vocabulary = LAYER.metric_vocabulary()
        self.assertEqual({t.id for t in vocabulary}, LAYER.metric_ids())
        for template in ("corporate", "bank"):
            for leaf in LAYER.tree.leaves(template):
                with self.subTest(template=template, id=leaf.id):
                    self.assertIn(leaf.id, LAYER.find_metrics(leaf.label_vi))
        for term in vocabulary:
            for label in term.labels:
                with self.subTest(id=term.id, label=label):
                    self.assertIn(term.id, LAYER.find_metrics(label))
        self.assertTrue({"days_inventory", "roe", "roa", "loan_to_deposit"} <= LAYER.metric_ids())

    def test_inapplicable_for_corporate_only_term(self):
        self.assertEqual(LAYER.resolve_metric("hàng tồn kho", "bank").status, "inapplicable")

    def test_unrecognized(self):
        self.assertEqual(LAYER.resolve_metric("chỉ tiêu lạ", "corporate").status, "unrecognized")
        self.assertEqual(LAYER.resolve_id("no_such_id", "corporate").status, "unrecognized")

    def test_resolve_id_inapplicable(self):
        # `inventories` is the corporate-only "Hàng tồn kho" leaf (verified 2026-11-27).
        self.assertEqual(LAYER.resolve_id("inventories", "bank").status, "inapplicable")
        self.assertEqual(LAYER.resolve_id("inventories", "corporate"),
                         MetricMatch("matched", "inventories", None))

    def test_canonical_id_not_recognized_in_text(self):
        self.assertEqual(LAYER.find_metrics("net_revenue của VNM"), set())
        self.assertIn("roe", LAYER.find_metrics("roe của VNM"))

    def test_longest_first_and_spans(self):
        text = "Doanh thu thuần và LNST"
        mentions = LAYER.metric_mentions(text)
        folded = fold_text(text)
        self.assertEqual([m.node_id for m in mentions], ["net_revenue", "profit_after_tax"])
        self.assertLess(mentions[0].start, mentions[1].start)
        self.assertEqual(folded[mentions[0].start:mentions[0].end], "doanh thu thuan")
        self.assertEqual(folded[mentions[1].start:mentions[1].end], "lnst")
        self.assertEqual(LAYER.metric_phrase_pattern().sub("|", folded), "| va |")

    def test_terms_are_folded_from_nfd_and_case(self):
        nfd = unicodedata.normalize("NFD", "Tỷ Lệ Thử")
        layer = load_edited(add_alias("corporate_leaves.yaml", "inventories", nfd))
        self.assertIn("inventories", layer.find_metrics("tỷ lệ thử"))
        with self.assertRaises((SemanticError, TreeError)) as caught:
            load_edited(add_alias("corporate_leaves.yaml", "inventories", "LNST"))
        self.assertIn("LNST", str(caught.exception))

    def test_is_metric_term(self):
        self.assertTrue(LAYER.is_metric_term("CFO"))
        self.assertTrue(LAYER.is_metric_term("cfo"))
        self.assertFalse(LAYER.is_metric_term("VNM"))

    def test_is_metric_term_is_whole_term_only(self):
        # A constituent word of a term ("thu" in "doanh thu", "eps" in "eps cơ bản") is no term.
        for token in ("SAN", "TIN", "VON", "thu", "EPS"):
            with self.subTest(token=token):
                self.assertFalse(LAYER.is_metric_term(token))
        for token in ("LNST", "ROE", "EBIT"):  # complete aliases in the shipped YAML
            with self.subTest(token=token):
                self.assertIn(fold_text(token), LAYER._terms)
                self.assertTrue(LAYER.is_metric_term(token))

    def test_scope_equivalence_with_today(self):
        for phrase, expected in TODAY_SCOPES.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(LAYER.find_scopes(phrase), expected)
        self.assertEqual(LAYER.scope_terms(), {
            "consolidated": ("hop nhat",),
            "separate": ("rieng le", "bao cao rieng", "cong ty me")})

    def test_period_support_delegates(self):
        self.assertEqual(LAYER.period_support(None, "VNM", 2023), "supported")
        self.assertEqual(LAYER.period_support("30/09/2017", "HSG", 2017), "unverified")
        layer = load_edited(fye('HSG:\n  2017: "09-30"\n'))
        self.assertEqual(layer.period_support("30/09/2017", "HSG", 2017), "supported")
        self.assertEqual(layer.period_support("31/12/2017", "HSG", 2017), "unsupported")

    def test_states_annual(self):
        self.assertTrue(LAYER.states_annual("Còn cả năm 2023 thì sao?"))
        self.assertFalse(LAYER.states_annual("Còn năm 2023 thì sao?"))
        self.assertEqual(LAYER.mask_annual("con ca nam 2023"), "con   2023")

    def test_layer_holds_no_history(self):
        forbidden = {"history", "qa_history", "turns", "plan"}
        for name, member in inspect.getmembers(SemanticLayer, callable):
            if name.startswith("_"):
                continue
            with self.subTest(method=name):
                params = set(inspect.signature(member).parameters)
                self.assertFalse(params & forbidden, params)
        self.assertFalse([key for key in vars(LAYER) if "history" in key])

    def test_load_checks(self):
        first_bank_leaf = read_entries(METRICS_DIR / "bank_leaves.yaml")[0]["id"]

        def set_label(entries):
            node(entries, "inventories")["label_vi"] = "Doanh thu thuần"

        def scoped(scopes):
            return lambda entries: node(entries, "profit_after_tax").update(scope_aliases=scopes)

        def unknown_key(entries):
            node(entries, "inventories")["colour"] = "red"

        layer_cases = {
            "alias to different ids across templates":
                add_alias("bank_leaves.yaml", first_bank_leaf, "hàng tồn kho"),
            "label equal to another node's alias": edit("corporate_leaves.yaml", set_label),
            "plain and scoped alias of one node":
                edit("bank_leaves.yaml",
                     scoped({"consolidated": ["lợi nhuận/(lỗ) sau thuế tndn"]})),
            "alias token equal to a ticker": add_alias("corporate_leaves.yaml", "inventories", "vnm"),
            "unknown scope in scope_aliases":
                edit("corporate_leaves.yaml", scoped({"quarterly": ["lnst quý thử"]})),
            "FYE entry for an unknown ticker": fye('ZZZZ:\n  2017: "09-30"\n'),
            "FYE ticker not written as the registry ticker": fye('hsg:\n  2017: "09-30"\n'),
        }
        for name, change in layer_cases.items():
            with self.subTest(case=name):
                with self.assertRaises(SemanticError):
                    load_edited(change)

        tree_cases = {
            "unknown key": edit("corporate_leaves.yaml", unknown_key),
            "unknown reference": add_derived(
                id="bad_ref", label_vi="Chỉ tiêu thử", aliases=["chỉ tiêu thử"],
                templates=["corporate"], dimension="money", formulas=["no_such_leaf"]),
            "cycle": lambda m, s: (
                add_derived(id="cyc_a", label_vi="Chu kỳ a", aliases=["chu kỳ a"],
                            templates=["corporate"], dimension="money", formulas=["cyc_b"])(m, s),
                add_derived(id="cyc_b", label_vi="Chu kỳ b", aliases=["chu kỳ b"],
                            templates=["corporate"], dimension="money", formulas=["cyc_a"])(m, s)),
            "unit mismatch": add_derived(
                id="bad_unit", label_vi="Chỉ tiêu thử", aliases=["chỉ tiêu thử"],
                templates=["corporate"], dimension="ratio", formulas=["net_revenue"]),
            "duplicate alias within a template":
                add_alias("corporate_leaves.yaml", "inventories", "doanh thu thuần"),
        }
        for name, change in tree_cases.items():
            with self.subTest(case=name):
                with self.assertRaises(TreeError):
                    load_edited(change)

    def test_load_error_names_file_id_and_reason(self):
        first_bank_leaf = read_entries(METRICS_DIR / "bank_leaves.yaml")[0]["id"]
        with self.assertRaises(SemanticError) as caught:
            load_edited(add_alias("bank_leaves.yaml", first_bank_leaf, "hàng tồn kho"))
        message = str(caught.exception)
        self.assertIn("bank_leaves.yaml", message)
        self.assertIn(first_bank_leaf, message)
        self.assertIn("hang ton kho", message)
        self.assertIn("inventories", message)

    def test_check_summary_and_main_error(self):
        summary = check_module.check()
        for word in ("corporate", "bank", "terms", "scopes", "fiscal year-end"):
            self.assertIn(word, summary)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(check_module, "check", side_effect=SemanticError("x.yaml: id: bad")):
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(check_module.main(), 1)
        self.assertIn("x.yaml: id: bad", err.getvalue())

    def test_f1_bare_doanh_thu_maps_to_net_revenue(self):
        self.assertEqual(LAYER.resolve_metric("doanh thu", "corporate"),
                         MetricMatch("matched", "net_revenue", None))

    def test_f2_scoped_alias_implies_scope(self):
        for template in ("corporate", "bank"):
            with self.subTest(template=template):
                self.assertEqual(LAYER.resolve_metric("LNST hợp nhất", template),
                                 MetricMatch("matched", "profit_after_tax", "consolidated"))

    def test_plain_lnst_implies_no_scope(self):
        self.assertIsNone(LAYER.resolve_metric("LNST", "corporate").implied_scope)


if __name__ == "__main__":
    unittest.main()
