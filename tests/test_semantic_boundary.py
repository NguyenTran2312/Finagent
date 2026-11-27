import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_fresh(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=REPO_ROOT,
                          capture_output=True, text=True, timeout=120)


class SemanticBoundaryTests(unittest.TestCase):
    def test_import_semantic_loads_no_planner_or_agent(self):
        result = run_fresh(
            "import sys, src.semantic, src.semantic.entities\n"
            "prefixes = ('src.query_paraphrase', 'src.agent', 'src.retrieval', 'src.main',"
            " 'config.settings')\n"
            "print(sorted(n for n in sys.modules if n.startswith(prefixes)))\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")

    def test_import_query_paraphrase_first_loads_semantic(self):
        result = run_fresh(
            "import src.query_paraphrase; import sys; "
            "assert 'src.semantic.entities' in sys.modules")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("ImportError", result.stderr)

    def test_old_entities_path_first(self):
        result = run_fresh("import src.query_paraphrase.entities")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_both_orders(self):
        for code in ("import src.semantic; import src.query_paraphrase",
                     "import src.query_paraphrase; import src.semantic"):
            with self.subTest(code=code):
                result = run_fresh(code)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_old_path_reexports_identical_objects(self):
        result = run_fresh(
            "import src.query_paraphrase.entities as old\n"
            "import src.semantic.entities as new\n"
            "for name in ('EntityRegistry', 'FINANCE_ACRONYMS', 'CSV_HEADER'):\n"
            "    assert getattr(old, name) is getattr(new, name), name\n")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_check_cli_exits_zero(self):
        result = subprocess.run([sys.executable, "-X", "utf8", "-m", "src.semantic.check"],
                                cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("corporate", result.stdout)


if __name__ == "__main__":
    unittest.main()
