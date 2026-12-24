"""Data-team pre-commit check: `python -m src.semantic.check` loads the semantic layer and
prints a summary, or prints the load error and exits 1."""
import sys
from pathlib import Path

from src.calculation.metric_tree import DEFAULT_METRICS_DIR, TEMPLATES
from src.preprocess.cleaner import fold_text
from src.semantic.layer import DEFAULT_SEMANTIC_DIR, SemanticLayer


def check(metrics_dir: Path = DEFAULT_METRICS_DIR, semantic_dir: Path = DEFAULT_SEMANTIC_DIR) -> str:
    layer = SemanticLayer.load(metrics_dir, semantic_dir)
    vocabulary = layer.metric_vocabulary()
    terms = {fold_text(text) for term in vocabulary
             for text in (*term.labels, *term.aliases, *(a for a, _ in term.scoped_aliases))}
    lines = [f"nodes {template}: {sum(template in t.templates for t in vocabulary)}"
             for template in TEMPLATES]
    lines += [f"recognition terms: {len(terms)}",
              f"scopes: {len(layer.dimensions.scopes)}",
              f"fiscal year-end entries: "
              f"{sum(len(years) for years in layer.fiscal_year_ends.values())}"]
    return "\n".join(lines)


def main() -> int:
    try:
        summary = check()
    except (ValueError, OSError) as exc:
        print(f"semantic check failed: {exc}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
