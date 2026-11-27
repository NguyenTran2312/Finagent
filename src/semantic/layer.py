"""Stateless semantic-layer facade: metric recognition and resolution, scopes, period support.

The layer holds no conversation, history or plan state. Every method is a function of its
arguments and of the definitions loaded at construction. Load errors raise at startup; there is no
fallback and no partial load.
"""
import functools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.calculation.metric_tree import (
    DEFAULT_METRICS_DIR,
    TEMPLATES,
    LeafDef,
    MetricTree,
    Template,
)
from src.extraction.templates import TickerTemplates, load_ticker_templates
from src.preprocess.cleaner import fold_text
from src.semantic import dimensions as _dimensions
from src.semantic.dimensions import (
    Dimensions,
    PeriodSupport,
    load_dimensions,
    load_fiscal_year_ends,
)
from src.semantic.entities import EntityRegistry

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEMANTIC_DIR = _ROOT / "config" / "semantic"
DEFAULT_COMPANIES_CSV = _ROOT / "data" / "code_stock.csv"
DIMENSIONS_FILE = "dimensions.yaml"
FISCAL_YEAR_ENDS_FILE = "fiscal_year_ends.yaml"

_NEVER = re.compile(r"(?!x)x")


class SemanticError(ValueError):
    """The semantic definitions are inconsistent; the message names the file, id and reason."""


@dataclass(frozen=True)
class MetricMatch:
    status: Literal["matched", "inapplicable", "unrecognized"]
    node_id: str | None
    implied_scope: str | None


@dataclass(frozen=True)
class MetricMention:
    node_id: str
    implied_scope: str | None
    start: int
    end: int


@dataclass(frozen=True)
class MetricTerm:
    id: str
    templates: tuple[str, ...]
    labels: tuple[str, ...]
    aliases: tuple[str, ...]
    scoped_aliases: tuple[tuple[str, str], ...]
    descriptions: tuple[str, ...]


@dataclass(frozen=True)
class _Origin:
    file: str
    template: str
    node_id: str
    scope: str | None


def _whole_words(terms) -> re.Pattern:
    ordered = sorted(terms, key=len, reverse=True)
    if not ordered:
        return _NEVER
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in ordered) + r")(?!\w)")


def _distinct(values) -> tuple:
    return tuple(dict.fromkeys(values))


class SemanticLayer:
    def __init__(self, tree: MetricTree, entities: EntityRegistry, templates: TickerTemplates,
                 dimensions: Dimensions,
                 fiscal_year_ends: dict[str, dict[int, tuple[int, int]]]):
        self.tree = tree
        self.entities = entities
        self.templates = templates
        self.dimensions = dimensions
        self.fiscal_year_ends = fiscal_year_ends
        self._nodes = {t: tuple(tree._nodes(t)) for t in TEMPLATES}
        self._ids = frozenset(n.id for t in TEMPLATES for n in self._nodes[t])
        self._terms = self._build_term_index()
        self._check_fiscal_year_ends()
        self._pattern = _whole_words(self._terms)
        self._words = frozenset(w for term in self._terms for w in term.split())
        self._scope_terms = {s.id: tuple(fold_text(a) for a in s.aliases)
                             for s in dimensions.scopes}
        self._scope_patterns = tuple((scope, _whole_words(terms))
                                     for scope, terms in self._scope_terms.items())

    # ---- construction -------------------------------------------------
    @classmethod
    def load(cls, metrics_dir: Path = DEFAULT_METRICS_DIR,
             semantic_dir: Path = DEFAULT_SEMANTIC_DIR,
             registry: EntityRegistry | None = None,
             templates: TickerTemplates | None = None) -> "SemanticLayer":
        semantic_dir = Path(semantic_dir)
        tree = MetricTree.load(Path(metrics_dir))
        dims = load_dimensions(semantic_dir / DIMENSIONS_FILE)
        fyes = load_fiscal_year_ends(semantic_dir / FISCAL_YEAR_ENDS_FILE)
        if registry is None:
            registry = EntityRegistry.from_csv(DEFAULT_COMPANIES_CSV)
        if templates is None:
            templates = load_ticker_templates()
        return cls(tree, registry, templates, dims, fyes)

    def _file(self, template: str, node) -> str:
        if isinstance(node, LeafDef):
            return self.tree._file("leaf", template, node.id)
        return self.tree._file("derived", node.id)

    def _build_term_index(self) -> dict[str, tuple[str, str | None]]:
        """Load checks 1-3: one (id, scope) per folded term across templates, no ticker word,
        known scopes only."""
        known_scopes = {s.id for s in self.dimensions.scopes}
        terms: dict[str, tuple[str, str | None]] = {}
        origins: dict[str, _Origin] = {}
        for template in TEMPLATES:
            for node in self._nodes[template]:
                file = self._file(template, node)
                entries = [(node.label_vi, None), *((a, None) for a in node.aliases)]
                for scope, aliases in node.scope_aliases:
                    if scope not in known_scopes:
                        raise SemanticError(
                            f"{file}: {node.id}: unknown scope {scope!r} in scope_aliases "
                            f"(known: {sorted(known_scopes)}, from {DIMENSIONS_FILE})")
                    entries += [(a, scope) for a in aliases]
                for written, scope in entries:
                    term = fold_text(written)
                    if not term:
                        raise SemanticError(
                            f"{file}: {node.id}: recognition term {written!r} is empty after folding")
                    value = (node.id, scope)
                    previous = terms.get(term)
                    if previous is None:
                        self._check_ticker_words(file, node.id, term)
                        terms[term] = value
                        origins[term] = _Origin(file, template, node.id, scope)
                        continue
                    if previous == value:
                        continue
                    other = origins[term]
                    if previous[0] == node.id:
                        reason = (f"recognition term {term!r} has an ambiguous scope: {scope!r} "
                                  f"here but {other.scope!r} in {other.file} [{other.template}] "
                                  "(None means a plain alias or label)")
                    else:
                        reason = (f"recognition term {term!r} maps to {node.id!r} here but to "
                                  f"{other.node_id!r} in {other.file} [{other.template}]")
                    raise SemanticError(f"{file}: {node.id}: {reason}")
        return terms

    def _check_ticker_words(self, file: str, node_id: str, term: str) -> None:
        for word in term.split():
            if self.entities.company_name(word) is not None:
                raise SemanticError(
                    f"{file}: {node_id}: recognition term {term!r} contains the word {word!r}, "
                    f"which is the registry ticker {word.upper()}")

    def _check_fiscal_year_ends(self) -> None:
        """Load check 4: every fiscal year-end ticker is a registry ticker, written as such."""
        for ticker in self.fiscal_year_ends:
            if ticker != ticker.strip().upper() or self.entities.company_name(ticker) is None:
                raise SemanticError(
                    f"{FISCAL_YEAR_ENDS_FILE}: {ticker}: ticker is not a registry ticker "
                    "(tickers are written upper-case, as in the registry)")

    # ---- metrics ------------------------------------------------------
    def metric_ids(self) -> frozenset[str]:
        return self._ids

    def metric_vocabulary(self) -> list["MetricTerm"]:
        by_id: dict[str, list[tuple[str, object]]] = {}
        for template in TEMPLATES:
            for node in self._nodes[template]:
                by_id.setdefault(node.id, []).append((template, node))
        vocabulary = []
        for node_id in sorted(by_id):
            pairs = by_id[node_id]
            nodes = [n for _, n in pairs]
            vocabulary.append(MetricTerm(
                id=node_id,
                templates=_distinct(t for t, _ in pairs),
                labels=_distinct(n.label_vi for n in nodes),
                aliases=_distinct(a for n in nodes for a in n.aliases),
                scoped_aliases=_distinct((a, scope) for n in nodes
                                         for scope, group in n.scope_aliases for a in group),
                descriptions=_distinct(n.description for n in nodes if n.description)))
        return vocabulary

    def metric_mentions(self, text: str) -> tuple[MetricMention, ...]:
        return tuple(MetricMention(*self._terms[m.group()], m.start(), m.end())
                     for m in self._pattern.finditer(fold_text(text)))

    def find_metrics(self, text: str) -> set[str]:
        return {m.node_id for m in self.metric_mentions(text)}

    def resolve_metric(self, text: str, template: Template) -> MetricMatch:
        mentions = self.metric_mentions(text)
        if not mentions:
            return MetricMatch("unrecognized", None, None)
        first = mentions[0]
        if not self.tree.applies(first.node_id, template):
            return MetricMatch("inapplicable", first.node_id, None)
        return MetricMatch("matched", first.node_id, first.implied_scope)

    def resolve_id(self, metric_id: str, template: Template) -> MetricMatch:
        if metric_id not in self._ids:
            return MetricMatch("unrecognized", None, None)
        if not self.tree.applies(metric_id, template):
            return MetricMatch("inapplicable", metric_id, None)
        return MetricMatch("matched", metric_id, None)

    def metric_phrase_pattern(self) -> re.Pattern:
        return self._pattern

    def is_metric_term(self, token: str) -> bool:
        return fold_text(token) in self._words

    # ---- scopes -------------------------------------------------------
    def scope_terms(self) -> dict[str, tuple[str, ...]]:
        return dict(self._scope_terms)

    def find_scopes(self, text: str) -> set[str]:
        masked = self._pattern.sub(" ", fold_text(text))
        return {scope for scope, pattern in self._scope_patterns if pattern.search(masked)}

    # ---- periods ------------------------------------------------------
    def period_support(self, period: str | None, ticker: str | None,
                       year: int | None) -> PeriodSupport:
        return _dimensions.period_support(period, ticker, year, annual=self.dimensions.annual,
                                          fiscal_year_ends=self.fiscal_year_ends)

    def states_annual(self, text: str) -> bool:
        folded = fold_text(text)
        return self.mask_annual(folded) != folded

    def mask_annual(self, folded: str) -> str:
        return self.dimensions.annual.mask_explicit(folded)


@functools.lru_cache(maxsize=1)
def default_layer() -> SemanticLayer:
    return SemanticLayer.load()
