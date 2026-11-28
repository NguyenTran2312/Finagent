"""Wires the real components into a ReasoningAgent (spec §6). Heavy modules load lazily."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from config.settings import ParaphraseSettings
from src.agent.agent import ReasoningAgent
from src.agent.llm import CountingLlm, LlmUnavailable
from src.agent.types import AgentConfig
from src.extraction.extractor import CellLocator, LeafExtractor
from src.extraction.report_store import SqliteReportStore
from src.extraction.retrieval import TableRetriever
from src.query_paraphrase.paraphraser import QueryParaphraser
from src.query_paraphrase.schemas import QueryPlan
from src.semantic import SemanticLayer, default_layer


# Opened retrievers are shared by every agent: a new AgentConfig (slider, toggle) must not reload
# BGE-M3. Keyed by the arguments that identify the index; guarded so sessions open it once.
# The instance is shared across Streamlit sessions and its internal LRU cache is not thread-safe:
# acceptable for this single-user demo only.
_RETRIEVERS: dict[tuple, object] = {}
_RETRIEVERS_LOCK = threading.Lock()


def _shared_retriever(db: Path, bm25_dir: Path, chroma_dir: Path | None, mode: str):
    key = (str(db), str(bm25_dir), None if chroma_dir is None else str(chroma_dir), mode)
    with _RETRIEVERS_LOCK:
        if key not in _RETRIEVERS:
            from src.retrieval.table_retriever import open_table_retriever

            _RETRIEVERS[key] = open_table_retriever(db, bm25_dir, chroma_dir=chroma_dir, mode=mode)
        return _RETRIEVERS[key]


def reset_retriever_cache() -> None:
    with _RETRIEVERS_LOCK:
        _RETRIEVERS.clear()


def build_agent(
    config: AgentConfig,
    *,
    llm: CountingLlm,
    db: Path,
    bm25_dir: Path,
    chroma_dir: Path | None,
    retriever_wrapper: Callable[[TableRetriever], TableRetriever] | None = None,
    semantic: SemanticLayer | None = None,
    paraphrase_settings: ParaphraseSettings | None = None,
) -> ReasoningAgent:
    """``retriever_wrapper`` (e.g. a call counter) wraps the shared retriever for this agent only.

    ``semantic`` (None: the process-cached default layer) is the one layer the paraphraser and the
    agent share, so both experimental systems read identical metric, scope and period definitions.
    ``paraphrase_settings`` is given to the paraphraser (None: it resolves them from the
    environment itself, as before).
    """
    semantic = semantic if semantic is not None else default_layer()
    if config.default_scope not in semantic.scope_terms():
        raise ValueError(f"default_scope {config.default_scope!r} is not a scope of the semantic layer")
    store = SqliteReportStore(db)
    tree, templates = semantic.tree, semantic.templates
    paraphraser = QueryParaphraser(lambda prompt: llm(prompt, QueryPlan), provider_errors=(LlmUnavailable,),
                                   semantic=semantic, settings=paraphrase_settings)
    def retriever():
        if config.retriever_mode == "none":
            return None
        shared = _shared_retriever(db, bm25_dir, chroma_dir, config.retriever_mode)
        return shared if retriever_wrapper is None else retriever_wrapper(shared)

    def extractor_factory(locator: CellLocator | None) -> LeafExtractor:
        return LeafExtractor(store, tree, templates, fallback=locator, retriever=retriever())

    return ReasoningAgent(paraphraser, tree, templates, extractor_factory, llm, config, semantic=semantic)
