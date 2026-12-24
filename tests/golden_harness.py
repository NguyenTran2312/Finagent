"""Golden regression harness: Advanced RAG and legacy ``agentic_rag`` recorded at d735b2c (spec §11.1, §11.2).

Each scenario runs one question through an ``ExperimentRunner`` without a manifest and keeps what
§11.1 stores: the canonical record (without ``telemetry.seconds``), the ``(schema, prompt)``
sequence of every LLM call and the retrieval log. The agent is wired as ``build_agent`` wires it
(one runtime semantic layer shared by the paraphraser and the agent), with an in-memory report
store, scripted LLM replies and, where a scenario needs one, a stub retriever. No model, GPU,
database or network is used.

``golden_manifest`` builds ``run_manifest`` over fixture inputs; ``scorer_case`` scores synthetic
historical runs with ``scripts/score_experiment.py``. Input paths of both live under a temporary
root and are normalized by ``normalize_paths`` in the listed fields only (plan call P17).

Goldens are written only when ``FINAGENT_RECORD_GOLDENS=1``, and an existing golden is never
overwritten.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from config.settings import OrchestratorConfig, ParaphraseSettings
from src.agent.adaptive import AdaptiveAgent
from src.agent.agent import ReasoningAgent
from src.agent.experiment import (
    ADAPTIVE_SYSTEMS,
    ExperimentRunner,
    Pricing,
    RetrievalCounter,
    StageCounter,
    TokenUsage,
    experiment_config,
    manifest_id,
    run_manifest,
)
from src.agent.llm import CountingLlm, LlmUnavailable
from src.agent.metrics import MetricChoice, MetricChoices
from src.agent.policy import FixedPolicy, LlmPolicy
from src.agent.solver import NeedModel
from src.extraction.extractor import LeafExtractor
from src.extraction.llm_fallback import CellPointer, PointerAnswer
from src.extraction.retrieval import TableRetrievalError
from src.query_paraphrase import QATurn, QueryParaphraser, QueryPlan
from src.semantic import default_layer
from tests.agent_fixtures import ScriptedLlm
from tests.extraction_fixtures import InMemoryReportStore, record
from tests.test_agent_experiment import (
    BAD_YEAR_PLAN,
    CHANGE_CODE,
    CHANGE_PLAN,
    CODE_2022,
    INTEREST_2022,
    INTEREST_2023,
    LOOKUP_PLAN,
    Q_CHANGE,
    Q_LOOKUP,
    Q_ROE,
    ROE_CODE,
    ROE_NEED,
    ROE_PLAN,
    _UsageStub,
    draft,
    roe_store,
)
from tests.test_extraction_extractor import default_store, doc, is_rows, is_table, store_of
from tests.test_extraction_retrieval import FakeRetriever, base_store, ranked
from tests.test_query_validation import plan, sq
from tests.test_score_experiment import ISCLOSE, PLANNER, gold, money, ratio, score, unanswerable
from tests.test_score_experiment import record as scored_record

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = PROJECT_ROOT / "tests" / "fixtures" / "goldens"
RECORD_ENV = "FINAGENT_RECORD_GOLDENS"
MODEL = "golden-model"
LAYER_KIND = "runtime"
INPUTS = "<inputs>"


@dataclass(frozen=True)
class Scenario:
    question: str
    qa_history: tuple
    replies: tuple
    store: InMemoryReportStore
    retriever: object | None
    usage: bool | None  # None: no TokenUsage; True / False: _UsageStub with or without usage


def _scenario(question, *replies, store=None, retriever=None, qa_history=(), usage=None) -> Scenario:
    return Scenario(question, tuple(qa_history), tuple(replies),
                    store if store is not None else default_store(), retriever, usage)


_AGENTIC_DRAFTS = 4
_NOTE_ROWS = [["", "", "2023 VND", "2022 VND"], ["", "Lãi tiền gửi ngân hàng", "120.000.000", "90.000.000"]]


def _locator_store() -> InMemoryReportStore:
    return store_of((doc("VJC23C", 2023), [is_table("VJC23C", is_rows(2023, interest=False)),
                                          record("VJC23C", 2, 30, _NOTE_ROWS, kind="note")]))


def _pointer(row: int, col: int, table: str = "T1") -> PointerAnswer:
    return PointerAnswer(status="found", pointer=CellPointer(table_ref=table, row_idx=row, col_idx=col))


_NOT_PRESENT = PointerAnswer(status="not_present", pointer=None)
_INTEREST_ROW = 4

Q_FACTS_MISSING = "Chi phí lãi vay năm 2021 của VJC là bao nhiêu tỷ đồng?"
FACTS_MISSING_PLAN = QueryPlan.model_validate(plan(
    Q_FACTS_MISSING,
    sq(ticker="VJC", year=2021, metric="interest_expense", metric_text="chi phí lãi vay", unit="tỷ đồng")))
CODE_2021 = 'def solution():\n    return answer(fact("interest_expense", "VJC", 2021), "ty")\n'
INTEREST_2021 = NeedModel(node_id="interest_expense", ticker="VJC", year=2021)

Q_UNMAPPED = "Chỉ số hạnh phúc của VJC năm 2023 là bao nhiêu?"
UNMAPPED_PLAN = QueryPlan.model_validate(plan(Q_UNMAPPED, sq(ticker="VJC", year=2023, metric_text="chỉ số hạnh phúc")))
NO_CHOICE = MetricChoices(choices=[MetricChoice(subquery_id="q1")])

Q_CLARIFY = "Còn năm 2023 của công ty đó?"
CLARIFY_HISTORY = (QATurn(question="Doanh thu VJC và HPG năm 2022?"),)
CLARIFY_PLAN = QueryPlan.model_validate(
    plan(Q_CLARIFY, sq(ticker="VJC", year=2023, metric="net_revenue", refs={"ticker": 0, "metric": 0})))

Q_SKIPPED = "Hệ số thanh toán nhanh, hệ số nợ vay trên vốn chủ sở hữu và ROA của VJC năm 2023 là bao nhiêu?"
SKIPPED_PLAN = QueryPlan.model_validate(plan(
    Q_SKIPPED,
    sq("q1", ticker="VJC", year=2023, metric="quick_ratio"),
    sq("q2", ticker="VJC", year=2023, metric="borrowings_to_equity"),
    sq("q3", ticker="VJC", year=2023, metric="roa")))
SKIPPED_CODE = 'def solution():\n    return answer(metric("quick_ratio", "VJC", 2023), "times")\n'
SKIPPED_DRAFT = draft(code=SKIPPED_CODE, value="1", unit="times",
                      needs=(NeedModel(node_id="quick_ratio", ticker="VJC", year=2023),))


def _next_year_store() -> InMemoryReportStore:
    return store_of((doc("VJC24C", 2024), [is_table("VJC24C", is_rows(2024, "(9)", "(1.383.641.245.573)"))]))


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "lookup": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, draft()),
    "change": lambda: _scenario(Q_CHANGE, CHANGE_PLAN, draft(code=CHANGE_CODE, value="-566.612950291",
                                                             needs=(INTEREST_2023, INTEREST_2022))),
    "roe": lambda: _scenario(Q_ROE, ROE_PLAN, draft(code=ROE_CODE, value="10", unit="percent", needs=(ROE_NEED,)),
                             store=roe_store()),
    "plan_invalid": lambda: _scenario(Q_LOOKUP, BAD_YEAR_PLAN, BAD_YEAR_PLAN),
    "data_not_gathered": lambda: _scenario(
        Q_LOOKUP, LOOKUP_PLAN, *[draft(code=CODE_2022, needs=(INTEREST_2022,))] * _AGENTIC_DRAFTS),
    "gates_failed": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, *[draft(value="5")] * _AGENTIC_DRAFTS),
    "retriever_found": lambda: _scenario(
        Q_LOOKUP, LOOKUP_PLAN, draft(), store=base_store(),
        retriever=FakeRetriever({(2023, "interest_expense"): ranked("VJC23C:table:1")})),
    "retriever_table_error": lambda: _scenario(
        Q_LOOKUP, LOOKUP_PLAN, draft(), store=base_store(), retriever=FakeRetriever(error=TableRetrievalError("x"))),
    "retriever_unknown_chunk": lambda: _scenario(
        Q_LOOKUP, LOOKUP_PLAN, draft(), store=base_store(),
        retriever=FakeRetriever({(2023, "interest_expense"): ranked("XYZ:table:9", "VJC23C:table:1")})),
    "locator_found": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, _pointer(_INTEREST_ROW, 3), draft(),
                                       store=_locator_store()),
    "locator_rejected": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, _pointer(2, 3),
                                          *[draft()] * _AGENTIC_DRAFTS, store=_locator_store()),
    "locator_fallback_error": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, LlmUnavailable("TimeoutError"),
                                                *[draft()] * _AGENTIC_DRAFTS, store=_locator_store()),
    "locator_skipped": lambda: _scenario(Q_SKIPPED, SKIPPED_PLAN, *[_NOT_PRESENT] * 6,
                                         *[SKIPPED_DRAFT] * _AGENTIC_DRAFTS, store=_locator_store()),
    "next_year_fallback": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, draft(value="-1383.64"),
                                            store=_next_year_store()),
    "usage_reported": lambda: _scenario(Q_UNMAPPED, UNMAPPED_PLAN, NO_CHOICE, usage=True),
    "usage_missing": lambda: _scenario(Q_UNMAPPED, UNMAPPED_PLAN, NO_CHOICE, usage=False),
    "exception": lambda: _scenario(Q_LOOKUP, LOOKUP_PLAN, RuntimeError("secret")),
    "facts_missing": lambda: _scenario(Q_FACTS_MISSING, FACTS_MISSING_PLAN,
                                       *[draft(code=CODE_2021, value="-1", needs=(INTEREST_2021,))] * _AGENTIC_DRAFTS),
    "metric_unmapped": lambda: _scenario(Q_UNMAPPED, UNMAPPED_PLAN, NO_CHOICE),
    "clarify": lambda: _scenario(Q_CLARIFY, CLARIFY_PLAN, qa_history=CLARIFY_HISTORY),
    "llm_unavailable": lambda: _scenario(Q_LOOKUP, LlmUnavailable("TimeoutError")),
}


class RecordingLlm:
    def __init__(self, inner):
        self._inner = inner
        self.calls: list[tuple[str, str]] = []

    def __call__(self, prompt, schema):
        self.calls.append((schema.__name__, prompt))
        return self._inner(prompt, schema)


class _ReportingLlm:
    def __init__(self, inner, usage: TokenUsage, report: bool):
        self._inner, self._stub = inner, _UsageStub(usage, report=report)

    def __call__(self, prompt, schema):
        self._stub(prompt, schema)
        return self._inner(prompt, schema)


def reasoning_agent(system: str, llm: CountingLlm, store, retriever) -> ReasoningAgent:
    layer = default_layer()
    paraphraser = QueryParaphraser(lambda prompt: llm(prompt, QueryPlan), provider_errors=(LlmUnavailable,),
                                   semantic=layer, settings=ParaphraseSettings())

    def extractor_factory(locator):
        return LeafExtractor(store, layer.tree, layer.templates, fallback=locator, retriever=retriever)

    return ReasoningAgent(paraphraser, layer.tree, layer.templates, extractor_factory, llm,
                          experiment_config(system), semantic=layer)


# The orchestrator of each adaptive arm, as literal objects (no environment read).
FIXTURE_ORCHESTRATOR = {
    "fixed_adaptive_rag": OrchestratorConfig(policy="python_default", max_replans=1, max_reasks=1),
    "dynamic_agentic_rag": OrchestratorConfig(policy="llm", max_replans=1, max_reasks=1),
}


def adaptive_agent(system: str, llm: CountingLlm, store, retriever) -> AdaptiveAgent:
    """``reasoning_agent``'s wiring with ``AdaptiveAgent``, ``FIXTURE_ORCHESTRATOR[system]`` and the Fixed policy."""
    if FIXTURE_ORCHESTRATOR[system].policy != "python_default":
        raise ValueError(f"{system}: adaptive_agent builds the Fixed arm; the llm policy (Task 12) is dynamic_agent's")
    return _adaptive(system, llm, store, retriever, FixedPolicy())


def dynamic_agent(system: str, llm: CountingLlm, store, retriever) -> AdaptiveAgent:
    """``adaptive_agent``'s wiring for the Dynamic arm: ``LlmPolicy`` over the agent's own counted LLM (plan Task 13)."""
    orchestrator = FIXTURE_ORCHESTRATOR[system]
    if orchestrator.policy != "llm":
        raise ValueError(f"{system}: dynamic_agent builds the llm policy only")
    return _adaptive(system, llm, store, retriever, LlmPolicy(llm, orchestrator.max_reasks))


def _adaptive(system: str, llm: CountingLlm, store, retriever, policy) -> AdaptiveAgent:
    layer = default_layer()
    paraphraser = QueryParaphraser(lambda prompt: llm(prompt, QueryPlan), provider_errors=(LlmUnavailable,),
                                   semantic=layer, settings=ParaphraseSettings())

    def extractor_factory(locator):
        return LeafExtractor(store, layer.tree, layer.templates, fallback=locator, retriever=retriever)

    return AdaptiveAgent(paraphraser, layer.tree, layer.templates, extractor_factory, llm,
                         experiment_config(system), FIXTURE_ORCHESTRATOR[system], semantic=layer, policy=policy)


# The default ``build`` of each adaptive system; Advanced and legacy keep ``reasoning_agent``.
ADAPTIVE_BUILDS = {"fixed_adaptive_rag": adaptive_agent, "dynamic_agentic_rag": dynamic_agent}


def _json(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def run_scenario(system: str, name: str, *, build: Callable | None = None) -> dict:
    scenario = SCENARIOS[name]()
    build = build if build is not None else ADAPTIVE_BUILDS.get(system, reasoning_agent)
    recording = RecordingLlm(ScriptedLlm(*scenario.replies))
    usage = None if scenario.usage is None else TokenUsage()
    inner = recording if usage is None else _ReportingLlm(recording, usage, scenario.usage)
    stages, retrieval = StageCounter(inner, usage), RetrievalCounter()
    retriever = None if scenario.retriever is None else retrieval(scenario.retriever)
    agent = build(system, CountingLlm(stages), scenario.store, retriever)
    # Adaptive systems only: the runner gets the very orchestrator object the agent was built with (plan M2).
    adaptive = {"orchestrator": FIXTURE_ORCHESTRATOR[system]} if system in ADAPTIVE_SYSTEMS else {}
    runner = ExperimentRunner(system, agent, config=experiment_config(system), model=MODEL, stages=stages,
                              retrieval=retrieval, usage=usage, pricing=None, manifest_id=None,
                              semantic_fingerprint=default_layer().fingerprint, **adaptive)
    logger = logging.getLogger("src.agent.experiment")
    disabled, logger.disabled = logger.disabled, True
    try:
        rec = runner.run(name, scenario.question, scenario.qa_history)
    finally:
        logger.disabled = disabled
    del rec["telemetry"]["seconds"]
    return _json({"layer": LAYER_KIND, "record": rec, "calls": [list(call) for call in recording.calls],
                  "retrieval": retrieval.log})


MANIFEST_PATH_FIELDS = (("dataset", "path"), ("corpus", "path"), ("bm25", "pickle", "path"), ("chroma", "path"))
SUMMARY_PATH_FIELDS = (("gold", "path"), ("runs", "*"), ("db",))


def normalize_paths(document: Mapping, root: Path, fields: Sequence[Sequence[str]]) -> dict:
    copy = _json(document)
    prefix = str(root)

    def normalize(value):
        if isinstance(value, str) and (value == prefix or value.startswith(prefix + os.sep)):
            return INPUTS + value[len(prefix):].replace(os.sep, "/")
        return value

    def walk(node, path):
        if not isinstance(node, dict):
            return
        head, rest = path[0], path[1:]
        keys = list(node) if head == "*" else [head] if head in node else []
        for key in keys:
            if rest:
                walk(node[key], rest)
            else:
                node[key] = normalize(node[key])

    for field in fields:
        walk(copy, tuple(field))
    return copy


_MTIME_NS = 1_700_000_000_000_000_000


def _fixed(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    os.utime(path, ns=(_MTIME_NS, _MTIME_NS))
    return path


def golden_manifest(system: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        questions = _fixed(root / "questions.jsonl", '{"id": 1, "question": "Câu 1?"}\n'.encode("utf-8"))
        db = _fixed(root / "corpus.sqlite3", b"corpus stub")
        bm25 = root / "bm25"
        bm25.mkdir()
        _fixed(bm25 / "bm25-table.pkl", b"pickle stub")
        _fixed(bm25 / "bm25-table.json", b'{"document_count": 1}')
        chroma = root / "chroma"
        chroma.mkdir()
        manifest = run_manifest(system, model=MODEL, temperature=0.0, seed=7,
                                pricing=Pricing(Decimal("0.15"), Decimal("0.6")), questions=questions, db=db,
                                bm25_dir=bm25, chroma_dir=chroma, repo_root=PROJECT_ROOT,
                                semantic=default_layer(), official=False,
                                paraphrase_settings=ParaphraseSettings())
        manifest = {key: value for key, value in manifest.items() if key != "code"}
        return normalize_paths(manifest, root, MANIFEST_PATH_FIELDS)


_DOC = "VJC_2018_separate"
SCORER_RUNS = ("v3", "v2", "unmanifested")
SCORER_CASES = tuple(f"{run}_{db}" for run in SCORER_RUNS for db in ("db", "nodb"))


def _without(row: dict, *keys: str) -> dict:
    return {key: value for key, value in row.items() if key not in keys}


def _scorer_gold() -> list[dict]:
    return [
        gold(1),
        gold(2, value="21.34", unit="%", comparison=ISCLOSE, reasoning=("simple_calculation",),
             evidence=[[(43, "table")], [(44, "table")]]),
        _without(gold(3), "gold_documents", "gold_evidence", "required_evidence_groups"),
        _without(gold(4), "gold_evidence", "required_evidence_groups"),
        unanswerable(5),
    ]


def _scorer_records(fingerprint: str | None) -> list[dict]:
    def source(chunk, raw):
        return {"chunk_id": chunk, "doc_id": _DOC, "page": None, "raw_text": raw}

    by_stage = {"QueryPlan": {"calls": 1, "input_tokens": 100, "output_tokens": 10, "complete": True}}
    return [
        scored_record(1, answer=money(208253201298), sources=[source("c43", "208.253.201.298"), source("c50", "1")],
                      retrieval=[["c50", "c43"], ["c44"]], fingerprint=fingerprint, tokens_by_stage=by_stage),
        scored_record(2, answer=ratio("0.2134"), sources=[source("c43", "208.253.201.298")],
                      retrieval=[["c44", "c43"]], seconds=2.5, fingerprint=fingerprint),
        scored_record(3, answer=money(208253201299), sources=[source("c44", "208.253.201.298")],
                      fingerprint=fingerprint),
        scored_record(4, status="refused", reason="facts_missing", sources=[], seconds=4.0,
                      fingerprint=fingerprint),
        scored_record(5, answer=money(1), sources=[source("c50", "1")], fingerprint=fingerprint),
    ]


def _write_jsonl(path: Path, rows: Sequence[dict]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
                    newline="\n")
    return path


def _scorer_run(root: Path, run: str) -> Path:
    fingerprint = None if run == "unmanifested" else "f" * 64
    records = _scorer_records(fingerprint)
    path = root / f"{run}.jsonl"
    if run != "unmanifested":
        first = records[0]
        manifest = {"manifest_version": 3 if run == "v3" else 2,
                    "system": first["system"], "config": first["config"],
                    "llm": {"provider": "openai", "model": first["model"]},
                    "code": {"commit": "c" * 40, "dirty": False, "untracked": False, "official": run == "v3"},
                    "semantic": {"fingerprint": fingerprint, "version": 1, "vocabulary_chars": 1}}
        if run == "v3":
            manifest["paraphrase"] = PLANNER
        (root / f"{run}.jsonl.manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        records = [dict(row, manifest_id=manifest_id(manifest)) for row in records]
    return _write_jsonl(path, records)


def _scorer_corpus(path: Path) -> Path:
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, page_id TEXT, text TEXT)")
            conn.executemany("INSERT INTO chunks VALUES (?, ?, ?)", [
                ("c43", f"{_DOC}:page:43", "<td>Lãi tiền gửi</td><td>208.253.201.298</td>"),
                ("c44", f"{_DOC}:page:44", "<td>Lãi tiền gửi</td><td>69.917.578.051</td>"),
                ("c50", f"{_DOC}:page:50", "<td>Khác</td><td>1</td>"),
            ])
    finally:
        conn.close()
    return path


def scorer_case(case: str) -> dict:
    run, db = case.rsplit("_", 1)
    if run not in SCORER_RUNS or db not in ("db", "nodb"):
        raise KeyError(case)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        argv = ["--gold", str(_write_jsonl(root / "gold.jsonl", _scorer_gold())),
                "--run", str(_scorer_run(root, run)), "--out-dir", str(root)]
        if db == "db":
            argv += ["--db", str(_scorer_corpus(root / "corpus.sqlite3"))]
        with redirect_stdout(io.StringIO()):
            code = score.main(argv)
        if code != 0:
            raise AssertionError(f"score_experiment exited with {code}")
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        scores = [json.loads(line) for line in (root / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
        return {"summary": normalize_paths(summary, root, SUMMARY_PATH_FIELDS), "scores": scores}


def golden_path(system: str, name: str) -> Path:
    return GOLDEN_DIR / system / f"{name}.json"


def recording() -> bool:
    return os.environ.get(RECORD_ENV) == "1"


def record_golden(system: str, name: str, value) -> None:
    path = golden_path(system, name)
    if path.exists():
        raise FileExistsError(f"golden {path} exists; goldens are recorded once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                    newline="\n")


def load_golden(system: str, name: str) -> dict:
    return json.loads(golden_path(system, name).read_text(encoding="utf-8"))


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
