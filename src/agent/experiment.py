"""Advanced RAG vs Agentic RAG: paired configurations and one evaluation record per question.

Both systems run the same ``ReasoningAgent`` pipeline (paraphrase and decompose → metric mapping
→ metadata-filtered hybrid BM25 + dense retrieval, RRF, cross-encoder rerank → leaf extraction
with the LLM cell locator → solution program → sandbox → verification gates → cited answer) with
the same models, indexes, prompts and retrieval parameters. They differ only in ``ADAPTIVE_FIELDS``:

- ``advanced_rag``: one plan, data gathered once from the plan's metrics (metric-tree leaves,
  including prior-year balances of the formulas), one solution program; any failure is final.
- ``agentic_rag``: plan repair with validator feedback, data gathering driven by the solution's
  declared needs, and solution repair with sandbox/gate feedback.

Counters here only observe calls; they never change what a system does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from config.settings import ORCHESTRATOR_POLICIES, OrchestratorConfig
from src.agent.answer import format_value
from src.agent.llm import DEFAULT_MODEL, CountingLlm, StructuredLlm
from src.agent.types import AgentConfig, AgentRun
from src.extraction.retrieval import RankedTable, TableRetriever

SYSTEMS = ("advanced_rag", "agentic_rag")
ADAPTIVE_SYSTEMS = ("fixed_adaptive_rag", "dynamic_agentic_rag")  # orchestrated: config.settings
ALL_SYSTEMS = SYSTEMS + ADAPTIVE_SYSTEMS
ADAPTIVE_FIELDS = ("max_plan_repairs", "max_repairs", "max_gather_rounds")
_LOG = logging.getLogger(__name__)

# Every field not in ADAPTIVE_FIELDS is identical for both systems (checked in tests).
_SHARED = AgentConfig(retriever_mode="hybrid_rerank", locator_enabled=True, max_locator_calls=6,
                      default_scope="consolidated")
_ADAPTIVE: dict[str, dict[str, int]] = {
    "advanced_rag": {"max_plan_repairs": 0, "max_repairs": 0, "max_gather_rounds": 0},
    "agentic_rag": {"max_plan_repairs": 1, "max_repairs": 3, "max_gather_rounds": 2},
    "fixed_adaptive_rag": {"max_plan_repairs": 1, "max_repairs": 3, "max_gather_rounds": 2},
    "dynamic_agentic_rag": {"max_plan_repairs": 1, "max_repairs": 3, "max_gather_rounds": 2},
}


def experiment_config(system: str) -> AgentConfig:
    if system not in _ADAPTIVE:
        raise ValueError(f"system must be one of {ALL_SYSTEMS}, got {system!r}")
    return dataclasses.replace(_SHARED, **_ADAPTIVE[system])


def shared_fields(config: AgentConfig) -> dict[str, object]:
    """The config fields both systems must agree on."""
    return {f.name: getattr(config, f.name) for f in dataclasses.fields(config)
            if f.name not in ADAPTIVE_FIELDS}


# --- observers ------------------------------------------------------------------------------
class StageCounter:
    """Structured LLM wrapper counting calls per reply schema (QueryPlan, MetricChoices,
    PointerAnswer, SolutionDraft), failed calls included.

    With ``usage`` it also attributes provider-reported tokens to the schema, from TokenUsage
    snapshots taken around each call (a runner calls the LLM sequentially). ``tokens`` maps the
    schema to running sums ``[calls, input, output, reported, unreported, errors]``; missing usage is
    never estimated. ``call_log`` keeps one row per call (plan P14): ``schema``, ``input_tokens``,
    ``output_tokens`` (None without ``usage``) and ``complete`` (no response without usage and no
    error, as in ``_tokens_by_stage``; False without ``usage``).
    """

    def __init__(self, inner: StructuredLlm, usage: TokenUsage | None = None):
        self._inner = inner
        self._usage = usage
        self.counts: Counter[str] = Counter()
        self.tokens: dict[str, list[int]] = {}
        self.call_log: list[dict[str, object]] = []

    def __call__(self, prompt, schema):
        name = schema.__name__
        self.counts[name] += 1
        before = self._usage.snapshot() if self._usage is not None else None
        try:
            return self._inner(prompt, schema)
        finally:
            row = self.tokens.setdefault(name, [0] * 6)
            row[0] += 1
            entry: dict[str, object] = {"schema": name, "input_tokens": None, "output_tokens": None,
                                        "complete": False}
            if before is not None:
                delta = [after_value - before_value
                         for after_value, before_value in zip(self._usage.snapshot(), before)]
                for index, value in enumerate(delta, 1):
                    row[index] += value
                entry.update(input_tokens=delta[0], output_tokens=delta[1],
                             complete=delta[3] == 0 and delta[4] == 0)
            self.call_log.append(entry)


class RetrievalCounter:
    """``build_agent(retriever_wrapper=...)``: counts ``rank`` calls of every wrapped retriever and
    logs each call's ranked chunk ids (``ranked`` is None and ``error`` the class name when the
    call raised)."""

    def __init__(self):
        self.calls = 0
        self.log: list[dict[str, object]] = []

    def __call__(self, inner: TableRetriever) -> TableRetriever:
        return _CountedRetriever(inner, self)


class _CountedRetriever:
    def __init__(self, inner: TableRetriever, counter: RetrievalCounter):
        self._inner = inner
        self._counter = counter
        self.mode = inner.mode

    def rank(self, ticker, scope, report_year, leaf) -> tuple[RankedTable, ...]:
        self._counter.calls += 1  # failed calls count too
        entry: dict[str, object] = {"ticker": ticker, "scope": scope, "report_year": report_year,
                                    "leaf_id": getattr(leaf, "id", None), "ranked": None}
        self._counter.log.append(entry)
        try:
            ranked = self._inner.rank(ticker, scope, report_year, leaf)
        except Exception as error:
            entry["error"] = type(error).__name__
            raise
        entry["ranked"] = [item.chunk_id for item in sorted(ranked, key=lambda item: item.rank)]
        return ranked


class TokenUsage(BaseCallbackHandler):
    """LangChain callback summing provider-reported tokens; never estimates missing usage."""

    def __init__(self):
        super().__init__()
        self.input_tokens = 0
        self.output_tokens = 0
        self.reported = 0  # LLM responses that carried usage
        self.unreported = 0  # LLM responses without usage
        self.errors = 0  # LLM calls that raised (their usage, if any, is unknown)

    def on_llm_end(self, response, **kwargs) -> None:
        usage = _usage(response)
        if usage is None:
            self.unreported += 1
            return
        self.reported += 1
        self.input_tokens += usage[0]
        self.output_tokens += usage[1]

    def on_llm_error(self, error, **kwargs) -> None:
        self.errors += 1

    def snapshot(self) -> tuple[int, int, int, int, int]:
        return self.input_tokens, self.output_tokens, self.reported, self.unreported, self.errors


def _usage(response) -> tuple[int, int] | None:
    found = False
    tokens_in = tokens_out = 0
    for generations in getattr(response, "generations", None) or ():
        for generation in generations:
            meta = getattr(getattr(generation, "message", None), "usage_metadata", None)
            if meta:
                found = True
                tokens_in += int(meta.get("input_tokens", 0))
                tokens_out += int(meta.get("output_tokens", 0))
    if found:
        return tokens_in, tokens_out
    usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    if "prompt_tokens" in usage or "completion_tokens" in usage:
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    return None


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens; supplied by the caller (no price list is built in)."""

    input_per_mtok: Decimal
    output_per_mtok: Decimal

    def __post_init__(self) -> None:
        for value in (self.input_per_mtok, self.output_per_mtok):
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError("prices must be finite Decimals >= 0")


def token_record(before: Sequence[int], after: Sequence[int],
                 pricing: Pricing | None) -> dict[str, object] | None:
    """Per-question token use from two TokenUsage snapshots; None when no response reported usage.

    ``complete`` is False when some LLM response had no usage or a call raised, so totals are a
    lower bound; the cost is then not estimated.
    """
    tokens_in, tokens_out, reported, unreported, errors = (a - b for a, b in zip(after, before))
    if reported == 0:
        return None
    complete = unreported == 0 and errors == 0
    cost = None
    if pricing is not None and complete:
        cost = str((tokens_in * pricing.input_per_mtok + tokens_out * pricing.output_per_mtok)
                   / Decimal(1_000_000))
    return {"input": tokens_in, "output": tokens_out, "total": tokens_in + tokens_out,
            "complete": complete, "responses_without_usage": unreported, "failed_calls": errors,
            "estimated_cost_usd": cost}


# --- record ---------------------------------------------------------------------------------
def _answer_record(run: AgentRun) -> dict[str, object] | None:
    answer = run.answer
    if answer is None:
        return None
    value = answer.value
    if answer.kind == "quantity":
        value = {"value": str(value.value), "dimension": str(value.dimension)}
    return {"kind": answer.kind, "value": value, "unit": answer.unit, "display": format_value(answer)}


def run_record(run: AgentRun, *, question_id, question: str, system: str, config: AgentConfig,
               model: str, retrieval_calls: int | None, llm_calls_by_stage: Mapping[str, int] | None,
               tokens: dict[str, object] | None,
               retrieval: Sequence[Mapping[str, object]] = ()) -> dict[str, object]:
    """JSON-serializable record of one run. Nothing here is computed from ground truth.

    ``retrieval``: the run's retriever calls with their ranked chunk ids (RetrievalCounter.log).

    An adaptive run (``run.orchestration`` set) also gets ``orchestration`` (plan P7), and plan P8a:
    gather rounds are its ``gather`` actions, and attempts are its distinct SolutionDraft numbers, each
    with the outcome and problems of that draft's last execution (re-runs keep the draft's number).
    """
    solves = [e.data for e in run.events if e.kind == "solve"]
    gathers = [e for e in run.events if e.kind == "gather"]
    record = {
        "id": question_id,
        "system": system,
        "model": model,
        "config": dataclasses.asdict(config),
        "question": question,
        "status": run.status,
        "reason": run.reason,
        "text": run.text,
        "answer": _answer_record(run),
        "sources": [{"chunk_id": s.chunk_id, "doc_id": s.doc_id, "page": s.page,
                     "row_label": s.row_label, "column_header": s.column_header,
                     "raw_text": s.raw_text, "unit_text": s.unit_text} for s in run.sources],
        "retrieval": [dict(call) for call in retrieval],
        "evidence": [{"leaf_id": l.leaf_id, "ticker": l.ticker, "year": l.year, "scope": l.scope,
                      "outcome": l.outcome, "reason": l.reason,
                      "value": None if l.value is None else str(l.value), "chunk_id": l.chunk_id,
                      "doc_id": l.doc_id, "page": l.page, "row_label": l.row_label, "tool": l.tool}
                     for l in run.evidence],
        "calculation": {"code": solves[-1]["code"] if solves else None, "attempts": len(solves)},
        # An answer exists only when the sandbox ran and every gate passed (solver contract).
        "verification": {"passed": run.status == "answered",
                         "attempts": [{"number": s["number"], "outcome": s["outcome"],
                                       "problems": list(s["problems"])} for s in solves]},
        "telemetry": {"seconds": run.seconds, "llm_calls": run.llm_calls,
                      "llm_calls_by_stage": None if llm_calls_by_stage is None else dict(llm_calls_by_stage),
                      "retrieval_calls": retrieval_calls,
                      "solver_gather_rounds": max(len(gathers) - 1, 0),
                      "tokens": tokens},
    }
    if run.orchestration is None:  # Advanced and legacy: unchanged
        return record
    orchestration = json.loads(json.dumps(run.orchestration, allow_nan=False))  # plain JSON data
    last: dict[int, Mapping[str, object]] = {}  # each SolutionDraft number's last execution (P8)
    for data in solves:
        last[data["number"]] = data
    record["calculation"]["attempts"] = len(last)
    record["verification"]["attempts"] = [{"number": number, "outcome": data["outcome"],
                                           "problems": list(data["problems"])}
                                          for number, data in sorted(last.items())]
    record["telemetry"]["solver_gather_rounds"] = orchestration["used"]["gathers"]
    record["orchestration"] = orchestration
    return record


# --- manifest -------------------------------------------------------------------------------
# 3: adds ``paraphrase``, the planner settings the runtime paraphraser uses. A version-2 manifest
# lacks them, so it cannot vouch for the planner of the run it describes.
# 4: adds ``orchestrator``, the OrchestratorConfig an adaptive arm's agent and runner use, null for
# Advanced and legacy (spec §9.1, §10.5); read back by ``config.settings.recorded_orchestrator_config``.
MANIFEST_VERSION = 4


def _planner_settings(settings):
    """``settings`` itself, or the planner settings resolved now (defaults < environment)."""
    if settings is not None:
        return settings
    from config.settings import load_paraphrase_settings

    return load_paraphrase_settings()


def _orchestrator_settings(system: str, given: OrchestratorConfig | None) -> OrchestratorConfig | None:
    """``given`` itself, or the orchestrator config of ``system`` resolved now (defaults < environment;
    None for an unorchestrated system, whose environment is not read).

    ``given`` must be ``system``'s own config: an OrchestratorConfig that the strict manifest reader
    accepts for ``system`` (exact types, bounds, the system's policy); an unorchestrated system takes
    none. Raises ValueError otherwise.
    """
    from config.settings import load_orchestrator_config, recorded_orchestrator_config

    if given is None:
        return load_orchestrator_config(system)
    if system not in ADAPTIVE_SYSTEMS:
        raise ValueError(f"{system} has no orchestrator, got {given!r}")
    if not isinstance(given, OrchestratorConfig):
        raise ValueError(f"{system}: orchestrator must be an OrchestratorConfig, not {type(given).__name__}")
    try:
        recorded_orchestrator_config({"system": system, "orchestrator": given.model_dump()})
    except ValueError as error:
        raise ValueError(f"the given orchestrator is not {system}'s: {error}") from None
    return given


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True,
                          check=True, timeout=30).stdout.strip()


def _git_state(repo_root: Path) -> dict[str, object]:
    """HEAD commit, whether tracked files differ from it, and whether unignored untracked files
    exist; None values when git is unavailable."""
    try:
        return {"commit": _git(repo_root, "rev-parse", "HEAD"),
                "dirty": bool(_git(repo_root, "status", "--porcelain", "--untracked-files=no")),
                "untracked": bool(_git(repo_root, "ls-files", "--others", "--exclude-standard"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "untracked": None}


def clean_tree_problems(repo_root: Path) -> list[str]:
    """Why ``repo_root`` is not a clean tree for an official run; ``[]`` when it is.

    Ignored paths (outputs/, data/databases/, data/indexes/) do not count.
    """
    try:
        _git(repo_root, "rev-parse", "HEAD")
        lines = _git(repo_root, "status", "--porcelain", "--untracked-files=all").splitlines()
    except (OSError, subprocess.SubprocessError):
        return ["git unavailable"]
    problems = []
    if any(not line.startswith("??") for line in lines):
        problems.append("tracked changes")
    if any(line.startswith("??") for line in lines):
        problems.append("untracked files")
    return problems


def _file_identity(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_manifest(system: str, *, model: str, temperature: float | None, seed: int | None,
                 pricing: Pricing | None, questions: Path, db: Path, bm25_dir: Path,
                 chroma_dir: Path, repo_root: Path, bm25_name: str = "bm25-table",
                 semantic=None, official: bool = False,
                 paraphrase_settings=None, orchestrator: OrchestratorConfig | None = None) -> dict[str, object]:
    """Everything a run's records depend on. Large files (corpus, BM25 pickle) are identified by
    size and mtime, not hashed; the question file and the BM25 manifest are hashed.

    ``semantic`` is the SemanticLayer the agent uses (None: the process-cached default);
    ``official`` marks a clean-tree benchmark run. ``paraphrase_settings`` is the
    ParaphraseSettings the agent's paraphraser uses (None: resolved now from the environment);
    ``orchestrator`` the OrchestratorConfig of an adaptive system (None: resolved now from the
    environment; an unorchestrated system records null). Pass the manifest to
    ``open_runner(manifest=...)``, which gives the paraphraser and the agent exactly these.
    """
    config = experiment_config(system)
    orchestrator = _orchestrator_settings(system, orchestrator)
    import inspect

    from config.settings import DENSE_MODEL_NAME, RERANK_MODEL_NAME, RRF_CONSTANT
    from src.agent.llm import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT
    from src.query_paraphrase.prompts import vocabulary_block
    from src.retrieval.table_retriever import open_table_retriever  # import-light module
    from src.semantic import default_layer
    from src.semantic.layer import SEMANTIC_FINGERPRINT_VERSION

    semantic = semantic if semantic is not None else default_layer()
    planner = _planner_settings(paraphrase_settings)
    defaults = inspect.signature(open_table_retriever).parameters
    bm25_manifest = bm25_dir / f"{bm25_name}.json"
    return {
        "manifest_version": MANIFEST_VERSION,
        "system": system,
        "config": dataclasses.asdict(config),
        "llm": {"provider": "openai", "model": model, "timeout": DEFAULT_TIMEOUT,
                "max_retries": DEFAULT_MAX_RETRIES, "temperature": temperature, "seed": seed},
        "pricing": None if pricing is None else {"input_per_mtok": str(pricing.input_per_mtok),
                                                 "output_per_mtok": str(pricing.output_per_mtok)},
        "code": {**_git_state(repo_root), "official": official},
        "semantic": {"fingerprint": semantic.fingerprint, "version": SEMANTIC_FINGERPRINT_VERSION,
                     "vocabulary_chars": len(vocabulary_block(semantic))},
        "paraphrase": planner.model_dump(),
        "orchestrator": None if orchestrator is None else orchestrator.model_dump(),
        "dataset": {"path": str(questions.resolve()), "sha256": _sha256(questions)},
        "corpus": _file_identity(db),
        "bm25": {"name": bm25_name,
                 "manifest_sha256": _sha256(bm25_manifest) if bm25_manifest.is_file() else None,
                 "pickle": _file_identity(bm25_dir / f"{bm25_name}.pkl")},
        "chroma": {"path": str(chroma_dir.resolve()), "name": chroma_dir.name},
        "retrieval": {"k": defaults["k"].default, "depth": defaults["depth"].default,
                      "fp16": defaults["fp16"].default, "rrf_constant": RRF_CONSTANT},
        "models": {"embedding": DENSE_MODEL_NAME, "reranker": RERANK_MODEL_NAME},
    }


def _canonical(value: object) -> str:
    """Canonical JSON: the form ids are hashed over, and the one recorded values are compared in
    (Python equality would take ``True`` for 1 and ``0.0`` for 0)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def manifest_id(manifest: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical(manifest).encode("utf-8")).hexdigest()


_OMITTED = object()  # an open_runner sampling argument not passed (None is an explicit "unset")


def _bind_to_manifest(manifest, *, system: str, config: AgentConfig, model: str, semantic,
                      settings, given_id: str | None, temperature=_OMITTED, seed=_OMITTED,
                      orchestrator: OrchestratorConfig | None = None):
    """``(planner settings, manifest id, temperature, seed, orchestrator config)`` for a ``system``
    runner bound to ``manifest``.

    Its ``orchestrator`` block must meet ``recorded_orchestrator_config`` (checked right after the
    version, before any equality check); it is the config the runner and its agent use, so a bound
    runner never reads the environment (``orchestrator``, when given, must be an OrchestratorConfig
    equal to it as canonical JSON, and is then returned itself).

    The manifest must describe this runner: its system, its config (``experiment_config(system)``),
    its model and its semantic fingerprint, compared as canonical JSON. ``temperature`` and ``seed``
    are the manifest's ``llm`` values (which must be recorded, possibly null); one passed explicitly,
    None included, must equal the recorded value as canonical JSON. Its planner settings must
    meet ``recorded_paraphrase_settings``; they are the paraphraser's, so a bound runner never reads
    the environment (``settings``, when given, must be ParaphraseSettings equal to them in value and
    type). ``given_id``, when given, must be the manifest's id. Raises ValueError otherwise.
    """
    from config.settings import ParaphraseSettings, recorded_paraphrase_settings

    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be the run manifest mapping")
    try:
        computed = manifest_id(manifest)
    except (TypeError, ValueError) as error:
        raise ValueError(f"the manifest is not JSON data: {error}") from None
    version = manifest.get("manifest_version")
    if type(version) is not int or version != MANIFEST_VERSION:
        raise ValueError(f"manifest version {version!r} cannot bind a runner: version {MANIFEST_VERSION} "
                         "manifests record the planner settings and the orchestrator")
    from config.settings import recorded_orchestrator_config

    try:
        block = recorded_orchestrator_config(manifest)
    except ValueError as error:
        raise ValueError(f"the manifest cannot vouch for its orchestrator: {error}") from None
    if orchestrator is not None:
        if not isinstance(orchestrator, OrchestratorConfig):
            raise ValueError(f"the given orchestrator must be an OrchestratorConfig, not {type(orchestrator).__name__}")
        if block is None or _canonical(orchestrator.model_dump()) != _canonical(block.model_dump()):
            raise ValueError(f"orchestrator {orchestrator.model_dump()} differs from the manifest's "
                             f"{None if block is None else block.model_dump()}")
    llm = manifest.get("llm")
    entry = manifest.get("semantic")
    for name, recorded, actual in (
            ("system", manifest.get("system"), system),
            ("config", manifest.get("config"), dataclasses.asdict(config)),
            ("model", llm.get("model") if isinstance(llm, Mapping) else None, model),
            ("semantic fingerprint", entry.get("fingerprint") if isinstance(entry, Mapping) else None,
             semantic.fingerprint)):
        if _canonical(recorded) != _canonical(actual):
            raise ValueError(f"the manifest's {name} {recorded!r} is not this runner's {actual!r}")
    sampling = {}
    for name, given in (("temperature", temperature), ("seed", seed)):
        if not isinstance(llm, Mapping) or name not in llm:
            raise ValueError(f"the manifest records no {name} ('llm.{name}')")
        if given is not _OMITTED and _canonical(given) != _canonical(llm[name]):
            raise ValueError(f"{name} {given!r} contradicts the manifest's {llm[name]!r}")
        sampling[name] = llm[name]
    try:
        planner = recorded_paraphrase_settings(manifest.get("paraphrase"))
    except ValueError as error:
        raise ValueError(f"the manifest cannot vouch for its planner: {error}") from None
    if settings is not None:
        try:
            if not isinstance(settings, ParaphraseSettings):
                raise ValueError(f"must be ParaphraseSettings, not {type(settings).__name__}")
            given = recorded_paraphrase_settings(settings.model_dump())
        except ValueError as error:
            raise ValueError(f"the given planner settings are invalid: {error}") from None
        if _canonical(given.model_dump()) != _canonical(planner.model_dump()):
            raise ValueError(f"planner settings {given.model_dump()} differ from the manifest's "
                             f"{planner.model_dump()}")
    if given_id is not None and given_id != computed:
        raise ValueError(f"manifest_id {given_id!r} is not the given manifest's id {computed}")
    planner = settings if settings is not None else planner
    return planner, computed, sampling["temperature"], sampling["seed"], (
        orchestrator if orchestrator is not None else block)


# --- runner ---------------------------------------------------------------------------------
class ExperimentRunner:
    """One system, one opened agent; ``run`` returns one record per question (sequential use).

    An exception the agent does not turn into a run becomes an error record that keeps the
    calls made before it (the exception message is never kept: it may carry secrets).

    ``orchestrator`` is given exactly for the adaptive systems, with the system's own policy (spec
    §9.1); it discriminates adaptive records. Their records carry ``orchestrator`` (the config block)
    and ``telemetry.locator_calls`` (spec R8-A1: the agent's authoritative ``locator_calls``, read
    after ``run`` returns or raises; anything but an int >= 0 raises, chained to the agent's
    exception when there was one), in the run and the error path. An adaptive error record also
    carries ``orchestration`` (P7): the agent's public question snapshot ``orchestration``, read after
    ``run`` raises; null when the run raised before the question state existed, and anything but
    null or a P7 mapping raises (chained to the agent's exception). ``last_calls``: this question's
    per-call usage rows (plan P14), set by every ``run``.
    """

    def __init__(self, system: str, agent, *, config: AgentConfig, model: str, stages: StageCounter,
                 retrieval: RetrievalCounter, usage: TokenUsage | None, pricing: Pricing | None = None,
                 manifest_id: str | None = None, semantic_fingerprint: str | None = None,
                 orchestrator: OrchestratorConfig | None = None):
        if orchestrator is not None and not isinstance(orchestrator, OrchestratorConfig):
            raise TypeError(f"orchestrator must be an OrchestratorConfig, got {type(orchestrator).__name__}")
        if (orchestrator is not None) != (system in ADAPTIVE_SYSTEMS):
            raise ValueError(f"{system}: an orchestrator is given exactly for the adaptive systems "
                             f"{ADAPTIVE_SYSTEMS}")
        if orchestrator is not None and orchestrator.policy != ORCHESTRATOR_POLICIES[system]:
            raise ValueError(f"{system}: orchestrator policy {orchestrator.policy!r} is not the system's "
                             f"{ORCHESTRATOR_POLICIES[system]!r}")
        self.system, self.config, self.model, self.manifest_id = system, config, model, manifest_id
        self.semantic_fingerprint = semantic_fingerprint
        self.orchestrator = orchestrator
        self.last_calls: list[dict[str, object]] = []
        self._agent, self._stages, self._retrieval = agent, stages, retrieval
        self._usage, self._pricing = usage, pricing

    def run(self, question_id, question: str, qa_history=()) -> dict[str, object]:
        stages_before, retrieval_before = Counter(self._stages.counts), self._retrieval.calls
        tokens_before = {name: list(row) for name, row in self._stages.tokens.items()}
        log_before, calls_before = len(self._retrieval.log), len(self._stages.call_log)
        usage_before = self._usage.snapshot() if self._usage is not None else None
        started = time.perf_counter()
        run = failure = None
        try:
            run = self._agent.run(question, qa_history)
        except Exception as error:
            _LOG.exception("agent run failed for id %s", question_id)  # traceback on the log only
            failure = error
        seconds = time.perf_counter() - started
        self.last_calls = [dict(row) for row in self._stages.call_log[calls_before:]]
        locator_calls = None
        if self.orchestrator is not None:
            locator_calls = getattr(self._agent, "locator_calls", _ABSENT)
            if type(locator_calls) is not int or locator_calls < 0:
                shown = "no counter" if locator_calls is _ABSENT else repr(locator_calls)
                raise RuntimeError(f"{self.system}: the agent reported no valid locator_calls ({shown}); an "
                                   "adaptive record needs the authoritative count") from failure
            if run is None:  # the agent raised: P7 comes from its public question snapshot (Task 13 review F1)
                snapshot = getattr(self._agent, "orchestration", _ABSENT)
                if snapshot is not None and not (isinstance(snapshot, Mapping) and set(snapshot) == _P7_KEYS):
                    shown = ("no snapshot" if snapshot is _ABSENT else sorted(snapshot)
                             if isinstance(snapshot, Mapping) else type(snapshot).__name__)
                    raise RuntimeError(f"{self.system}: the agent reported no valid orchestration snapshot "
                                       f"({shown}); an adaptive error record needs its P7 record") from failure
        if run is not None and (run.orchestration is not None) != (self.orchestrator is not None):
            raise RuntimeError(f"{self.system}: the agent's run {'lacks' if run.orchestration is None else 'has'} "
                               "an orchestration record; the agent does not match this runner's system")
        stages = dict(sorted((self._stages.counts - stages_before).items()))
        retrieval_calls = self._retrieval.calls - retrieval_before
        retrieval = self._retrieval.log[log_before:]
        tokens = (None if self._usage is None
                  else token_record(usage_before, self._usage.snapshot(), self._pricing))
        by_stage = (None if self._usage is None
                    else _tokens_by_stage(tokens_before, self._stages.tokens))
        if run is None:
            record = error_record(question_id=question_id, question=question, system=self.system,
                                  config=self.config, model=self.model, error=failure, seconds=seconds)
            record["telemetry"].update(llm_calls=sum(stages.values()), llm_calls_by_stage=stages,
                                       retrieval_calls=retrieval_calls, tokens=tokens)
            record["retrieval"] = [dict(call) for call in retrieval]
            if self.orchestrator is not None:  # plain JSON data; null: no question state existed
                record["orchestration"] = (None if snapshot is None
                                           else json.loads(json.dumps(snapshot, allow_nan=False)))
        else:
            record = run_record(run, question_id=question_id, question=question, system=self.system,
                                config=self.config, model=self.model, retrieval_calls=retrieval_calls,
                                llm_calls_by_stage=stages, tokens=tokens, retrieval=retrieval)
        record["telemetry"]["tokens_by_stage"] = by_stage
        record["manifest_id"] = self.manifest_id
        record["semantic_fingerprint"] = self.semantic_fingerprint
        if self.orchestrator is not None:
            record["telemetry"]["locator_calls"] = locator_calls
            record["orchestrator"] = self.orchestrator.model_dump()
        return record


_ABSENT = object()  # an agent without a ``locator_calls`` or ``orchestration`` attribute
_P7_KEYS = frozenset({"decisions", "plans", "used", "reasks", "initial_retrieval_calls"})  # plan P7


def _tokens_by_stage(before: Mapping[str, Sequence[int]],
                     after: Mapping[str, Sequence[int]]) -> dict[str, dict[str, object]]:
    """This question's per-schema token sums (``StageCounter.tokens`` deltas); ``complete`` is
    False when a response had no usage or a call raised, so the sums are then a lower bound."""
    out: dict[str, dict[str, object]] = {}
    for name in sorted(after):
        calls, tokens_in, tokens_out, _reported, unreported, errors = (
            a - b for a, b in zip(after[name], before.get(name, [0] * 6)))
        if calls:
            out[name] = {"calls": calls, "input_tokens": tokens_in, "output_tokens": tokens_out,
                         "complete": unreported == 0 and errors == 0}
    return out


def open_runner(system: str, *, db: Path, bm25_dir: Path, chroma_dir: Path | None,
                model: str = DEFAULT_MODEL, temperature: float | None = _OMITTED,
                seed: int | None = _OMITTED,
                pricing: Pricing | None = None, manifest_id: str | None = None,
                llm: StructuredLlm | None = None, build: Callable | None = None,
                semantic=None, paraphrase_settings=None,
                manifest: Mapping[str, object] | None = None,
                orchestrator: OrchestratorConfig | None = None) -> ExperimentRunner:
    """Open the real components for ``system``. ``llm`` replaces the OpenAI client (no token
    usage is then reported); ``build`` replaces ``build_agent`` (tests). ``semantic`` is the one
    SemanticLayer shared with the agent and recorded in every record (None: the default).

    Provenance-bound (``manifest`` given, as run_experiment.py does): the manifest must describe
    this runner (system, config, model, semantic fingerprint), the records carry its id, the
    paraphraser gets its planner settings and the LLM client its temperature and seed (when those
    arguments are omitted; given ones, None included, must equal the manifest's); any
    contradiction, including a ``paraphrase_settings`` or ``manifest_id`` that disagrees, or a
    manifest without valid planner settings, is a ValueError raised before the LLM client or the
    agent is built. A ``manifest_id`` without its ``manifest`` is refused. Standalone (neither
    given, exploratory use): ``paraphrase_settings`` or, if None, the settings resolved now from
    the environment, and an omitted ``temperature`` or ``seed`` is None (provider default). Either
    way the paraphraser never re-reads the environment later.

    The orchestrator config follows the same rule (plan P2a): bound, the manifest's validated
    ``orchestrator`` block (a given ``orchestrator`` must equal it); standalone, ``orchestrator`` or,
    if None, the config resolved now from the environment. For an adaptive system that one object
    builds its ``AdaptiveAgent`` (with ``retrieval_calls`` reading this runner's retrieval counter,
    plan P13) and is the runner's ``orchestrator``; Advanced and legacy have none, and their
    ``build`` gets neither keyword."""
    config = experiment_config(system)
    if semantic is None:
        from src.semantic import default_layer

        semantic = default_layer()
    if manifest is not None:
        paraphrase_settings, manifest_id, temperature, seed, orchestrator = _bind_to_manifest(
            manifest, system=system, config=config, model=model, semantic=semantic,
            settings=paraphrase_settings, given_id=manifest_id, temperature=temperature, seed=seed,
            orchestrator=orchestrator)
    elif manifest_id is not None:
        raise ValueError("manifest_id binds the runner to a run manifest: pass that manifest too")
    else:
        paraphrase_settings = _planner_settings(paraphrase_settings)
        orchestrator = _orchestrator_settings(system, orchestrator)
        temperature = None if temperature is _OMITTED else temperature
        seed = None if seed is _OMITTED else seed
    if config.retriever_mode in ("hybrid", "hybrid_rerank") and chroma_dir is None:
        raise ValueError(f"{config.retriever_mode} retrieval needs a Chroma index directory")
    usage = None
    if llm is None:
        from src.agent.llm import openai_llm

        usage = TokenUsage()
        llm = openai_llm(model, callbacks=[usage], temperature=temperature, seed=seed)
    if build is None:
        from src.agent.factory import build_agent as build
    stages, retrieval = StageCounter(llm, usage), RetrievalCounter()
    adaptive = ({} if system not in ADAPTIVE_SYSTEMS
                else {"orchestrator": orchestrator, "retrieval_calls": lambda: retrieval.calls})
    agent = build(config, llm=CountingLlm(stages), db=db, bm25_dir=bm25_dir, chroma_dir=chroma_dir,
                  retriever_wrapper=retrieval, semantic=semantic, paraphrase_settings=paraphrase_settings,
                  **adaptive)
    return ExperimentRunner(system, agent, config=config, model=model, stages=stages,
                            retrieval=retrieval, usage=usage, pricing=pricing, manifest_id=manifest_id,
                            semantic_fingerprint=semantic.fingerprint, orchestrator=orchestrator)


def error_record(*, question_id, question: str, system: str, config: AgentConfig, model: str,
                 error: BaseException, seconds: float) -> dict[str, object]:
    """Record for an exception the agent did not turn into a run (the message is never kept:
    it may carry secrets)."""
    return {"id": question_id, "system": system, "model": model, "config": dataclasses.asdict(config),
            "question": question, "status": "error", "reason": f"exception:{type(error).__name__}",
            "text": None, "answer": None, "sources": [], "evidence": [], "calculation": None,
            "verification": None, "telemetry": {"seconds": seconds}}
