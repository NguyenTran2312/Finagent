"""Score run_experiment.py outputs against a ViFinQA gold file and compare two systems.

Manual script; it reads files only (no model, index or network). Run from the repository root:

    python -X utf8 scripts/score_experiment.py --gold GOLD_JSONL --run RUN_JSONL [--run RUN_JSONL ...]
        [--db CORPUS_SQLITE] [--out-dir DIR] [--allow-partial]

Scoring happens after inference: the gold file is never an input of the systems.

Answers. The system's exact answer is converted to the gold ``answer_unit`` and compared with
``gold_answer_numeric`` by the gold ``comparison`` rule (``math_isclose``, ``absolute_tolerance``,
``exact_decimal``; ``rounding`` must be ``none``). A wrong number is a wrong answer whatever the
wording. Gold rows with ``"answerable": false`` are unanswerable: abstaining is correct there.

Sources (need ``--db``, read-only). A cited fact is *grounded* when its raw cell text occurs in
the text of the chunk it cites. Retrieval is scored at page level: gold page ids
``<doc>:extracted:<printed page>:<page index>`` map to corpus pages ``<doc>:page:<page index>``;
a retrieved chunk is relevant when its page is a gold evidence page. Recall@K is the share of
the gold ``required_evidence_groups`` with a page among the top K of some retrieval call
(0 when the system made no retrieval call); Precision@K is the share of relevant chunks among
all top-K chunks of the question's calls.

Question types (multi-label, from gold fields only): ``single_hop`` (direct extraction of one
evidence group), ``multi_hop`` (several evidence groups or multi-hop conditional reasoning),
``numerical_reasoning`` (simple calculation or aggregation), ``table_reasoning`` (several
operands or evidence groups, all table evidence, one document), ``cross_document`` (several documents),
``unanswerable``.

Runs: each file holds one system's records of one manifest, without duplicate ids, whose
questions equal the gold questions; it must cover every gold id unless ``--allow-partial``.
Several runs of the same system give the consistency metrics; the first run of each of two
systems gives the paired comparison (exact McNemar test). A manifest sidecar must be of a
supported version (1–4); versions 3 and 4 record the planner settings, which must meet the runner's
contract (``config.settings.recorded_paraphrase_settings``: exactly its fields, exact types, within
bounds), and the run's system, model and config. Version 4 also records the ``orchestrator`` block,
which must meet ``config.settings.recorded_orchestrator_config`` (null for advanced_rag and
agentic_rag; the system's own OrchestratorConfig for the adaptive arms). Every record's ``system``,
``model`` and ``config`` (and, in version 4, ``orchestrator``; a missing field is null) must equal its
manifest's (as canonical JSON, so ``False`` is not 0), required from version 3 on and
checked when recorded in versions 1–2. Two or more runs (a controlled
comparison) must share one manifest version; version-3 and version-4 runs must have identical
planner settings, and adaptive version-4 runs orchestrator blocks equal except their ``policy``;
runs without planner provenance (versions 1–2, or no sidecar) compare only as exploratory runs,
never official ones. A single historical run is scored as before. Outputs (with --out-dir):
``scores.jsonl`` (one row per question and run) and ``summary.json``; Markdown is printed.

Version-4 runs (spec §10.5; versions 1–3 and runs without a manifest are scored, and their outputs
written, exactly as before). A metric whose own gold annotation is missing is unavailable (null) and
leaves its denominator, and ``available_rows`` counts the rows each such aggregate used.
``initial_recall@K`` and ``initial_precision@K`` are the retrieval metrics over the first accepted
plan's initial gather only: the first ``orchestration.initial_retrieval_calls`` retrieval-log entries
of an adaptive record, the whole log of a record without ``orchestration``, unavailable when it is
null; a malformed boundary refuses the run. A comparison of two systems adds ``paired_bootstrap``
next to ``paired``: the 95% percentile interval of the answer-accuracy difference (second system
minus first) over the answerable questions both runs scored (``--bootstrap-seed``,
``--bootstrap-resamples``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.settings import recorded_orchestrator_config, recorded_paraphrase_settings  # noqa: E402  the runner's contracts

# gold answer_unit -> (kind, dimension, scale): value in the gold unit = base value / scale.
# Ratios: the system stores 21.34 % (and 21.34 percentage points) as the ratio 0.2134.
_MONEY = {"thousand VND": 10**3, "million VND": 10**6, "billion VND": 10**9,
          "hundred billion VND": 10**11, "trillion VND": 10**12, "thousand billion VND": 10**12}
GOLD_UNITS: dict[str, tuple[str, str | None, Decimal]] = {
    **{unit: ("quantity", "money", Decimal(scale)) for unit, scale in _MONEY.items()},
    "%": ("quantity", "ratio", Decimal("0.01")),
    "percent": ("quantity", "ratio", Decimal("0.01")),
    "percentage points": ("quantity", "ratio", Decimal("0.01")),
    "times": ("quantity", "ratio", Decimal(1)),
    "shares": ("quantity", "shares", Decimal(1)),
    "count": ("count", None, Decimal(1)),
}
VERDICTS = ("correct", "wrong_value", "unit_mismatch", "not_answered", "abstained", "answered_unanswerable")
QUESTION_TYPES = ("single_hop", "multi_hop", "numerical_reasoning", "table_reasoning", "cross_document",
                  "unanswerable")
K_VALUES = (1, 3, 5, 10)


# --- gold -----------------------------------------------------------------------------------
def gold_unit(text: str) -> tuple[str, str | None, Decimal]:
    key = text.strip().replace("_", " ")
    if key not in GOLD_UNITS:
        raise ValueError(f"unknown gold answer_unit {text!r}")
    return GOLD_UNITS[key]


def answerable(gold: dict) -> bool:
    return gold.get("answerable", True) is not False


def question_types(gold: dict) -> list[str]:
    if not answerable(gold):
        return ["unanswerable"]
    reasoning = set(gold.get("reasoning_type") or ())
    groups = len(gold.get("required_evidence_groups") or ())
    documents = {d["document_id"] for d in gold.get("gold_documents") or ()}
    evidence = gold.get("gold_evidence") or ()
    types = []
    if reasoning == {"direct_extraction"} and groups <= 1:
        types.append("single_hop")
    if groups > 1 or "multi_hop_conditional" in reasoning:
        types.append("multi_hop")
    if reasoning & {"simple_calculation", "aggregation"}:
        types.append("numerical_reasoning")
    operands = len(gold.get("operands") or ())
    if (max(groups, operands) > 1 and len(documents) == 1 and evidence
            and all(e.get("modality") == "table" for e in evidence)):
        types.append("table_reasoning")
    if len(documents) > 1 or gold.get("retrieval_scope") == "multi_document":
        types.append("cross_document")
    return types or ["other"]


def corpus_page_id(gold_page_id: str) -> str:
    """``<doc>:extracted:<printed page>:<page index>`` -> ``<doc>:page:<page index>``."""
    document, kind, _printed, index = gold_page_id.rsplit(":", 3)
    if kind != "extracted" or not index.isdigit():
        raise ValueError(f"unexpected gold page id {gold_page_id!r}")
    return f"{document}:page:{index}"


def evidence_pages(gold: dict) -> tuple[set[str], list[set[str]]]:
    """All gold evidence pages, and the pages of each required evidence group."""
    by_id = {e["evidence_id"]: {corpus_page_id(p) for p in e.get("page_ids") or ()}
             for e in gold.get("gold_evidence") or ()}
    groups = [set().union(*(by_id.get(eid, set()) for eid in g.get("alternative_evidence_ids") or ()))
              for g in gold.get("required_evidence_groups") or ()]
    return set().union(*by_id.values()) if by_id else set(), groups


# --- comparison -----------------------------------------------------------------------------
def _decimal(text: object, what: str) -> Decimal:
    try:
        value = Decimal(str(text))
    except InvalidOperation:
        raise ValueError(f"{what} is not a number: {text!r}") from None
    if not value.is_finite():
        raise ValueError(f"{what} is not finite: {text!r}")
    return value


def matches(got: Decimal, gold: Decimal, rule: dict) -> bool:
    """The gold ``comparison`` rule, in exact decimal arithmetic."""
    if rule.get("rounding", "none") != "none":
        raise ValueError(f"unsupported rounding {rule.get('rounding')!r}")
    mode = rule.get("mode")
    if mode == "exact_decimal":
        return got == gold
    if mode == "absolute_tolerance":
        return abs(got - gold) <= _decimal(rule["tolerance"], "tolerance")
    if mode == "math_isclose":
        rel = _decimal(rule["relative_tolerance"], "relative_tolerance")
        absolute = _decimal(rule["absolute_tolerance"], "absolute_tolerance")
        return abs(got - gold) <= max(rel * max(abs(got), abs(gold)), absolute)
    raise ValueError(f"unsupported comparison mode {mode!r}")


def answer_in_gold_unit(answer: dict | None, unit: str) -> Decimal | None:
    """The record's answer expressed in the gold unit; None when its kind/dimension cannot be."""
    if answer is None:
        return None
    kind, dimension, scale = gold_unit(unit)
    if kind == "count":
        if answer.get("kind") != "count" or isinstance(answer.get("value"), bool):
            return None
        return _decimal(answer["value"], "answer value")
    if answer.get("kind") != "quantity":
        return None
    value = answer.get("value") or {}
    if value.get("dimension") != dimension:
        return None
    return _decimal(value.get("value"), "answer value") / scale


# --- corpus (read-only) ---------------------------------------------------------------------
class Corpus:
    """chunk id -> (page id, text) from the corpus SQLite, opened read-only."""

    def __init__(self, db: Path):
        self._conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
        self._cache: dict[str, tuple[str | None, str | None]] = {}

    def chunk(self, chunk_id: str) -> tuple[str | None, str | None]:
        if chunk_id not in self._cache:
            row = self._conn.execute("SELECT page_id, text FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
            self._cache[chunk_id] = (row[0], row[1]) if row else (None, None)
        return self._cache[chunk_id]

    def close(self) -> None:
        self._conn.close()


def grounded(raw_text: str | None, chunk_text: str | None) -> bool:
    """The cited cell's raw text occurs in the cited chunk (parentheses of negatives optional)."""
    raw = (raw_text or "").strip()
    if not raw or not chunk_text:
        return False
    return raw in chunk_text or (raw.startswith("(") and raw.endswith(")") and raw[1:-1].strip() in chunk_text)


# --- per question ---------------------------------------------------------------------------
def _citations(gold: dict, record: dict, corpus: Corpus | None, gold_pages: set[str], *,
               version: int | None = None) -> dict:
    """Version 4 takes the last column of the spec §10.5 matrix: a metric whose own annotation is missing
    (empty ``gold_documents`` for doc_hit, doc_recall and citation_correct; no gold evidence page for
    citation_page_precision) is unavailable (None). Any other version keeps the historical rules."""
    v4 = version == ORCHESTRATOR_MANIFEST_VERSION
    sources = record.get("sources") or []
    gold_docs = {d["document_id"] for d in gold.get("gold_documents") or ()}
    cited_docs = {s.get("doc_id") for s in sources}
    out = {"cited_documents": sorted(map(str, cited_docs)), "gold_documents": sorted(gold_docs),
           "doc_hit": None if v4 and not gold_docs else bool(cited_docs & gold_docs) if sources else None,
           "doc_recall": (len(cited_docs & gold_docs) / len(gold_docs)) if sources and gold_docs else None,
           "faithful": None, "citation_correct": None, "citation_page_precision": None,
           "ungrounded_citations": None}
    if corpus is None or record.get("status") != "answered":
        return out
    grounded_flags, on_gold_page = [], []
    for source in sources:
        page_id, text = corpus.chunk(str(source.get("chunk_id")))
        grounded_flags.append(grounded(source.get("raw_text"), text))
        on_gold_page.append(page_id in gold_pages)
    faithful = bool(sources) and all(grounded_flags)
    out.update(faithful=faithful,
               citation_correct=(None if v4 and not gold_docs
                                 else faithful and all(s.get("doc_id") in gold_docs for s in sources)),
               citation_page_precision=(None if v4 and not gold_pages
                                        else (sum(on_gold_page) / len(sources)) if sources else None),
               ungrounded_citations=len(grounded_flags) - sum(grounded_flags))
    return out


def _retrieval(log, corpus: Corpus | None, gold_pages: set[str], groups: list[set[str]], *,
               version: int | None = None, prefix: str = "") -> dict:
    """Recall@K and Precision@K over the ranked lists of the retrieval-log entries ``log`` (None:
    unavailable). Historically both need an evidence group (a group without a page is a miss); version 4
    (spec §10.5) computes recall only when every group resolves to a page, and precision whenever gold
    evidence pages exist, group or not."""
    out = {f"{prefix}recall@{k}": None for k in K_VALUES} | {f"{prefix}precision@{k}": None for k in K_VALUES}
    if version == ORCHESTRATOR_MANIFEST_VERSION:
        with_recall, with_precision = bool(groups) and all(groups), bool(gold_pages)
    else:
        with_recall = with_precision = bool(groups)
    if corpus is None or log is None or not (with_recall or with_precision):
        return out
    calls = [c["ranked"] for c in log if c.get("ranked") is not None]
    for k in K_VALUES:
        pages = [corpus.chunk(chunk_id)[0] for ranked in calls for chunk_id in ranked[:k]]
        if with_recall:
            out[f"{prefix}recall@{k}"] = sum(bool(group & set(pages)) for group in groups) / len(groups)
        if with_precision:
            out[f"{prefix}precision@{k}"] = (sum(p in gold_pages for p in pages) / len(pages)) if pages else None
    return out


# The keys of an adaptive record's ``orchestration`` mapping (plan P7; src/agent/experiment.py ``_P7_KEYS``).
P7_KEYS = frozenset({"decisions", "plans", "used", "reasks", "initial_retrieval_calls"})


def initial_retrieval(record: dict) -> list | None:
    """The retrieval-log entries of the first accepted plan's initial gather (spec §10.5 A5; plan P7, P13,
    Revision 5 A2), or None when they are unknown.

    No ``orchestration`` key (Advanced, legacy): every call is initial, the whole log. ``orchestration``
    null (an adaptive run that failed before its question state existed) or a null
    ``initial_retrieval_calls``: unavailable, never the whole log. Otherwise the first
    ``initial_retrieval_calls`` entries, failed calls included (the counter counts them). A value that is
    neither null nor a P7 mapping, or a boundary that is not an int (not a bool) within ``0..len(log)``,
    refuses the run, naming the record; the boundary is never repaired or inferred."""
    log = list(record.get("retrieval") or ())
    if "orchestration" not in record:
        return log
    orchestration = record["orchestration"]
    if orchestration is None:
        return None
    name = f"{record.get('system')} record {record.get('id')!r}"
    if not isinstance(orchestration, dict) or set(orchestration) != P7_KEYS:
        shown = sorted(orchestration) if isinstance(orchestration, dict) else type(orchestration).__name__
        raise SystemExit(f"{name}: orchestration must be null or the P7 mapping ({', '.join(sorted(P7_KEYS))}), "
                         f"got {shown}")
    boundary = orchestration["initial_retrieval_calls"]
    if boundary is None:
        return None
    if type(boundary) is not int or not 0 <= boundary <= len(log):
        raise SystemExit(f"{name}: orchestration.initial_retrieval_calls {boundary!r} is not an integer "
                         f"between 0 and its {len(log)} retrieval-log entries")
    return log[:boundary]


def score_record(gold: dict, record: dict, corpus: Corpus | None = None, *, version: int | None = None) -> dict:
    """One gold question's row. ``version`` is the run's manifest version: 4 applies the version-4 column of
    the spec §10.5 matrix and adds the initial-retrieval metrics; any other value keeps today's rules."""
    v4 = version == ORCHESTRATOR_MANIFEST_VERSION
    initial = initial_retrieval(record) if v4 else None  # validated even without --db or an answerable gold
    is_answerable = answerable(gold)
    is_answered = record.get("status") == "answered"
    got = gold_value = None
    if not is_answerable:
        verdict = "answered_unanswerable" if is_answered else "abstained"
    else:
        gold_value = _decimal(gold["gold_answer_numeric"], f"gold {gold['id']} answer")
        if not is_answered:
            verdict = "not_answered"
        else:
            got = answer_in_gold_unit(record.get("answer"), gold["answer_unit"])
            if got is None:
                verdict = "unit_mismatch"
            else:
                verdict = "correct" if matches(got, gold_value, gold["comparison"]) else "wrong_value"
    relative_error = None
    if got is not None:
        relative_error = (abs(got - gold_value) / abs(gold_value) if gold_value != 0
                          else (Decimal(0) if got == 0 else None))
    gold_pages, groups = evidence_pages(gold) if is_answerable else (set(), [])
    telemetry = record.get("telemetry") or {}
    tokens = telemetry.get("tokens") or {}
    return {
        "id": gold["id"],
        "system": record.get("system"),
        "status": record.get("status"),
        "reason": record.get("reason"),
        "answerable": is_answerable,
        "answered": is_answered,
        "verdict": verdict,
        "correct": verdict in ("correct", "abstained"),
        "answer_in_gold_unit": None if got is None else str(got),
        "gold_answer": None if gold_value is None else str(gold_value),
        "gold_unit": gold.get("answer_unit"),
        "relative_error": None if relative_error is None else str(relative_error),
        "relevant": (got is not None) if is_answerable and is_answered else None,
        "question_types": question_types(gold),
        "review_status": (gold.get("verification") or {}).get("review_status"),
        **_citations(gold, record, corpus, gold_pages, version=version),
        **_retrieval(record.get("retrieval") or (), corpus, gold_pages, groups, version=version),
        **(_retrieval(initial, corpus, gold_pages, groups, version=version, prefix="initial_") if v4 else {}),
        "seconds": telemetry.get("seconds"),
        "llm_calls": telemetry.get("llm_calls"),
        "retrieval_calls": telemetry.get("retrieval_calls"),
        "total_tokens": tokens.get("total") if tokens.get("complete") else None,
        "cost_usd": tokens.get("estimated_cost_usd"),
        "tokens_by_stage": telemetry.get("tokens_by_stage"),
    }


# --- inputs ---------------------------------------------------------------------------------
def _jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{path}:{number}: not JSON") from None
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError(f"{path}:{number}: row has no id")
            rows.append(row)
    return rows


def load_gold(path: Path) -> dict[str, dict]:
    gold: dict[str, dict] = {}
    for row in _jsonl(path):
        key = str(row["id"])
        if key in gold:
            raise ValueError(f"{path}: duplicate gold id {row['id']!r}")
        required = ("question",) if not answerable(row) else ("question", "gold_answer_numeric",
                                                              "answer_unit", "comparison")
        for field in required:
            if field not in row:
                raise ValueError(f"{path}: gold id {row['id']!r} has no {field!r}")
        if answerable(row):
            gold_unit(row["answer_unit"])  # fail on an unknown unit before scoring
            evidence_pages(row)  # and on an unexpected page id
        gold[key] = row
    return gold


NOT_RECORDED = "semantic identity not recorded"
# Manifest versions written by run_experiment.py. Version 3 is the first that records the planner
# settings (``paraphrase``); runs of versions 1 and 2 are historical. Version 4 adds the
# ``orchestrator`` block (spec §10.5).
SUPPORTED_MANIFEST_VERSIONS = (1, 2, 3, 4)
PLANNER_MANIFEST_VERSION = 3
ORCHESTRATOR_MANIFEST_VERSION = 4


@dataclass(frozen=True)
class RunIdentity:
    path: Path
    fingerprint: str | None
    official: bool
    commit: str | None
    manifest_version: int | None = None  # None: the run has no manifest sidecar
    paraphrase: dict | None = field(default=None, hash=False)  # planner settings (versions 3 and 4)
    orchestrator: dict | None = field(default=None, hash=False)  # adaptive arm's block (version 4)


def _canonical(value) -> str:
    """Canonical JSON (src/agent/experiment.py): what ids hash and recorded values compare as;
    Python equality would take ``True`` for 1 and ``0.0`` for 0."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _manifest_id(manifest) -> str:
    """The runner's ``manifest_id`` formula (src/agent/experiment.py), kept here so the scorer
    does not import the agent."""
    return hashlib.sha256(_canonical(manifest).encode("utf-8")).hexdigest()


def _manifest_identity(manifest: dict, version: int) -> dict:
    """The record fields the manifest vouches for (``system``, ``model``, ``config``, and from
    version 4 the validated ``orchestrator`` block), as far as it records them."""
    identity = {name: manifest[name] for name in ("system", "config") if name in manifest}
    llm = manifest.get("llm")
    if isinstance(llm, dict) and "model" in llm:
        identity["model"] = llm["model"]
    if version >= ORCHESTRATOR_MANIFEST_VERSION:
        identity["orchestrator"] = manifest["orchestrator"]
    return identity


def _sidecar(path: Path, records: list[dict], record_manifest_id,
             fingerprint: str | None) -> tuple[bool, str | None, int | None, dict | None, dict | None]:
    """``(official, commit, manifest_version, planner settings, orchestrator block)`` from the run's
    manifest sidecar; ``(False, None, None, None, None)`` when there is none.

    The sidecar must be the manifest of these records (same manifest id, same semantic fingerprint),
    of a supported version; a version-3 or version-4 manifest must record valid planner settings and
    the run's system, model and config; a version-4 manifest must record a valid ``orchestrator``
    block for its system (checked with the planner settings, before the id, fingerprint and identity
    checks); and no record may contradict the system, model, config or (version 4) orchestrator block
    its manifest records. Otherwise the run is refused, never downgraded.
    """
    sidecar = path.with_name(path.name + ".manifest.json")
    if not sidecar.is_file():
        return False, None, None, None, None
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        computed = _manifest_id(manifest)
        recorded = (manifest.get("semantic") or {}).get("fingerprint")
        code = manifest.get("code") or {}
        official, commit = code.get("official") is True, code.get("commit")
        version, planner = manifest.get("manifest_version"), manifest.get("paraphrase")
    except (OSError, ValueError, AttributeError):
        raise ValueError(f"{sidecar}: unreadable manifest") from None
    if type(version) is not int or version not in SUPPORTED_MANIFEST_VERSIONS:
        raise SystemExit(f"{sidecar}: unsupported manifest version {version!r} "
                         f"(supported: {', '.join(map(str, SUPPORTED_MANIFEST_VERSIONS))})")
    if version >= PLANNER_MANIFEST_VERSION:
        try:
            planner = recorded_paraphrase_settings(planner).model_dump()
        except ValueError as error:
            raise SystemExit(f"{sidecar}: a version-{version} manifest must record valid planner settings "
                             f"('paraphrase'): {error}") from None
    else:
        planner = None  # historical versions did not record them
    orchestrator = None  # versions 1-3 record no orchestrator contract; a key there is ignored
    if version >= ORCHESTRATOR_MANIFEST_VERSION:
        try:
            block = recorded_orchestrator_config(manifest)
        except ValueError as error:
            raise SystemExit(f"{sidecar}: a version-{version} manifest must record a valid orchestrator "
                             f"('orchestrator'): {error}") from None
        orchestrator = None if block is None else block.model_dump()
    if computed != record_manifest_id:
        raise SystemExit(f"{sidecar}: manifest id {computed} differs from the records' manifest id "
                         f"{record_manifest_id}")
    if recorded != fingerprint:
        raise SystemExit(f"{sidecar}: semantic fingerprint {recorded} differs from the records' "
                         f"fingerprint {fingerprint}")
    identity = _manifest_identity(manifest, version)
    if version >= PLANNER_MANIFEST_VERSION:
        missing = [name for name in ("system", "model", "config") if name not in identity]
        if missing:
            raise SystemExit(f"{sidecar}: a version-{version} manifest must record the run's "
                             f"{', '.join(missing)}")
    for record in records:
        for name, expected in identity.items():
            if _canonical(record.get(name)) != _canonical(expected):
                raise SystemExit(f"{path}: record {record.get('id')!r} {name} {record.get(name)!r} "
                                 f"contradicts its manifest ({sidecar}): {expected!r}")
    return official, commit if isinstance(commit, str) else None, version, planner, orchestrator


def load_run(path: Path, gold: dict[str, dict]) -> tuple[str, dict[str, dict], RunIdentity]:
    """``(system, {id: record}, identity)`` for the gold ids the run contains."""
    records = _jsonl(path)
    if not records:
        raise ValueError(f"{path}: no records")
    systems = {r.get("system") for r in records}
    manifests = {r.get("manifest_id") for r in records}
    if len(systems) != 1 or len(manifests) != 1:
        raise ValueError(f"{path}: records of several runs (systems {sorted(map(str, systems))}, "
                         f"{len(manifests)} manifest ids)")
    fingerprints = {r.get("semantic_fingerprint") for r in records}
    if len(fingerprints) != 1:
        raise SystemExit(f"{path}: records carry several semantic fingerprints "
                         f"{sorted(map(str, fingerprints))}")
    fingerprint = fingerprints.pop()
    official, commit, version, planner, orchestrator = _sidecar(path, records, next(iter(manifests)), fingerprint)
    identity = RunIdentity(path, fingerprint, official, commit, version, planner, orchestrator)
    by_id: dict[str, dict] = {}
    for record in records:
        key = str(record["id"])
        if key in by_id:
            raise ValueError(f"{path}: duplicate id {record['id']!r}")
        by_id[key] = record
        if key in gold and record.get("question") != gold[key]["question"]:
            raise ValueError(f"{path}: id {record['id']!r} was asked a different question than the gold")
    return systems.pop(), {key: by_id[key] for key in gold if key in by_id}, identity


def check_fingerprints(identities: list[RunIdentity]) -> str | None:
    """Refuse runs of different semantic definitions; the note when none recorded one."""
    recorded = [i for i in identities if i.fingerprint is not None]
    if not recorded:
        return NOT_RECORDED if identities else None
    missing = [i for i in identities if i.fingerprint is None]
    if missing:
        raise SystemExit(f"runs without a semantic fingerprint ({', '.join(str(i.path) for i in missing)}) "
                         f"cannot be scored with runs that have one ({recorded[0].path}: "
                         f"{recorded[0].fingerprint})")
    first = recorded[0]
    for other in recorded[1:]:
        if other.fingerprint != first.fingerprint:
            raise SystemExit(f"semantic fingerprints differ: {first.fingerprint} ({first.path}) vs "
                             f"{other.fingerprint} ({other.path})")
    return None


def check_comparability(identities: list[RunIdentity]) -> None:
    """Refuse a controlled comparison (two or more runs: paired or consistency) whose runs cannot
    be shown to share one planner: they must share one manifest version; version-3 and version-4
    runs must record identical planner settings, and adaptive version-4 runs orchestrator blocks
    equal except their ``policy`` (matched opportunities, spec §9.4, §10.5); and runs without
    planner provenance (historical versions, or no manifest) may be compared only as exploratory
    runs, never official ones."""
    if len(identities) < 2:
        return
    versions = {i.manifest_version for i in identities}
    if len(versions) > 1:
        listed = ", ".join(f"{i.path}: {i.manifest_version if i.manifest_version is not None else 'no manifest'}"
                           for i in identities)
        raise SystemExit(f"manifest versions differ ({listed}); runs of different manifest versions "
                         "cannot be compared")
    version = versions.pop()  # None: no run has a manifest sidecar
    if version is not None and version >= PLANNER_MANIFEST_VERSION:
        first = identities[0]
        for other in identities[1:]:
            if _canonical(other.paraphrase) != _canonical(first.paraphrase):
                raise SystemExit(f"planner settings differ: {first.paraphrase} ({first.path}) vs "
                                 f"{other.paraphrase} ({other.path}); runs of different planners cannot "
                                 "be compared")
        adaptive = [i for i in identities if i.orchestrator is not None]  # version 4 only
        for other in adaptive[1:]:
            if _canonical(_opportunities(other)) != _canonical(_opportunities(adaptive[0])):
                raise SystemExit(f"orchestrator blocks differ beyond the policy: {adaptive[0].orchestrator} "
                                 f"({adaptive[0].path}) vs {other.orchestrator} ({other.path}); adaptive runs "
                                 "of different opportunities cannot be compared")
        return
    official = [i for i in identities if i.official]
    if official:
        raise SystemExit(f"official runs without recorded planner settings "
                         f"({', '.join(f'{i.path}: version {i.manifest_version}' for i in official)}) "
                         f"cannot form a controlled comparison; an official comparison needs manifest "
                         f"version {PLANNER_MANIFEST_VERSION} runs (planner settings recorded). Score "
                         "each historical run on its own")


def _opportunities(identity: RunIdentity) -> dict:
    """An adaptive run's orchestrator block without its ``policy``: what two compared arms share."""
    return {name: value for name, value in identity.orchestrator.items() if name != "policy"}


def run_label(identities: list[RunIdentity]) -> Literal["official", "exploratory"]:
    """``official`` only when every run is official, at one commit, with one fingerprint."""
    if (identities and all(i.official for i in identities)
            and len({i.commit for i in identities}) == 1 and identities[0].commit is not None
            and len({i.fingerprint for i in identities}) == 1 and identities[0].fingerprint is not None):
        return "official"
    return "exploratory"


# --- aggregates -----------------------------------------------------------------------------
def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def percentile(values, q: float) -> float | None:
    """Linear-interpolation percentile (q in [0, 100]) of the non-None values."""
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


INITIAL_RETRIEVAL_METRICS = tuple(f"initial_{metric}@{k}" for metric in ("recall", "precision") for k in K_VALUES)


def summarize(rows: list[dict], *, version: int | None = None) -> dict:
    """The run's aggregates. Version 4 (spec §10.5, plan P15) adds the initial-retrieval means and
    ``available_rows``: for each metric whose value can be unavailable, the number of rows that entered its
    aggregate (an unavailable value leaves the denominator). Other versions are summarized as today."""
    n = len(rows)
    answerable_rows = [r for r in rows if r["answerable"]]
    unanswerable_rows = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if r["answered"]]
    answered_answerable = [r for r in answerable_rows if r["answered"]]
    verdicts = Counter(r["verdict"] for r in rows)
    correct = verdicts["correct"]
    errors = [Decimal(r["relative_error"]) for r in answered_answerable if r["relative_error"] is not None]
    faithful = [r["faithful"] for r in answered if r["faithful"] is not None]
    hallucination = None
    if answered and len(faithful) == len(answered):
        unsupported = sum(r["faithful"] is False or not r["answerable"] for r in answered)
        hallucination = unsupported / len(answered)
    costs = [r["cost_usd"] for r in rows]
    quality = {
        "answer_accuracy": _rate(correct, len(answerable_rows)),
        "numerical_accuracy_1pct": _rate(sum(e <= Decimal("0.01") for e in errors), len(answerable_rows)),
        "numerical_accuracy_0.1pct": _rate(sum(e <= Decimal("0.001") for e in errors), len(answerable_rows)),
        "median_relative_error": float(statistics.median(errors)) if errors else None,
        "faithfulness": _mean(faithful),
        "citation_accuracy": _mean(r["citation_correct"] for r in answered if r["citation_correct"] is not None),
        "citation_page_precision": _mean(r["citation_page_precision"] for r in answered),
        "citation_doc_hit": _mean(r["doc_hit"] for r in answered if r["doc_hit"] is not None),
        "citation_doc_recall": _mean(r["doc_recall"] for r in answered if r["doc_recall"] is not None),
        **{f"recall@{k}": _mean(r[f"recall@{k}"] for r in answerable_rows) for k in K_VALUES},
        **{f"precision@{k}": _mean(r[f"precision@{k}"] for r in answerable_rows) for k in K_VALUES},
        "answer_relevance": _rate(sum(bool(r["relevant"]) for r in answered_answerable), len(answered_answerable)),
        "hallucination_rate": hallucination,
        "abstention_accuracy": _rate(verdicts["abstained"], len(unanswerable_rows)),
        "false_abstention_rate": _rate(verdicts["not_answered"], len(answerable_rows)),
        "selective_accuracy": _rate(correct, len(answered_answerable)),
        "wrong_answer_rate": _rate(verdicts["wrong_value"] + verdicts["unit_mismatch"], len(answerable_rows)),
    }
    engineering = {
        "latency_p50_s": percentile((r["seconds"] for r in rows), 50),
        "latency_p95_s": percentile((r["seconds"] for r in rows), 95),
        "tokens_mean": _mean(r["total_tokens"] for r in rows),
        "tokens_p50": percentile((r["total_tokens"] for r in rows), 50),
        "tokens_p95": percentile((r["total_tokens"] for r in rows), 95),
        "token_rows": sum(r["total_tokens"] is not None for r in rows),
        "cost_per_query_usd": _mean(Decimal(c) for c in costs if c is not None),
        "cost_rows": sum(c is not None for c in costs),
        "total_cost_usd": (str(sum(Decimal(c) for c in costs)) if costs and all(c is not None for c in costs)
                           else None),
        "llm_calls_mean": _mean(r["llm_calls"] for r in rows),
        "llm_calls_p95": percentile((r["llm_calls"] for r in rows), 95),
        "retrieval_calls_mean": _mean(r["retrieval_calls"] for r in rows),
        "retrieval_calls_p95": percentile((r["retrieval_calls"] for r in rows), 95),
        "task_completion_rate": _rate(len(answered), n),
        "refusal_rate": _rate(sum(r["status"] in ("refused", "clarify") for r in rows), n),
        "execution_failure_rate": _rate(sum(r["status"] == "error" for r in rows), n),
    }
    totals: dict[str, dict] = {}
    planner = []
    for r in rows:
        for schema, usage in (r.get("tokens_by_stage") or {}).items():
            if not usage.get("complete"):
                continue
            total = totals.setdefault(schema, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "questions": 0})
            total["calls"] += usage["calls"]
            total["input_tokens"] += usage["input_tokens"]
            total["output_tokens"] += usage["output_tokens"]
            total["questions"] += 1
            if schema == "QueryPlan":
                planner.append(usage["input_tokens"])
    stages = {schema: {"calls": t["calls"], "input_tokens": t["input_tokens"],
                       "output_tokens": t["output_tokens"],
                       "input_tokens_per_question": t["input_tokens"] / t["questions"]}
              for schema, t in sorted(totals.items())}
    summary = {"n": n, "answerable": len(answerable_rows), "unanswerable": len(unanswerable_rows),
               "verdicts": {v: verdicts[v] for v in VERDICTS},
               "not_answered_reasons": dict(Counter(r["reason"] for r in rows if not r["answered"])),
               "quality": quality, "engineering": engineering,
               "planner_input_tokens_mean": _mean(planner),
               "planner_input_tokens_p50": percentile(planner, 50),
               "planner_input_tokens_p95": percentile(planner, 95),
               "stages": stages}
    if version == ORCHESTRATOR_MANIFEST_VERSION:
        quality.update({name: _mean(r[name] for r in answerable_rows) for name in INITIAL_RETRIEVAL_METRICS})
        # Each count is the population of its aggregate above: citation metrics over answered rows,
        # retrieval metrics over answerable rows.
        retrieval = [f"{metric}@{k}" for metric in ("recall", "precision") for k in K_VALUES]
        summary["available_rows"] = (
            {name: sum(r[name] is not None for r in answered)
             for name in ("doc_hit", "doc_recall", "faithful", "citation_correct", "citation_page_precision")}
            | {name: sum(r[name] is not None for r in answerable_rows)
               for name in (*retrieval, *INITIAL_RETRIEVAL_METRICS)})
    return summary


def by_question_type(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for name in (*QUESTION_TYPES, "other"):
        subset = [r for r in rows if name in r["question_types"]]
        if not subset and name == "other":
            continue
        summary = summarize(subset) if subset else None
        out[name] = {"n": len(subset)} | ({} if summary is None else {
            "answer_accuracy": summary["quality"]["answer_accuracy"],
            "abstention_accuracy": summary["quality"]["abstention_accuracy"],
            "task_completion_rate": summary["engineering"]["task_completion_rate"],
            "faithfulness": summary["quality"]["faithfulness"],
            "hallucination_rate": summary["quality"]["hallucination_rate"],
            "recall@5": summary["quality"]["recall@5"],
            "llm_calls_mean": summary["engineering"]["llm_calls_mean"],
            "latency_p50_s": summary["engineering"]["latency_p50_s"],
        })
    return out


def by_review_status(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["review_status"] or "unknown", []).append(r)
    return {k: {"n": len(g), "answer_accuracy": summarize(g)["quality"]["answer_accuracy"]}
            for k, g in sorted(groups.items())}


def consistency(runs: list[list[dict]]) -> dict | None:
    """Agreement across repeated runs of one system, over the questions every run scored."""
    if len(runs) < 2:
        return None
    maps = [{r["id"]: r for r in rows} for rows in runs]
    common = sorted(set.intersection(*(set(m) for m in maps)), key=str)
    same_answer = sum(len({(m[i]["verdict"], m[i]["answer_in_gold_unit"]) for m in maps}) == 1 for i in common)
    same_correctness = sum(len({m[i]["correct"] for m in maps}) == 1 for i in common)
    return {"runs": len(runs), "n": len(common), "answer_consistency": _rate(same_answer, len(common)),
            "correctness_consistency": _rate(same_correctness, len(common))}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(rows_a: list[dict], rows_b: list[dict]) -> dict:
    a = {r["id"]: r["correct"] for r in rows_a}
    b = {r["id"]: r["correct"] for r in rows_b}
    common = sorted(set(a) & set(b), key=str)
    both = sum(a[i] and b[i] for i in common)
    only_a = sum(a[i] and not b[i] for i in common)
    only_b = sum(b[i] and not a[i] for i in common)
    return {"n": len(common), "both_correct": both, "only_a_correct": only_a, "only_b_correct": only_b,
            "neither_correct": len(common) - both - only_a - only_b,
            "mcnemar_exact_p": mcnemar_exact(only_a, only_b)}


BOOTSTRAP_LEVEL = 0.95


def _rows_by_id(rows: list[dict], run: str) -> dict:
    out: dict = {}
    for row in rows:
        if row["id"] in out:
            raise ValueError(f"paired_bootstrap: duplicate id {row['id']!r} in run {run}")
        out[row["id"]] = row
    return out


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict], *, seed: int, resamples: int) -> dict:
    """Paired bootstrap 95% percentile interval of the ``answer_accuracy`` difference b − a (spec §10.5 A4,
    plan P16), over the answerable questions both runs scored, matched by id.

    The point estimate is the mean of the per-question differences ``correct_b − correct_a``, which equals
    the accuracy difference over those questions. ``random.Random(seed)`` draws ``resamples`` resamples
    of the questions with replacement, each question's pair kept together; with the resampled differences
    ``d`` sorted, ``low = d[floor(0.025·R)]`` and ``high = d[ceil(0.975·R) − 1]`` (exact integer
    arithmetic). Without a common answerable question the difference and interval are None."""
    if type(seed) is not int:
        raise ValueError(f"paired_bootstrap: seed must be an integer, got {seed!r}")
    if type(resamples) is not int or resamples < 1:
        raise ValueError(f"paired_bootstrap: resamples must be a positive integer, got {resamples!r}")
    a, b = _rows_by_id(rows_a, "a"), _rows_by_id(rows_b, "b")
    common = sorted(set(a) & set(b), key=str)
    for key in common:
        if a[key]["answerable"] != b[key]["answerable"]:
            raise ValueError(f"paired_bootstrap: id {key!r} is answerable in one run only")
    differences = [int(b[key]["correct"]) - int(a[key]["correct"]) for key in common if a[key]["answerable"]]
    n = len(differences)
    out = {"metric": "answer_accuracy", "difference": None, "low": None, "high": None, "questions": n,
           "resamples": resamples, "seed": seed, "level": BOOTSTRAP_LEVEL}
    if not n:
        return out
    rng = random.Random(seed)
    sums = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) for _ in range(resamples))
    low, high = (25 * resamples) // 1000, -((-975 * resamples) // 1000) - 1  # floor(0.025 R), ceil(0.975 R) - 1
    out.update(difference=sum(differences) / n, low=sums[low] / n, high=sums[high] / n)
    return out


def paired_by_type(rows_a: list[dict], rows_b: list[dict]) -> dict[str, dict]:
    return {name: paired([r for r in rows_a if name in r["question_types"]],
                         [r for r in rows_b if name in r["question_types"]])
            for name in QUESTION_TYPES}


# --- report ---------------------------------------------------------------------------------
def _pct(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def _num(value, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _table(names: list[str], rows: list[tuple[str, list[str]]]) -> list[str]:
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows]
    return lines


def markdown(summaries: dict[str, dict], types: dict[str, dict], comparison: dict | None,
             comparison_types: dict | None, consistencies: dict[str, dict | None],
             identities: dict[str, RunIdentity] | None = None, note: str | None = None,
             consistency_labels: dict[str, str] | None = None, paired_label: str = "exploratory",
             version: int | None = None, bootstrap: dict | None = None) -> str:
    """The Markdown report. Version 4 adds the initial-retrieval rows, the available-row counts and the
    paired bootstrap line (plan P15); other versions print as today."""
    v4 = version == ORCHESTRATOR_MANIFEST_VERSION
    names = list(summaries)
    q = {n: summaries[n]["quality"] for n in names}
    e = {n: summaries[n]["engineering"] for n in names}

    def cells(source, key, render=_pct):
        return [render(source[n][key]) for n in names]

    quality_rows = [("Questions", [str(summaries[n]["n"]) for n in names]),
                    ("Answer accuracy", cells(q, "answer_accuracy")),
                    ("Numerical accuracy (≤1% error)", cells(q, "numerical_accuracy_1pct")),
                    ("Numerical accuracy (≤0.1% error)", cells(q, "numerical_accuracy_0.1pct")),
                    ("Median relative error", cells(q, "median_relative_error", lambda v: _num(v, 4))),
                    ("Faithfulness", cells(q, "faithfulness")),
                    ("Citation accuracy", cells(q, "citation_accuracy")),
                    ("Citation page precision", cells(q, "citation_page_precision")),
                    ("Cites a gold document", cells(q, "citation_doc_hit")),
                    ("Gold documents cited (recall)", cells(q, "citation_doc_recall"))]
    quality_rows += [(f"Recall@{k}", cells(q, f"recall@{k}")) for k in K_VALUES]
    quality_rows += [(f"Precision@{k}", cells(q, f"precision@{k}")) for k in K_VALUES]
    if v4:  # the first accepted plan's initial gather only (spec §10.5 A5)
        quality_rows += [(f"Initial recall@{k}", cells(q, f"initial_recall@{k}")) for k in K_VALUES]
        quality_rows += [(f"Initial precision@{k}", cells(q, f"initial_precision@{k}")) for k in K_VALUES]
    quality_rows += [("Answer relevance (proxy)", cells(q, "answer_relevance")),
                     ("Hallucination rate", cells(q, "hallucination_rate")),
                     ("Abstention accuracy", cells(q, "abstention_accuracy")),
                     ("False abstention rate", cells(q, "false_abstention_rate")),
                     ("Selective accuracy", cells(q, "selective_accuracy")),
                     ("Wrong-answer rate", cells(q, "wrong_answer_rate"))]
    engineering_rows = [("Latency P50 (s)", cells(e, "latency_p50_s", lambda v: _num(v, 1))),
                        ("Latency P95 (s)", cells(e, "latency_p95_s", lambda v: _num(v, 1))),
                        ("Tokens / query (mean)", cells(e, "tokens_mean", lambda v: _num(v, 0))),
                        ("Tokens / query (P95)", cells(e, "tokens_p95", lambda v: _num(v, 0))),
                        ("Planner input tokens / query (mean)",
                         cells(summaries, "planner_input_tokens_mean", lambda v: _num(v, 0))),
                        ("Planner input tokens / query (P50)",
                         cells(summaries, "planner_input_tokens_p50", lambda v: _num(v, 0))),
                        ("Planner input tokens / query (P95)",
                         cells(summaries, "planner_input_tokens_p95", lambda v: _num(v, 0))),
                        ("Cost / query (USD)", cells(e, "cost_per_query_usd", lambda v: _num(v, 4))),
                        ("LLM calls (mean)", cells(e, "llm_calls_mean", _num)),
                        ("LLM calls (P95)", cells(e, "llm_calls_p95", _num)),
                        ("Retrieval calls (mean)", cells(e, "retrieval_calls_mean", _num)),
                        ("Retrieval calls (P95)", cells(e, "retrieval_calls_p95", _num)),
                        ("Task completion rate", cells(e, "task_completion_rate")),
                        ("Refusal rate", cells(e, "refusal_rate")),
                        ("Execution failure rate", cells(e, "execution_failure_rate")),
                        ("Consistency (same answer)",
                         [_pct((consistencies.get(n.split("#")[0]) or {}).get("answer_consistency"))
                          for n in names])]
    lines = []
    if identities:
        lines += ["## Runs"]
        lines += [f"- {n}: official={str(i.official).lower()}, commit={i.commit or '-'}, "
                  f"fingerprint={(i.fingerprint or '-')[:12]}, "
                  f"manifest_version={i.manifest_version if i.manifest_version is not None else '-'}"
                  for n, i in identities.items()]
        if note:
            lines.append(f"- Note: {note}")
        lines.append("")
    lines += ["## Answer quality", *_table(names, quality_rows), "", "## Engineering", *_table(names, engineering_rows)]
    if v4:
        lines += ["", "## Available rows (values that entered each aggregate)"]
        lines += _table(names, [(metric, [str(summaries[n]["available_rows"][metric]) for n in names])
                                for metric in summaries[names[0]]["available_rows"]])
    schemas = sorted({s for n in names for s in summaries[n]["stages"]})
    if schemas:
        lines += ["", "## Tokens by stage (calls / input / output / input per question)"]
        lines += _table(names, [(schema, [
            "–" if schema not in summaries[n]["stages"] else
            "{calls} / {input_tokens} / {output_tokens} / {input_tokens_per_question:.0f}".format(
                **summaries[n]["stages"][schema]) for n in names]) for schema in schemas])
    for system, label in (consistency_labels or {}).items():
        if consistencies.get(system):
            lines += ["", f"## Consistency: {system} ({label})",
                      f"Answer consistency {_pct(consistencies[system]['answer_consistency'])}, correctness "
                      f"consistency {_pct(consistencies[system]['correctness_consistency'])} over "
                      f"{consistencies[system]['n']} questions, {consistencies[system]['runs']} runs."]
    lines += ["", "## By question type (answer accuracy, n)"]
    type_rows = []
    for name in (*QUESTION_TYPES, "other"):
        if not any(name in types[n] for n in names):
            continue
        n_questions = max(types[n].get(name, {}).get("n", 0) for n in names)
        metric = "abstention_accuracy" if name == "unanswerable" else "answer_accuracy"
        type_rows.append((f"{name} (n={n_questions})", [_pct(types[n].get(name, {}).get(metric)) for n in names]))
    lines += _table(names, type_rows)
    if comparison is not None:
        a, b = names[0], next(n for n in names if n.split("#")[0] != names[0].split("#")[0])
        lines += ["", f"## Paired comparison: {a} vs {b} ({paired_label})",
                  f"Overall over {comparison['n']} questions: both correct {comparison['both_correct']}, "
                  f"only {a} {comparison['only_a_correct']}, only {b} {comparison['only_b_correct']}, "
                  f"neither {comparison['neither_correct']}; exact McNemar p = {comparison['mcnemar_exact_p']:.4g}."]
        if bootstrap is not None:
            interval = ("no answerable question in common" if bootstrap["difference"] is None else
                        f"{100 * bootstrap['difference']:+.1f} points, "
                        f"{bootstrap['level']:.0%} interval [{100 * bootstrap['low']:+.1f}, {100 * bootstrap['high']:+.1f}]")
            lines.append(f"Paired bootstrap, answer accuracy {b} − {a} over {bootstrap['questions']} answerable "
                         f"questions: {interval} ({bootstrap['resamples']} resamples, seed {bootstrap['seed']}).")
        for name, p in (comparison_types or {}).items():
            if p["n"]:
                lines.append(f"- {name} (n={p['n']}): only {a} {p['only_a_correct']}, only {b} "
                             f"{p['only_b_correct']}, p = {p['mcnemar_exact_p']:.4g}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="run JSONL; repeat for a second system or repeated runs")
    parser.add_argument("--db", type=Path, default=None,
                        help="corpus SQLite (read-only) for faithfulness, citation and retrieval metrics")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--allow-partial", action="store_true",
                        help="score runs that miss some gold ids (over the ids they contain)")
    parser.add_argument("--bootstrap-seed", type=int, default=0,
                        help="seed of the paired bootstrap (version-4 comparisons; frozen with the analysis plan)")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000,
                        help="resample count of the paired bootstrap (version-4 comparisons)")
    args = parser.parse_args(argv)
    if args.bootstrap_resamples < 1:
        parser.error(f"--bootstrap-resamples must be at least 1, got {args.bootstrap_resamples}")
    for path in (args.gold, *args.run):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if args.db is not None and not args.db.is_file():
        parser.error(f"database not found: {args.db}")
    if args.out_dir is not None and not args.out_dir.is_dir():
        parser.error(f"output directory does not exist: {args.out_dir}")
    if len({p.resolve() for p in args.run}) != len(args.run):
        parser.error("the same run file is given twice")

    try:
        gold = load_gold(args.gold)
        runs = [load_run(path, gold) for path in args.run]
    except ValueError as error:
        parser.error(str(error))
    note = check_fingerprints([identity for _, _, identity in runs])
    check_comparability([identity for _, _, identity in runs])
    systems = list(dict.fromkeys(system for system, _, _ in runs))
    if len(systems) > 2:
        parser.error(f"runs of more than two systems: {systems}")
    for (_, records, _), path in zip(runs, args.run):
        missing = len(gold) - len(records)
        if missing and not args.allow_partial:
            parser.error(f"{path} misses {missing} of {len(gold)} gold ids; pass --allow-partial to score it")

    # The runs' one manifest version (check_comparability refused mixed versions); None without a sidecar.
    version = runs[0][2].manifest_version
    v4 = version == ORCHESTRATOR_MANIFEST_VERSION
    if v4:  # P7, Revision 5 A2: an adaptive run's record carries ``orchestration`` (null only before initialization)
        for system, records, identity in runs:
            for record in records.values():
                if identity.orchestrator is None:  # Advanced and legacy: no key, every call is initial (§10.5 A5)
                    if "orchestration" in record:
                        raise SystemExit(f"{identity.path}: record {record.get('id')!r} of the {system} run has an "
                                         "'orchestration' field (plan P7: only adaptive runs record one, and every "
                                         "call of a non-adaptive run is initial); its initial retrieval cannot be scored")
                elif "orchestration" not in record:
                    raise SystemExit(f"{identity.path}: record {record.get('id')!r} of the adaptive {system} run has no "
                                     "'orchestration' field (plan P7: the mapping, or null when the run failed before "
                                     "its question state existed); its initial retrieval cannot be scored")
    corpus = Corpus(args.db) if args.db is not None else None
    try:
        labels, rows, identities = [], {}, {}
        seen: Counter[str] = Counter()
        for system, records, identity in runs:
            seen[system] += 1
            label = system if seen[system] == 1 else f"{system}#{seen[system]}"
            labels.append(label)
            identities[label] = identity
            rows[label] = [score_record(gold[key], record, corpus, version=version) for key, record in records.items()]
    finally:
        if corpus is not None:
            corpus.close()
    summaries = {label: summarize(rows[label], version=version) for label in labels}
    types = {label: by_question_type(rows[label]) for label in labels}
    consistencies = {system: consistency([rows[l] for l in labels if l.split("#")[0] == system])
                     for system in systems}
    comparison = comparison_types = bootstrap = None
    if len(systems) == 2:
        comparison = paired(rows[systems[0]], rows[systems[1]])
        comparison_types = paired_by_type(rows[systems[0]], rows[systems[1]])
        if v4:  # next to ``paired``, which stays unchanged (spec §10.5 A4, plan P15)
            bootstrap = paired_bootstrap(rows[systems[0]], rows[systems[1]], seed=args.bootstrap_seed,
                                         resamples=args.bootstrap_resamples)
    report_labels = list(labels)
    consistency_labels = {system: run_label([identities[l] for l in labels if l.split("#")[0] == system])
                          for system in systems}
    paired_label = run_label([identities[next(l for l in labels if l.split("#")[0] == s)] for s in systems])
    print(markdown(summaries, types, comparison, comparison_types, consistencies, identities, note,
                   consistency_labels, paired_label, version=version, bootstrap=bootstrap))
    if corpus is None:
        print("\n(No --db: faithfulness, citation, hallucination and retrieval metrics were not computed.)")
    if args.out_dir is not None:
        with open(args.out_dir / "scores.jsonl", "w", encoding="utf-8") as handle:
            for label in report_labels:
                for row in rows[label]:
                    handle.write(json.dumps({"run": label, **row}, ensure_ascii=False) + "\n")
        summary = {"gold": {"path": str(args.gold.resolve()), "questions": len(gold)},
                   "runs": {label: str(path.resolve()) for label, path in zip(labels, args.run)},
                   "db": None if args.db is None else str(args.db.resolve()),
                   "systems": summaries, "by_question_type": types,
                   "by_gold_review_status": {label: by_review_status(rows[label]) for label in labels},
                   "consistency": consistencies, "paired": comparison,
                   **({"paired_bootstrap": bootstrap} if v4 else {}),
                   "paired_by_question_type": comparison_types,
                   "identity": {label: {"official": i.official, "commit": i.commit, "fingerprint": i.fingerprint,
                                        "manifest_version": i.manifest_version, "paraphrase": i.paraphrase}
                                for label, i in identities.items()},
                   "semantic_note": note,
                   "consistency_label": consistency_labels, "paired_label": paired_label}
        (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
