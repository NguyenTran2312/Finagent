"""Run Advanced RAG or Agentic RAG over a question file and write one JSON record per question.

Manual script (real LLM calls cost money). Run from the repository root:

    python -X utf8 scripts/run_experiment.py
        --system {advanced_rag,agentic_rag,fixed_adaptive_rag,dynamic_agentic_rag}
        --questions QUESTIONS_JSONL --out OUT_JSONL --chroma-dir DIR
        [--db PATH] [--bm25-dir DIR] [--model NAME] [--temperature T] [--seed N]
        [--ids 1,2,3] [--limit N] [--resume]
        [--input-price-per-mtok USD --output-price-per-mtok USD] [--official]

``--official`` marks a benchmark run: it refuses to start (and to resume) unless git works and the
working tree is clean (no tracked changes, no untracked files; ignored paths do not count).
Runs without it are exploratory and work as before. The manifest's ``code`` entry records
``official``; its ``semantic`` entry holds the semantic-layer fingerprint, which every record
also carries as ``semantic_fingerprint``.

Only the ``id``, ``question`` and optional ``qa_history`` fields of each input line are read;
any other field (e.g. a gold answer) is ignored and never reaches the system.

The run's manifest (system, config, LLM parameters, planner settings, git commit, question-file
hash, corpus and index identities, retrieval parameters, model ids) is written to
``OUT_JSONL.manifest.json`` and every record carries its ``manifest_id``. The planner settings
(FINAGENT_PARAPHRASE_*) are resolved once at start and given to the agent's paraphraser; a
manifest of an older version (without them) cannot be resumed. The orchestrator config of the adaptive
systems (FINAGENT_ORCHESTRATOR_MAX_REPLANS) is resolved once the same way: the manifest records it
(``orchestrator``, null for advanced_rag and agentic_rag, whose runs never read the variable), and the
runner and its agent are bound to that record. Records are appended, flushed
and fsynced one by one. An existing non-empty OUT_JSONL is refused unless ``--resume`` is given; resuming requires
the same manifest and that every record carries its id, and skips ids already written. A final
line left incomplete by an interruption is removed (reported on stderr); any other malformed
line is an error. An exception the agent does not turn into a run is written as status
``error`` with reason ``exception:<ClassName>`` and the calls made before it (traceback on
stderr). Every LLM call of a question is written, before its record, as one row of the
per-call usage sidecar ``OUT_JSONL.calls.jsonl`` (``id``, ``index``, ``schema``,
``input_tokens``, ``output_tokens``, ``complete``); a resume first requires every complete
record's usage telemetry (call counts, per-stage and aggregate tokens, all present, typed and
consistent) and reconciles it with the record's rows (count, indices, stages, tokens), and refuses,
changing nothing, when one is missing or invalid, they disagree or the sidecar is missing rows a
record needs; it then keeps only the rows of complete records. Defaults for --db / --bm25-dir / --chroma-dir come from FINAGENT_DB,
FINAGENT_BM25_DIR and FINAGENT_CHROMA_DIR, as in app/demo.py. OPENAI_API_KEY must be set.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT):  # the pickled BM25 imports preprocess.cleaner
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from config.settings import load_orchestrator_config, load_paraphrase_settings  # noqa: E402
from src.agent.experiment import (  # noqa: E402
    ALL_SYSTEMS,
    MANIFEST_VERSION,
    Pricing,
    clean_tree_problems,
    manifest_id,
    open_runner,
    run_manifest,
)
from src.agent.llm import DEFAULT_MODEL  # noqa: E402
from src.semantic import default_layer  # noqa: E402


def _env_path(name: str, default: Path | None) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else default


def read_questions(path: Path) -> list[dict]:
    """``[{"id", "question", "qa_history"}]``; every other input field is dropped here."""
    out, seen = [], set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or "id" not in record:
                raise ValueError(f"{path}:{number}: each line needs an 'id'")
            question = record.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{path}:{number}: 'question' must be a non-empty string")
            history = record.get("qa_history", [])
            if not isinstance(history, list):
                raise ValueError(f"{path}:{number}: 'qa_history' must be a list")
            key = str(record["id"])
            if key in seen:
                raise ValueError(f"{path}:{number}: duplicate id {record['id']!r}")
            seen.add(key)
            out.append({"id": record["id"], "question": question, "qa_history": history})
    return out


def manifest_path(out: Path) -> Path:
    return out.with_name(out.name + ".manifest.json")


def existing_records(out: Path, expected_manifest_id: str) -> tuple[dict[str, dict], int]:
    """The records written in ``out`` by id (``str(id)``, in file order) and the length of its
    complete part.

    Only a final line without its newline (an interrupted write) is excluded; a complete line
    that is not JSON, has no id, repeats an id or carries another manifest id is an error.
    """
    data = out.read_bytes()
    complete = data.rfind(b"\n") + 1  # 0 when no line is complete
    ids: dict[str, dict] = {}
    for number, line in enumerate(data[:complete].decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"{out}:{number}: not a JSON record") from None
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError(f"{out}:{number}: record has no id")
        if record.get("manifest_id") != expected_manifest_id:
            raise ValueError(f"{out}:{number}: record belongs to another run "
                             f"(manifest_id {record.get('manifest_id')!r})")
        key = str(record["id"])
        if key in ids:
            raise ValueError(f"{out}:{number}: duplicate id {record['id']!r}")
        ids[key] = record
    return ids, complete


def calls_path(out: Path) -> Path:
    return out.with_name(out.name + ".calls.jsonl")


USAGE_FIELDS = frozenset({"id", "index", "schema", "input_tokens", "output_tokens", "complete"})  # plan P14


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _row_problem(row: dict) -> str | None:
    """Why ``row`` is not a P14 usage row; None when it is."""
    if set(row) != USAGE_FIELDS:
        return f"usage row fields {sorted(row)} are not {sorted(USAGE_FIELDS)}"
    if not _count(row["index"]):
        return f"usage row index {row['index']!r} is not an int >= 0"
    if not isinstance(row["schema"], str) or not row["schema"]:
        return f"usage row schema {row['schema']!r} is not a stage name"
    tokens = (row["input_tokens"], row["output_tokens"])
    if tokens != (None, None) and not all(_count(value) for value in tokens):
        return f"usage row input_tokens/output_tokens {tokens!r} are not both null or both ints >= 0"
    if type(row["complete"]) is not bool:
        return f"usage row complete {row['complete']!r} is not a boolean"
    if tokens == (None, None) and row["complete"]:
        return "usage row is complete without token usage"
    return None


USAGE_TELEMETRY = ("llm_calls", "llm_calls_by_stage", "tokens", "tokens_by_stage")  # every ExperimentRunner record
TOKEN_FIELDS = frozenset({"input", "output", "total", "complete", "responses_without_usage", "failed_calls",
                          "estimated_cost_usd"})  # experiment.token_record
STAGE_TOKEN_FIELDS = frozenset({"calls", "input_tokens", "output_tokens", "complete"})  # experiment._tokens_by_stage


def _telemetry_problem(record: dict) -> str | None:
    """Why a completed record does not state its LLM usage as an ExperimentRunner record does; None when it does.

    ``telemetry`` must be an object with every ``USAGE_TELEMETRY`` field (a missing field is never read as null).
    ``llm_calls``: int >= 0; ``llm_calls_by_stage``: stage name -> int >= 1, summing to ``llm_calls``.
    ``tokens_by_stage`` null means no TokenUsage meter, so ``tokens`` is null too; otherwise it has one exact
    ``STAGE_TOKEN_FIELDS`` entry per stage of ``llm_calls_by_stage`` with its call count. ``tokens`` null means no
    response reported usage (so the stages counted no tokens); otherwise it has the exact ``TOKEN_FIELDS``,
    ``total`` = ``input`` + ``output``, ``complete`` exactly when no response lacked usage and no call failed (and
    as every stage's ``complete``), ``input``/``output`` the stage sums, and a cost (a decimal string) only when
    complete. Nothing is filled in or estimated.
    """
    if "telemetry" not in record:
        return "the record has no telemetry"
    telemetry = record["telemetry"]
    if not isinstance(telemetry, dict):
        return f"the record's telemetry is {'null' if telemetry is None else type(telemetry).__name__}, not an object"
    for field in USAGE_TELEMETRY:
        if field not in telemetry:
            return f"the record's telemetry has no {field}"
    calls, stages = telemetry["llm_calls"], telemetry["llm_calls_by_stage"]
    tokens, by_stage = telemetry["tokens"], telemetry["tokens_by_stage"]
    if not _count(calls):
        return f"telemetry.llm_calls {calls!r} is not an int >= 0"
    if not isinstance(stages, dict) or not all(isinstance(name, str) and name and _count(count) and count > 0
                                               for name, count in stages.items()):
        return f"telemetry.llm_calls_by_stage {stages!r} is not a map of stage names to call counts >= 1"
    if sum(stages.values()) != calls:
        return f"telemetry.llm_calls_by_stage {stages!r} sums to {sum(stages.values())}, not llm_calls {calls}"
    if by_stage is None:
        if tokens is not None:
            return "telemetry.tokens is stated, but tokens_by_stage is null (no token usage meter)"
        return None
    if not isinstance(by_stage, dict) or set(by_stage) != set(stages):
        shown = sorted(by_stage) if isinstance(by_stage, dict) else repr(by_stage)
        return f"telemetry.tokens_by_stage stages {shown} are not llm_calls_by_stage's {sorted(stages)}"
    for name, entry in sorted(by_stage.items()):
        if (not isinstance(entry, dict) or set(entry) != STAGE_TOKEN_FIELDS or type(entry["complete"]) is not bool
                or not all(_count(entry[field]) for field in ("calls", "input_tokens", "output_tokens"))):
            return (f"telemetry.tokens_by_stage[{name!r}] {entry!r} is not {sorted(STAGE_TOKEN_FIELDS)} "
                    "(ints >= 0 and a boolean complete)")
        if entry["calls"] != stages[name]:
            return (f"telemetry.tokens_by_stage[{name!r}].calls {entry['calls']} is not llm_calls_by_stage's "
                    f"{stages[name]}")
    stage_sums = (sum(entry["input_tokens"] for entry in by_stage.values()),
                  sum(entry["output_tokens"] for entry in by_stage.values()))
    stage_complete = all(entry["complete"] for entry in by_stage.values())
    if tokens is None:
        if stage_sums != (0, 0):
            return f"telemetry.tokens is null (no response reported usage), but tokens_by_stage counts {stage_sums}"
        return None
    if not isinstance(tokens, dict) or set(tokens) != TOKEN_FIELDS:
        shown = sorted(tokens) if isinstance(tokens, dict) else repr(tokens)
        return f"telemetry.tokens fields {shown} are not {sorted(TOKEN_FIELDS)}"
    counts = ("input", "output", "total", "responses_without_usage", "failed_calls")
    if not all(_count(tokens[field]) for field in counts) or type(tokens["complete"]) is not bool:
        return f"telemetry.tokens {tokens!r}: {', '.join(counts)} must be ints >= 0 and complete a boolean"
    if not calls:
        return "telemetry.tokens is stated for a record without LLM calls"
    if tokens["total"] != tokens["input"] + tokens["output"]:
        return f"telemetry.tokens.total {tokens['total']} is not input + output ({tokens['input'] + tokens['output']})"
    if tokens["complete"] != (tokens["responses_without_usage"] == 0 and tokens["failed_calls"] == 0):
        return (f"telemetry.tokens.complete {tokens['complete']} contradicts responses_without_usage "
                f"{tokens['responses_without_usage']} and failed_calls {tokens['failed_calls']}")
    cost = tokens["estimated_cost_usd"]
    if cost is not None:
        try:
            valid = isinstance(cost, str) and Decimal(cost).is_finite() and Decimal(cost) >= 0
        except InvalidOperation:
            valid = False
        if not valid or not tokens["complete"]:
            return f"telemetry.tokens.estimated_cost_usd {cost!r} is not null or a decimal string of complete tokens"
    if (tokens["input"], tokens["output"]) != stage_sums:
        return (f"telemetry.tokens (input, output) {(tokens['input'], tokens['output'])} are not tokens_by_stage's "
                f"sums {stage_sums}")
    if tokens["complete"] != stage_complete:
        return f"telemetry.tokens.complete {tokens['complete']} is not tokens_by_stage's {stage_complete}"
    return None


def _reconcile(record: dict, rows: list[dict]) -> str | None:
    """Why the usage rows of one completed record do not reconcile with it (P14, spec §11.7); None when they do.

    The record's usage telemetry must first be valid (``_telemetry_problem``). Its rows' indices are 0..n-1, each
    once, n = ``telemetry.llm_calls``; their stage counts are ``llm_calls_by_stage``; with ``tokens_by_stage`` null
    (no TokenUsage) every row is null and not complete, otherwise no row is null and the per-stage sums are
    ``tokens_by_stage`` (and so, through it, ``tokens``); a stated ``tokens`` counts at least one missing usage or
    failed call per incomplete row.
    """
    problem = _telemetry_problem(record)
    if problem is not None:
        return problem
    telemetry = record["telemetry"]
    indices = Counter(row["index"] for row in rows)
    for index, times in sorted(indices.items()):
        if times > 1:
            return f"usage row index {index} appears {'twice' if times == 2 else f'{times} times'}"
    expected = telemetry["llm_calls"]
    for index in range(expected):
        if index not in indices:
            return f"usage row index {index} is missing ({len(rows)} rows for {expected} LLM calls)"
    beyond = sorted(index for index in indices if index >= expected)
    if beyond:
        return f"usage row index {beyond[0]} is beyond the record's {expected} LLM calls"
    stages = telemetry["llm_calls_by_stage"]
    counted = dict(Counter(row["schema"] for row in rows))
    if stages != counted:
        return f"llm_calls_by_stage {stages!r} is not the rows' {counted}"
    nulls = [row["input_tokens"] is None for row in rows]
    stated = telemetry["tokens_by_stage"]
    if stated is None:
        if not all(nulls) or any(row["complete"] for row in rows):
            return "tokens_by_stage is null (no token usage), but a usage row carries tokens or is complete"
        return None
    if any(nulls):
        return f"tokens_by_stage {stated!r} is stated, but a usage row has null tokens"
    sums: dict[str, dict[str, object]] = {}
    for row in rows:
        entry = sums.setdefault(row["schema"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "complete": True})
        entry["calls"] += 1
        entry["input_tokens"] += row["input_tokens"]
        entry["output_tokens"] += row["output_tokens"]
        entry["complete"] = entry["complete"] and row["complete"]
    if stated != sums:
        return f"tokens_by_stage {stated!r} is not the rows' {sums}"
    tokens = telemetry["tokens"]
    if tokens is not None:
        rows_total = (sum(row["input_tokens"] for row in rows), sum(row["output_tokens"] for row in rows),
                      all(row["complete"] for row in rows))
        stated_total = (tokens["input"], tokens["output"], tokens["complete"])
        if stated_total != rows_total:
            return f"tokens (input, output, complete) {stated_total} are not the rows' {rows_total}"
        incomplete = sum(not row["complete"] for row in rows)
        if tokens["responses_without_usage"] + tokens["failed_calls"] < incomplete:
            return (f"tokens count {tokens['responses_without_usage']} responses without usage and "
                    f"{tokens['failed_calls']} failed calls for {incomplete} incomplete usage rows")
    return None


def reconcile_usage_rows(calls: Path, records: dict[str, dict]) -> tuple[list[str] | None, int]:
    """The sidecar lines to keep (those of ``records``, the completed records by ``str(id)``) and how many rows of
    unfinished questions are dropped. Reads only: nothing is written here.

    A final line without its newline (an interrupted write) is dropped; any other line that is not a JSON row with
    an id is an error. Every row of a completed record must be a P14 row with that record's id, and its rows must
    reconcile with it (``_reconcile``). A missing ``calls`` is an error unless every completed record has valid
    usage telemetry and reconciles with no row (each states 0 LLM calls and no stage, token or usage total): the
    lines are then None. Raises ValueError, naming the line or the record.
    """
    if not calls.is_file():
        for record in records.values():  # the stated call counts are trusted only once their telemetry is valid
            problem = _telemetry_problem(record)
            if problem is not None:
                raise ValueError(f"{calls} is missing and completed record {record['id']!r}: {problem}; its usage "
                                 "rows cannot be verified or reconstructed")
        total = sum(record["telemetry"]["llm_calls"] for record in records.values())
        if total:
            raise ValueError(f"{calls} is missing, but the completed records state {total} LLM calls; their usage "
                             "rows cannot be reconstructed")
        for record in records.values():  # the same reconciliation as with a sidecar, against no row
            problem = _reconcile(record, [])
            if problem is not None:
                raise ValueError(f"{calls} is missing and completed record {record['id']!r}: {problem}")
        return None, 0
    data = calls.read_bytes()
    complete = data.rfind(b"\n") + 1
    kept, dropped = [], 0 if complete == len(data) else 1
    rows: dict[str, list[dict]] = {key: [] for key in records}
    for number, line in enumerate(data[:complete].decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"{calls}:{number}: not a JSON usage row") from None
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"{calls}:{number}: usage row has no id")
        record = records.get(str(row["id"]))
        if record is None:  # a question without a complete record: run again, its rows are dropped
            dropped += 1
            continue
        problem = _row_problem(row)
        if problem is None and json.dumps(row["id"]) != json.dumps(record["id"]):
            problem = f"usage row id {row['id']!r} is not the record's id"
        if problem is not None:
            raise ValueError(f"{calls}:{number}: completed record {record['id']!r}: {problem}")
        rows[str(row["id"])].append(row)
        kept.append(line + "\n")
    for key, record in records.items():
        problem = _reconcile(record, rows[key])
        if problem is not None:
            raise ValueError(f"{calls}: completed record {record['id']!r}: {problem}")
    return kept, dropped


def write_usage_rows(calls: Path, kept: list[str]) -> None:
    """Rewrite ``calls`` with ``kept`` through a temporary file and ``os.replace``."""
    temporary = calls.with_name(calls.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(kept)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, calls)


def _manifest_differences(old: object, new: dict) -> list[str]:
    if not isinstance(old, dict):
        return ["<whole manifest>"]
    return sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key))


def _price(text: str | None) -> Decimal | None:
    if text is None:
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # absent when stdout is redirected to a StringIO
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", choices=ALL_SYSTEMS, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--db", type=Path,
                        default=_env_path("FINAGENT_DB", REPO_ROOT / "data" / "databases" / "corpus.sqlite3"))
    parser.add_argument("--bm25-dir", type=Path,
                        default=_env_path("FINAGENT_BM25_DIR", REPO_ROOT / "data" / "indexes" / "bm25"))
    parser.add_argument("--chroma-dir", type=Path, default=_env_path("FINAGENT_CHROMA_DIR", None))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=None,
                        help="sampling temperature sent to the provider (default: provider default)")
    parser.add_argument("--seed", type=int, default=None,
                        help="sampling seed sent to the provider (default: none)")
    parser.add_argument("--ids", default=None, help="comma-separated ids to run (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="run at most N questions")
    parser.add_argument("--resume", action="store_true", help="skip ids already in --out")
    parser.add_argument("--official", action="store_true",
                        help="benchmark run: require a clean git tree (also when resuming)")
    parser.add_argument("--input-price-per-mtok", type=_price, default=None, metavar="USD")
    parser.add_argument("--output-price-per-mtok", type=_price, default=None, metavar="USD")
    args = parser.parse_args(argv)

    if not args.questions.is_file():
        parser.error(f"questions file not found: {args.questions}")
    if not args.db.is_file():
        parser.error(f"database not found: {args.db} (pass --db or set FINAGENT_DB)")
    if not args.bm25_dir.is_dir():
        parser.error(f"BM25 index directory not found: {args.bm25_dir}")
    if args.chroma_dir is None or not args.chroma_dir.is_dir():
        parser.error("--chroma-dir (or FINAGENT_CHROMA_DIR) must name the Chroma index directory: "
                     "both systems use hybrid_rerank retrieval")
    if not args.out.parent.is_dir():
        parser.error(f"output directory does not exist: {args.out.parent}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    if (args.input_price_per_mtok is None) != (args.output_price_per_mtok is None):
        parser.error("give both --input-price-per-mtok and --output-price-per-mtok, or neither")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is not set")
    if args.official:
        problems = clean_tree_problems(REPO_ROOT)
        if problems:
            parser.error(f"--official needs a clean git tree: {', '.join(problems)}")

    try:
        questions = read_questions(args.questions)
    except (ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    if args.ids is not None:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        unknown = wanted - {str(q["id"]) for q in questions}
        if unknown:
            parser.error(f"ids not in the questions file: {sorted(unknown)}")
        questions = [q for q in questions if str(q["id"]) in wanted]

    pricing = (None if args.input_price_per_mtok is None
               else Pricing(args.input_price_per_mtok, args.output_price_per_mtok))
    layer = default_layer()  # one instance for the manifest and the agent (spec 5.8)
    try:  # resolved once: the manifest records exactly what the paraphraser is given
        planner = load_paraphrase_settings()
    except ValueError as error:  # pydantic's ValidationError is a ValueError
        parser.error(f"invalid planner settings (FINAGENT_PARAPHRASE_*): {error}")
    try:  # resolved once too: the manifest records exactly the config the runner and its agent are given
        orchestrator = load_orchestrator_config(args.system)
    except ValueError as error:
        parser.error(f"invalid orchestrator settings (FINAGENT_ORCHESTRATOR_*): {error}")
    manifest = run_manifest(args.system, model=args.model, temperature=args.temperature, seed=args.seed,
                            pricing=pricing, questions=args.questions, db=args.db,
                            bm25_dir=args.bm25_dir, chroma_dir=args.chroma_dir, repo_root=REPO_ROOT,
                            semantic=layer, official=args.official, paraphrase_settings=planner,
                            orchestrator=orchestrator)
    run_id = manifest_id(manifest)
    sidecar = manifest_path(args.out)
    usage_file = calls_path(args.out)

    done: dict[str, dict] = {}
    if args.out.exists() and args.out.stat().st_size > 0:
        if not args.resume:
            parser.error(f"{args.out} is not empty; pass --resume to continue it")
        if not sidecar.is_file():
            parser.error(f"cannot resume: {sidecar} is missing")
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        saved_version = saved.get("manifest_version") if isinstance(saved, dict) else None
        if saved_version != MANIFEST_VERSION:
            parser.error(f"cannot resume: {sidecar} has manifest version {saved_version}, this runner "
                         f"writes version {MANIFEST_VERSION} (it also records the planner settings); "
                         "write to a new --out instead")
        differences = _manifest_differences(saved, manifest)
        if differences:
            parser.error(f"cannot resume: the run manifest differs in {differences}; "
                         "write to a new --out instead")
        try:
            done, complete = existing_records(args.out, run_id)
        except ValueError as error:
            parser.error(f"cannot resume: {error}")
        try:  # every completed record's rows are reconciled before anything is changed (P14, spec §11.7)
            kept, rows_dropped = reconcile_usage_rows(usage_file, done)
        except ValueError as error:
            parser.error(f"cannot resume: {error}")
        if kept is None:
            usage_file.write_bytes(b"")
            print(f"{usage_file} was missing; no completed record needs a usage row (each states 0 LLM "
                  "calls): created it empty", file=sys.stderr)
        else:
            write_usage_rows(usage_file, kept)
            if rows_dropped:
                print(f"removed {rows_dropped} usage rows of unfinished questions from {usage_file}",
                      file=sys.stderr)
        dropped = args.out.stat().st_size - complete
        if dropped:
            with open(args.out, "r+b") as handle:
                handle.truncate(complete)
            print(f"removed an incomplete final line ({dropped} bytes) from {args.out}", file=sys.stderr)
    else:
        sidecar.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        usage_file.write_bytes(b"")

    questions = [q for q in questions if str(q["id"]) not in done]
    if args.limit is not None:
        questions = questions[:args.limit]

    runner = open_runner(args.system, db=args.db, bm25_dir=args.bm25_dir, chroma_dir=args.chroma_dir,
                         model=args.model, temperature=args.temperature, seed=args.seed,
                         pricing=pricing, manifest=manifest, manifest_id=run_id, semantic=layer,
                         paraphrase_settings=planner, orchestrator=orchestrator)
    print(f"{args.system}: {len(questions)} questions ({len(done)} already done) → {args.out} "
          f"[manifest {run_id[:12]}]")
    counts: dict[str, int] = {}
    with open(args.out, "a", encoding="utf-8") as out, open(usage_file, "a", encoding="utf-8") as calls:
        for item in questions:
            record = runner.run(item["id"], item["question"], item["qa_history"])
            rows = runner.last_calls  # required: every runner reports its calls (plan P14)
            for index, row in enumerate(rows):  # rows first: a resume drops those of an unfinished record
                calls.write(json.dumps({"id": item["id"], "index": index, **row}, ensure_ascii=False) + "\n")
            calls.flush()
            os.fsync(calls.fileno())
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            key = record["status"] if record["reason"] is None else f"{record['status']}:{record['reason']}"
            counts[key] = counts.get(key, 0) + 1
            print(f"id {item['id']}: {key}")
    print("summary:", json.dumps(dict(sorted(counts.items())), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
