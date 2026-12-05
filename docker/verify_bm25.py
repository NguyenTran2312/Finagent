"""BM25 retrieval-equivalence check for a rebuilt index (docs/reproducibility.md, V5).

Usage (from the repository root):
  python -X utf8 docker/verify_bm25.py fingerprint --db DB --bm25-dir DIR --reference REF [--out FILE]
  python -X utf8 docker/verify_bm25.py compare     --db DB --bm25-dir DIR --reference REF

Both commands load the index exactly as the runtime does: ``load_bm25`` with the production
``sqlite_source_identity`` of ``--db``, so an index built for another corpus path or mtime is
refused. The fingerprint holds digests, chunk ids and scores only, never document text:

- ``document_count``, the manifest ``k`` and ``docs_sha256`` (every document's text and metadata,
  in index order);
- for each request in ``REF["requests"]``: the candidate count after the production metadata filter
  and the full non-zero ranking from the production BM25 scorer (``rank_indices``), as chunk ids and
  scores. Its prefix is the ranking the experiment retriever uses (``k=10``, ``depth=20``).

``compare`` passes only when counts, ``k``, digest, candidate counts and chunk-id order are equal
and every score is within a relative ``1e-9`` of the reference. Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):  # the pickled BM25 imports preprocess.cleaner
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

BM25_NAME = "bm25-table"
SCORE_REL_TOL = 1e-9
REQUEST_KEYS = ("ticker", "scope", "report_year", "leaf_id")


def docs_digest(documents) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(json.dumps({"text": document.page_content, "metadata": document.metadata},
                                 ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def rank_request(bm25, request: dict, query: str) -> dict:
    """The production candidate filter and BM25 scorer, as ``HybridTableRetriever.rank`` uses them."""
    from src.main.refine_questions import filter_document_indices, rank_indices
    from src.retrieval.filters import normalize_metadata_filters

    filters = normalize_metadata_filters({"tickers": [request["ticker"].strip().upper()],
                                          "years": [request["report_year"]],
                                          "scopes": [request["scope"]]})
    indices = filter_document_indices(bm25.docs, filters)
    documents, scores = rank_indices(bm25, query, indices, len(indices))
    return {**{key: request[key] for key in REQUEST_KEYS}, "query": query, "candidates": len(indices),
            "ranked": [document.metadata["chunk_id"] for document in documents], "scores": scores}


def fingerprint(bm25, k: int, requests: list[dict], query_for) -> dict:
    return {"document_count": len(bm25.docs), "k": k, "docs_sha256": docs_digest(bm25.docs),
            "requests": [rank_request(bm25, request, query_for(request)) for request in requests]}


def compare(reference: dict, observed: dict) -> list[str]:
    """Every difference between two fingerprints; empty when they are equivalent."""
    problems = [f"{field}: reference {reference[field]!r}, observed {observed[field]!r}"
                for field in ("document_count", "k", "docs_sha256") if reference[field] != observed[field]]
    if len(reference["requests"]) != len(observed["requests"]):
        return problems + [f"request count: reference {len(reference['requests'])}, "
                           f"observed {len(observed['requests'])}"]
    for expected, actual in zip(reference["requests"], observed["requests"]):
        name = "/".join(str(expected[key]) for key in REQUEST_KEYS)
        for field in (*REQUEST_KEYS, "query", "candidates", "ranked"):
            if expected[field] != actual[field]:
                problems.append(f"{name}: {field} differs")
        # A truncated score array is malformed: zip would otherwise compare only its prefix.
        malformed = [f"{name}: {side} has {len(entry['scores'])} scores for {len(entry['ranked'])} ranked ids"
                     for side, entry in (("reference", expected), ("observed", actual))
                     if len(entry["scores"]) != len(entry["ranked"])]
        problems.extend(malformed)
        if expected["ranked"] == actual["ranked"] and not malformed:
            for position, (a, b) in enumerate(zip(expected["scores"], actual["scores"])):
                if not (math.isfinite(b) and math.isclose(a, b, rel_tol=SCORE_REL_TOL, abs_tol=0.0)):
                    problems.append(f"{name}: score at position {position} {b!r} != {a!r}")
    return problems


def _query_for(request: dict) -> str:
    from src.retrieval.table_retriever import table_query
    from src.semantic import default_layer

    layer = default_layer()
    return table_query(layer.tree.leaf(request["leaf_id"], layer.templates.get(request["ticker"])))


def _observe(args) -> dict:
    from src.indexing.bm25_store import load_bm25, read_manifest, sqlite_source_identity

    bm25 = load_bm25(args.bm25_dir, BM25_NAME,
                     expected_identity=sqlite_source_identity(args.db, chunk_types=("table",)))
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    requests = [{key: request[key] for key in REQUEST_KEYS} for request in reference["requests"]]
    return fingerprint(bm25, read_manifest(args.bm25_dir, BM25_NAME)["k"], requests, _query_for)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("fingerprint", "compare"))
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--bm25-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="fingerprint: write here instead of stdout")
    args = parser.parse_args(argv)
    observed = _observe(args)
    if args.command == "fingerprint":
        text = json.dumps(observed, ensure_ascii=False, indent=1) + "\n"
        if args.out:
            args.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(text)
        return 0
    problems = compare(json.loads(args.reference.read_text(encoding="utf-8"))["bm25"], observed)
    for problem in problems:
        print(f"FAIL {problem}")
    print(f"BM25 equivalence: {'FAIL' if problems else 'PASS'} "
          f"({observed['document_count']:,} documents, {len(observed['requests'])} requests)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
