"""V6 and V7: GPU retrieval-stack checks (docs/reproducibility.md). No LLM call.

Usage (from the repository root, inside the image, with a GPU):
  python -X utf8 docker/verify_retrieval.py chroma --expected-fingerprint FP          # V6
  python -X utf8 docker/verify_retrieval.py rank --reference docker/bm25-reference.json  # V7

Paths default to ``FINAGENT_DB``, ``FINAGENT_BM25_DIR`` and ``FINAGENT_CHROMA_DIR``.

``chroma`` (V6) recomputes the Chroma content fingerprint as the dense index builder computed it:
``chroma_cache_identity`` over the production table documents of ``--db`` and the fp16 BGE-M3
embeddings on cuda. It fails closed. Nothing is opened unless ``--chroma-dir`` is named by
``--expected-fingerprint`` and the recomputed fingerprint equals it. The index is then opened only
through the production snapshot loader ``load_chroma_cache``: the read-only source is copied once to
``<chroma-dir parent>/loaded/<sha>`` (the copy the experiments reuse) and only the copy is opened.
The check also compares the vector count with the corpus and requires the source
``chroma.sqlite3`` to be unchanged.

``rank`` (V7) opens the table retriever exactly as the experiment agent does
(``open_table_retriever(db, bm25_dir, chroma_dir=..., mode="hybrid_rerank")`` with its production
defaults: cuda, fp16, ``k=10``, ``depth=20``), ranks every reference request and compares the
ranked chunk ids with ``a8_hybrid_rerank``, the lists recorded by the A8-2 runs. Criterion (fixed
before any run): on the A8 GPU every list must be equal. On another GPU, fp16 query embeddings and
reranker scores may reorder near-ties; differences are reported as they are, never adjusted.

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):  # the pickled BM25 imports preprocess.cleaner
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _env(name: str) -> str | None:
    return os.environ.get(name) or None


def _stat(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def verify_chroma(db, chroma_dir, expected: str) -> list[str]:
    """V6 problems; empty when the fingerprint matches and the snapshot copy opens complete."""
    from src.indexing.chroma import chroma_cache_identity, load_chroma_cache
    from src.indexing.embedding import get_embeddings
    from src.retrieval.dense import prepare_dense_documents
    from src.retrieval.sqlite_corpus import load_sqlite_corpus_documents
    from src.retrieval.table_retriever import COLLECTION

    source = Path(chroma_dir).resolve()
    if source.name != expected:
        return [f"{source} is not named by the expected fingerprint {expected}; nothing was opened"]
    before = _stat(source / "chroma.sqlite3")
    # The dense builder's inputs: table chunks, Chroma metadata, fp16 BGE-M3 with default settings.
    documents = prepare_dense_documents(load_sqlite_corpus_documents(db, chunk_types=("table",)))
    embeddings = get_embeddings(device="cuda", fp16=True)
    observed = chroma_cache_identity(documents, embeddings)
    if observed != expected:
        return [f"content fingerprint {observed} != expected {expected}; the index was not opened"]
    print(f"Content fingerprint {observed} recomputed from {len(documents):,} table documents")
    store = load_chroma_cache(embeddings, source, collection_name=COLLECTION, cache_root=source.parent)
    problems = []
    count = len(store.get(include=[])["ids"])
    if count != len(documents):
        problems.append(f"the snapshot holds {count:,} vectors for {len(documents):,} documents")
    if _stat(source / "chroma.sqlite3") != before:
        problems.append(f"the source {source / 'chroma.sqlite3'} changed")
    return problems


def verify_rank(args) -> int:
    from src.retrieval.table_retriever import open_table_retriever
    from src.semantic import default_layer

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    layer = default_layer()
    retriever = open_table_retriever(args.db, args.bm25_dir, chroma_dir=args.chroma_dir,
                                     mode="hybrid_rerank")
    differences = 0
    for request in reference["requests"]:
        leaf = layer.tree.leaf(request["leaf_id"], layer.templates.get(request["ticker"]))
        ranked = retriever.rank(request["ticker"], request["scope"], request["report_year"], leaf)
        observed = [item.chunk_id for item in sorted(ranked, key=lambda item: item.rank)]
        expected = request["a8_hybrid_rerank"]
        name = f"{request['ticker']}/{request['scope']}/{request['report_year']}/{request['leaf_id']}"
        if observed == expected:
            print(f"EQUAL {name} ({len(observed)} tables)")
            continue
        differences += 1
        print(f"DIFF  {name}")
        print(f"      a8:       {expected}")
        print(f"      observed: {observed}")
    total = len(reference["requests"])
    print(f"Retrieval stack vs A8-2: {total - differences}/{total} lists equal")
    return 1 if differences else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("chroma", "rank"))
    parser.add_argument("--expected-fingerprint", help="chroma: the content fingerprint to require")
    parser.add_argument("--reference", type=Path, help="rank: docker/bm25-reference.json")
    parser.add_argument("--db", default=_env("FINAGENT_DB"))
    parser.add_argument("--bm25-dir", default=_env("FINAGENT_BM25_DIR"))
    parser.add_argument("--chroma-dir", default=_env("FINAGENT_CHROMA_DIR"))
    args = parser.parse_args(argv)
    if not (args.db and args.chroma_dir):
        parser.error("--db and --chroma-dir (or the FINAGENT_* variables) are required")
    if args.command == "chroma":
        if not args.expected_fingerprint:
            parser.error("chroma needs --expected-fingerprint")
        problems = verify_chroma(args.db, args.chroma_dir, args.expected_fingerprint)
        for problem in problems:
            print(f"FAIL {problem}")
        print(f"Chroma fingerprint and snapshot: {'FAIL' if problems else 'PASS'}")
        return 1 if problems else 0
    if not (args.reference and args.bm25_dir):
        parser.error("rank needs --reference and --bm25-dir (or FINAGENT_BM25_DIR)")
    return verify_rank(args)


if __name__ == "__main__":
    raise SystemExit(main())
