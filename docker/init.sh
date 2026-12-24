#!/bin/sh
# One-time initialization (docs/reproducibility.md). Never part of an experiment run.
#   1. verify the mounted artifacts against docker/artifacts.sha256;
#   2. build the BM25 index for this container's corpus path with the production builder, if it is
#      absent. An existing index built for another corpus path or mtime is never replaced silently:
#      initialization stops unless --rebuild-bm25 is given.
# Options: --skip-checksums  skip step 1 (a repeat initialization after a verified one)
#          --rebuild-bm25    rebuild the BM25 index even if one exists
set -eu
cd /app
skip_checksums=0
rebuild=0
for option in "$@"; do
    case "$option" in
        --skip-checksums) skip_checksums=1 ;;
        --rebuild-bm25) rebuild=1 ;;
        *) echo "init: unknown option $option" >&2; exit 2 ;;
    esac
done

if [ "$skip_checksums" = 0 ]; then
    sha256sum --strict --quiet -c docker/artifacts.sha256
    echo "init: artifact checksums OK"
fi

state=$(python -X utf8 - <<'EOF'
import os
from pathlib import Path
from indexing.bm25_store import read_manifest, sqlite_source_identity

directory = os.environ["FINAGENT_BM25_DIR"]
if not (Path(directory) / "bm25-table.json").is_file():
    print("absent")
elif read_manifest(directory, "bm25-table")["identity"] == sqlite_source_identity(
        os.environ["FINAGENT_DB"], chunk_types=("table",)):
    print("match")
else:
    print("mismatch")
EOF
)

case "$state" in
    match) [ "$rebuild" = 1 ] || { echo "init: BM25 index matches the mounted corpus"; exit 0; } ;;
    mismatch) [ "$rebuild" = 1 ] || {
        echo "init: the BM25 index was built for another corpus path or mtime; rerun with --rebuild-bm25" >&2
        exit 1; } ;;
    absent) ;;
    *) echo "init: unexpected BM25 state: $state" >&2; exit 1 ;;
esac

# The A8 index was built with --k 20 (bm25-table.json); k is stored, not used for ranking.
python -X utf8 src/main/build_indexes.py bm25 --db "$FINAGENT_DB" --chunk-types table \
    --bm25-dir "$FINAGENT_BM25_DIR" --k 20
echo "init: BM25 index built"
