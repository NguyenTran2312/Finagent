# Finagent experiment image: one image for all three arms (docs/reproducibility.md).
# Build context: a fresh LF clone of the commit to run, .git included, never a worktree.
# Data, indexes, models, outputs and credentials are mounted at run time, never copied in.
FROM python:3.14.10-slim-bookworm@sha256:e60ad028afdcdd14772a3d46decf0eaf616720f9102aeb4397a2045ff6718c3d

# 1 (default): refuse a build context with tracked changes or untracked files, so the image's
# git state is the commit it was built from. 0: development builds only; the run manifest then
# records the tree as dirty or untracked, and --official refuses to run.
ARG REQUIRE_CLEAN_TREE=1

# HTTPS mirrors: some networks rewrite plain-HTTP apt responses (signatures are checked either way).
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system safe.directory /app \
    && useradd --create-home --uid 10001 finagent

COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock \
    && pip check \
    && rm /tmp/requirements.lock

# Mount points; the named volumes for Chroma's runtime copy and BM25 inherit this ownership.
RUN mkdir -p /data/corpus /data/chroma /data/indexes/bm25 /models /app/outputs \
    && chown finagent:finagent /data/chroma /data/indexes/bm25 /app/outputs

WORKDIR /app
COPY --chown=finagent:finagent . /app
RUN if [ "$REQUIRE_CLEAN_TREE" = 1 ] && [ -n "$(git status --porcelain --untracked-files=all)" ]; then \
        git status --short; echo "build context is not a clean checkout" >&2; exit 1; \
    fi \
    && git rev-parse HEAD

ENV PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src:/app \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ANONYMIZED_TELEMETRY=False \
    FINAGENT_DB=/data/corpus/corpus.sqlite3 \
    FINAGENT_BM25_DIR=/data/indexes/bm25 \
    FINAGENT_CHROMA_DIR=/data/chroma/7121d2b324f27b82bfcee6d324e7e60d41779b72602cb74f745f5dee1fec8297

USER finagent
ENTRYPOINT ["sh", "/app/docker/entrypoint.sh"]
CMD ["python", "-X", "utf8", "scripts/run_experiment.py", "--help"]
