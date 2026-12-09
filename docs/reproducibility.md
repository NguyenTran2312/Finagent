# Reproducing Finagent experiments in Docker

This document covers **artifact-based experiment reproducibility**. One image runs all three arms
(`advanced_rag`, `fixed_adaptive_rag`, `dynamic_agentic_rag`) through the unchanged production CLI
`scripts/run_experiment.py`.

**Data sources:**
- The corpus and the Chroma index are the checksummed artifacts that the experiments used.
- The BM25 index is rebuilt in the target environment by the production builder.

**Two kinds of reproducibility are kept apart:**

| | Artifact-based (this document) | Source-to-corpus reconstruction |
|---|---|---|
| Starts from | `corpus.sqlite3`, Chroma `7121d2b3…`, two pinned model snapshots | ViFinQA OCR texts at revision `0450088a…` (`download_data.py`) |
| Corpus, Chroma | byte-identical (SHA-256) | not available: the program that wrote the SQLite corpus is lost |
| BM25 | rebuilt; logically equivalent, verified against a reference (V5) | — |
| Status | supported | deferred; no repository code rebuilds the SQLite corpus |

**What the corpus checksum does and does not prove.** The corpus SHA-256 was first recorded on
2026-12-04.
- The A8 live-verification runs recorded only the corpus path, size and `mtime_ns`.
- These equal the hashed file. That is consistent with an unchanged file, but it does not prove
  byte identity during those runs.

## 1. Requirements
- **Host:**
  - Linux, or Windows with Docker Desktop and WSL2;
  - Docker Engine with BuildKit;
  - an NVIDIA GPU with a driver that supports CUDA 12.6, plus the NVIDIA Container Toolkit (the
    `nvidia` runtime).
- **Disk:** about 17 GB for the artifact bundle, about 13 GB for the image, 2.9 GB for the Chroma
  runtime copy and 0.7 GB for BM25.
- **Memory:** the BM25 build loads all 146,246 table chunks; its measured peak is 5.8 GiB. Give
  Docker at least 8 GB.
- **Access:** internal access to the artifact bundle (section 2).
  - Data artifacts are **not** published or redistributed until licensing and access permissions
    are established.
  - The image contains the tracked questions file, so it must not be pushed to a public registry.

## 2. Artifact bundle
The bundle `finagent-artifacts-v1` is obtained by internal transfer only:

```text
finagent-artifacts-v1/
  corpus/corpus.sqlite3                     11,529,183,232 bytes, SHA-256 89496a69…7eb8
  chroma/7121d2b3…/                         fp16 BGE-M3 table index, 146,246 vectors
  hf/hub/models--BAAI--bge-m3/              revision 5617a9f61b028005a4858fdac845db406aefb181
  hf/hub/models--BAAI--bge-reranker-base/   revision 2cfc18c9415c912f9d8155881c133215df768a70
  SHA256SUMS                                bundle-relative checksums
  PROVENANCE.json                           origin, revisions, input digest, licence notes
```

**Model pinning.** Each model directory holds only the pinned snapshot, its `refs/main` (which names
that revision) and its `.no_exist` markers. Offline loading (`HF_HUB_OFFLINE=1`) resolves
`refs/main`, so the code needs no revision argument. `docker/artifacts.sha256` checks the weights
and `refs/main` alike.

**Fetching the models.** To fetch them instead of copying them, download each model at its revision
into a Hugging Face cache, write the revision into `refs/main`, and keep only that snapshot:

```sh
hf download BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 --cache-dir <bundle>/hf/hub
```

Verification (section 4) then decides whether the result is accepted.

**Checksums.** `docker/artifacts.sha256` lists every mounted file under its container path. It is
checked by `docker/init.sh`.

## 3. Build
Build from a **fresh clone at the commit to run**, with LF line endings and `.git` included. Never
build from a worktree, whose `.git` is a pointer file, or from `git archive`.

```sh
git clone --no-checkout -c core.autocrlf=false <repository> finagent-ctx
git -C finagent-ctx checkout --detach <commit>
docker build -t finagent:<commit12> finagent-ctx
docker image inspect --format '{{.Id}}' finagent:<commit12>     # record the image id with every run
```

**Dockerfile pins:**
- the base image `python:3.14.10-slim-bookworm` by digest;
- the hash-locked `requirements.lock`, installed with `--require-hashes --no-deps`, then
  `pip check`.

**Clean tree.** The build refuses a context whose git tree has tracked changes or untracked files.
`--build-arg REQUIRE_CLEAN_TREE=0` exists only for development builds of uncommitted work. Such an
image records `dirty`/`untracked` in every run manifest, and `--official` refuses to run in it.

**Build context contents.** `.dockerignore` lists only git-ignored paths (`.env*`, virtual
environments, caches, data artifacts, `outputs/`). Data, models, keys and outputs never enter the
image.

## 4. Initialize and verify (once per machine, no LLM calls)
**Shared mounts.** Every command below uses the same mounts. Define them once:

```sh
B=<path to finagent-artifacts-v1>
C=7121d2b324f27b82bfcee6d324e7e60d41779b72602cb74f745f5dee1fec8297
MOUNTS="-v $B/corpus/corpus.sqlite3:/data/corpus/corpus.sqlite3:ro \
  -v finagent-chroma:/data/chroma -v $B/chroma/$C:/data/chroma/$C:ro \
  -v $B/hf:/models:ro"
```

**Mount layout:**
- `finagent-chroma` is a named volume. The runtime copies the read-only Chroma index into
  `/data/chroma/loaded/<key>` once (about 2.9 GB) and reuses it.
- The corpus and the BM25 index are bound by path and `mtime_ns` (section 6). Always mount the
  corpus at the same container path from the same host file, and never modify that file.
- On a native Linux host, prepare the bind-mount permissions first (section 5, "Native Linux
  hosts").

**Initialize:**

```sh
docker run --rm $MOUNTS -v finagent-bm25:/data/indexes/bm25 finagent:<commit12> sh docker/init.sh
```

`init.sh` does three things:
1. It verifies every artifact checksum.
2. It builds the BM25 index into the `finagent-bm25` volume with the production builder
   (`src/main/build_indexes.py bm25 --chunk-types table --k 20`), if no index exists.
3. If an index exists that was built for another corpus path or mtime, it stops; `--rebuild-bm25`
   replaces it explicitly.

Experiments never build BM25.

**Verification:**

| Step | Command (`docker run --rm $MOUNTS -v finagent-bm25:/data/indexes/bm25:ro finagent:<commit12> …`) | Pass |
|---|---|---|
| V1 | the build above | clean-tree check passed; image id recorded |
| V2 | `python -X utf8 -m unittest discover -s tests` and `python -m compileall -q src config` | all pass |
| V3 | `git status --porcelain --untracked-files=all` and `python -c "from src.agent.experiment import clean_tree_problems; print(clean_tree_problems(__import__('pathlib').Path('/app')))"` | empty, `[]` |
| V4 | `sh docker/init.sh` (checksums) | `init: artifact checksums OK` |
| V5 | `python -X utf8 docker/verify_bm25.py compare --db /data/corpus/corpus.sqlite3 --bm25-dir /data/indexes/bm25 --reference docker/bm25-reference.json` | `BM25 equivalence: PASS` |
| V6 | `--gpus all … python -X utf8 docker/verify_retrieval.py chroma --expected-fingerprint 7121d2b324f27b82bfcee6d324e7e60d41779b72602cb74f745f5dee1fec8297` | `Chroma fingerprint and snapshot: PASS` |
| V7 | `--gpus all … python -X utf8 docker/verify_retrieval.py rank --reference docker/bm25-reference.json` | the hybrid-rerank lists equal the A8-2 records (14/14) on the A8 GPU; on another GPU, differences are recorded, never adjusted |
| V8 | V6 and V7 with `/models` read-only | no write error from the Hugging Face cache |

**What V6 checks:**
- It recomputes the Chroma content fingerprint from the mounted corpus and the pinned fp16 model,
  as the dense index builder computed it.
- It fails closed: nothing is opened unless the mounted directory is named by the expected
  fingerprint and the recomputed fingerprint equals it.
- It opens the index only through the production snapshot loader. The read-only source is copied
  once into `/data/chroma/loaded/<key>` (the copy that V7 and the experiments reuse), and only the
  copy is opened.
- It requires the vector count to equal the number of table chunks, and the source `chroma.sqlite3`
  to be unchanged.

**What V5 checks** (`docker/bm25-reference.json`):
- the document count, manifest `k` and a digest of every document's text and metadata;
- for the 14 retrieval requests of the development-exposed A8-2 questions Q564, Q47 and Q947, the
  candidate count and the full BM25 ranking.

**Pass criterion:** chunk-id order equal, and scores within a relative `1e-9`. The reference holds
no document text and no gold data.

## 5. Run experiments
The OpenAI key is mounted as a secret file. It is never passed with `-e`, `--env-file` or a build
argument, because those appear in `docker inspect` and in shell history. `docker/entrypoint.sh`
exports it into the container process only.

```sh
docker run --rm --gpus all $MOUNTS -v finagent-bm25:/data/indexes/bm25:ro \
  -v <host key file>:/run/secrets/openai_api_key:ro -v <runs dir>:/app/outputs \
  finagent:<commit12> python -X utf8 scripts/run_experiment.py \
  --system <advanced_rag|fixed_adaptive_rag|dynamic_agentic_rag> \
  --questions data/questions/questions.jsonl --out outputs/<run>/<system>.jsonl \
  --model gpt-6-luna --input-price-per-mtok <USD> --output-price-per-mtok <USD> [--ids …] [--official]
```

**Native Linux hosts: bind-mount permissions.** The container runs as UID 10001 (`finagent`), never
as root. Bind mounts keep the host's ownership and modes on Linux; Docker Desktop on Windows and
macOS does not enforce them. On a Linux host, prepare the mounts once:
- **UID 10001 on the host.** Check whether it belongs to a host account (`getent passwd 10001`). The
  grants below also apply to that account.
- **Bind-mount sources.** Create every bind-mount source before the first run. Docker otherwise
  creates a missing source directory as a root-owned directory.
- **Secret file.** Keep the key file owned by you with mode `0600`, and give UID 10001 read access to
  that file alone with an ACL. Keep it in a directory used only for the key. Never make the key file
  group- or world-readable.
  - **Clear old ACLs first.** Remove every existing extended ACL entry, then reset the mode, before
    granting access. Granting an ACL entry recalculates the mask, so an old entry that the mask
    hid would otherwise become effective again.
  - **Order matters.** Run `chmod` after `setfacl -b`: removing the ACL turns the old group entry
    back into the group mode bits.

  ```sh
  mkdir -p <key dir>
  setfacl -b -k <key dir>                 # remove extended and default ACL entries
  chmod 0700 <key dir>
  setfacl -m u:10001:x <key dir>          # search only: UID 10001 cannot list the directory
  setfacl -b <host key file>              # remove every extended ACL entry
  chmod 0600 <host key file>
  setfacl -m u:10001:r <host key file>
  getfacl -c <host key file>              # user::rw- user:10001:r-- group::--- mask::r-- other::---
  namei -l <host key file>                # the ancestors of <key dir> must allow search by UID 10001
  ```

  Do not change the ACLs of the ancestor directories for this. If one does not allow search by
  UID 10001, keep the key elsewhere.

  Without ACL support, give a dedicated copy to UID 10001 instead (`sudo chown 10001:10001
  <key copy>` and `sudo chmod 0400 <key copy>`). Keep it in a directory that others can search but
  not list (mode `0711`).
- **Output directory.** Create it before the run and grant UID 10001 write access, plus default
  ACLs so that you can read the files the container writes:

  ```sh
  mkdir -p <runs dir>
  chmod 0750 <runs dir>
  setfacl -m u:10001:rwx -m d:u:10001:rwx -m d:u:$(id -u):rwx <runs dir>
  ```

  Then create the directory of each run inside it, after the default ACLs are set, so that it
  inherits them. `--out outputs/<run>/<system>.jsonl` names this directory. A run directory created
  before the default ACLs does not inherit them; fix it with
  `setfacl -m u:10001:rwx -m d:u:10001:rwx -m d:u:$(id -u):rwx <runs dir>/<run>`, or create a new
  one.

  ```sh
  mkdir <runs dir>/<run>
  getfacl -c <runs dir>/<run>             # user:10001:rwx and default:user:10001:rwx
  ```

- **Artifact bundle.** UID 10001 needs read access to its files and search access to its
  directories. If the bundle is not readable by others, run `setfacl -R -m u:10001:rX <bundle>`.
- **Named volumes.** `finagent-chroma` and `finagent-bm25` take the image's ownership (UID 10001)
  and need no preparation.

Do not use `chmod 777`, world-readable credentials or `--user root`.

**Fairness.**
- Run one container per arm, sequentially and in a fixed order.
- Use the same image id, mounts, GPU and artifacts for every arm.
- The arms differ only by `--system`.
- Production presets, prompts and policies are those of the commit.

**What changes in the run manifest** (Manifest v4, unchanged) **compared with the Windows A8 runs:**
- **Absolute paths and mtimes:** `dataset.path`, `corpus`, `bm25.pickle`, `chroma.path`, and the
  BM25 `manifest_sha256`. `manifest_id` therefore differs by design; compare manifests field by
  field.
- **`dataset.sha256`:** in the LF checkout of the image it is `e9effc0d…`. A8 recorded `64a428d9…`
  from a Windows CRLF working copy of the same blob. The content is identical apart from line
  endings.
- **Corpus checksum:** the corpus SHA-256 lives in `PROVENANCE.json` and `docker/artifacts.sha256`,
  not in the manifest.

## 6. Notes
- **BM25 identity.** The index records the corpus's absolute path, size and `mtime_ns`, and the
  runtime refuses an index built for another corpus snapshot. A changed mount path, or a copy that
  changes the corpus mtime, needs `init.sh --rebuild-bm25` followed by V5.
- **Dependency lock.** `requirements.lock` was resolved by `uv pip compile` inside the pinned base
  image (the command is in its header). The resolution was constrained to the A8 venv's versions,
  so every package shared with A8 keeps its A8 version.
- **Dataset download.** `download_data.py` pins ViFinQA revision `0450088a…`. The experiments do not
  need it: the questions file is tracked, and the corpus is an artifact.
- **Licence.** `data/README.md` states that the underlying TiniX OCR corpus is CC BY-NC 4.0. That
  statement still has to be confirmed against the upstream dataset card.
  - The ViFinQA question annotations carry no explicit licence.
  - The source reports contain names and signatures of company officers and auditors.
  - BM25 and Chroma contain the corpus text in full.
