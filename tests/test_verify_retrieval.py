"""docker/verify_retrieval.py V6: fingerprint first, then only the production snapshot copy is opened.

The production ``chroma_cache_identity``, ``chroma_snapshot`` and ``load_chroma_cache`` run for real;
the corpus loader, the embedding model and the chromadb client are stubbed (no corpus, no GPU).
"""

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from src.indexing.chroma import chroma_cache_identity
from src.retrieval.dense import prepare_dense_documents

_SPEC = importlib.util.spec_from_file_location(
    "verify_retrieval", Path(__file__).resolve().parents[1] / "docker" / "verify_retrieval.py")
verify_retrieval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify_retrieval)

REQUIRED = {"doc_id": "d", "table_id": "t", "table_index": 0, "report_year": 2020, "rows_json": "[]"}


def _documents():
    return [Document(page_content=f"bảng {i}", metadata={"chunk_id": f"a:table:{i}", "page_ids": [i]})
            for i in range(3)]


def _embeddings():
    parameter = SimpleNamespace(dtype="torch.float16")
    return SimpleNamespace(model_name="BAAI/bge-m3", encode_kwargs={"normalize_embeddings": True},
                           _client=SimpleNamespace(max_seq_length=512, parameters=lambda: iter([parameter])))


FINGERPRINT = chroma_cache_identity(prepare_dense_documents(_documents()), _embeddings())


class _Store:
    vectors = 3

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def get(self, limit=None, include=None):
        if limit == 1:
            return {"ids": ["a:table:0"], "metadatas": [dict(REQUIRED)]}
        return {"ids": [f"a:table:{i}" for i in range(self.vectors)]}


class VerifyChromaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "chroma"
        self.client = MagicMock()
        self.client.list_collections.return_value = [SimpleNamespace(name="vifinqa_tables")]
        self.open_client = MagicMock(return_value=self.client)
        self.modules = {"chromadb": SimpleNamespace(PersistentClient=self.open_client),
                        "langchain_chroma": SimpleNamespace(Chroma=_Store)}
        self.load_documents = MagicMock(side_effect=lambda *args, **kwargs: _documents())
        self.get_embeddings = MagicMock(side_effect=lambda **kwargs: _embeddings())

    def _source(self, name):
        source = self.root / name
        source.mkdir(parents=True)
        (source / "chroma.sqlite3").write_bytes(b"sqlite")
        (source / "segment.bin").write_bytes(b"vectors")
        return source

    def _verify(self, source, expected):
        with patch.dict(sys.modules, self.modules), \
                patch("src.retrieval.sqlite_corpus.load_sqlite_corpus_documents", self.load_documents), \
                patch("src.indexing.embedding.get_embeddings", self.get_embeddings), \
                contextlib.redirect_stdout(io.StringIO()):
            return verify_retrieval.verify_chroma("corpus.sqlite3", source, expected)

    def test_opens_only_the_production_snapshot_copy(self):
        source = self._source(FINGERPRINT)
        before = {path.name: path.stat().st_mtime_ns for path in source.iterdir()}
        self.assertEqual(self._verify(source, FINGERPRINT), [])
        self.load_documents.assert_called_once_with("corpus.sqlite3", chunk_types=("table",))
        self.get_embeddings.assert_called_once_with(device="cuda", fp16=True)
        opened = Path(self.open_client.call_args.kwargs["path"])
        self.assertEqual(opened.parent, self.root / "loaded")  # chroma_snapshot's writable copy
        self.assertNotEqual(opened, source.resolve())
        self.assertEqual((opened / "segment.bin").read_bytes(), b"vectors")
        self.assertEqual({path.name: path.stat().st_mtime_ns for path in source.iterdir()}, before)

    def test_fingerprint_mismatch_fails_closed(self):
        other = "0" * 64
        source = self._source(other)
        problems = self._verify(source, other)
        self.assertEqual(len(problems), 1)
        self.assertIn("was not opened", problems[0])
        self.open_client.assert_not_called()
        self.assertFalse((self.root / "loaded").exists())

    def test_directory_not_named_by_expected_fingerprint_fails_before_loading(self):
        source = self._source("other-index")
        problems = self._verify(source, FINGERPRINT)
        self.assertEqual(len(problems), 1)
        self.load_documents.assert_not_called()
        self.get_embeddings.assert_not_called()
        self.open_client.assert_not_called()

    def test_vector_count_mismatch_fails(self):
        source = self._source(FINGERPRINT)
        with patch.object(_Store, "vectors", 2):
            problems = self._verify(source, FINGERPRINT)
        self.assertEqual(problems, ["the snapshot holds 2 vectors for 3 documents"])


if __name__ == "__main__":
    unittest.main()
