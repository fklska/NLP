from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.cli import index
from src.db.chunk_store import load_chunks
from src.db.fts_index import build, search
from src.utils.config import Settings
from src.utils.schemas import Chunk


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = Settings(
            corpus_dir=self.root / "corpus",
            index_dir=self.root / "index",
            object_descriptions=False,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_fts_keeps_both_schemes(self):
        chunks = [
            Chunk(id="fixed-id", scheme="fixed", rel_path="a.md", line_start=1, line_end=1, text="B-tree default"),
            Chunk(id="structural-id", scheme="structural", rel_path="a.md", line_start=1, line_end=1, text="B-tree default"),
        ]
        build(self.settings.index_dir / "fts.sqlite", chunks)
        fixed = search(self.settings, "B-tree", 6, "fixed")
        structural = search(self.settings, "B-tree", 6, "structural")
        self.assertEqual([chunk.id for chunk in fixed], ["fixed-id"])
        self.assertEqual([chunk.id for chunk in structural], ["structural-id"])

    def test_cli_builds_both_vector_and_fts_indexes(self):
        corpus = self.settings.corpus_dir
        source = corpus / "docs/indexes/a.md"
        source.parent.mkdir(parents=True)
        source.write_text("# A\nB-tree default index\n", encoding="utf-8")
        (corpus / "corpus_manifest.json").write_text(json.dumps({
            "files": {"docs/indexes/a.md": {"title": "A", "source_url": "https://example.test/a", "source_type": "docs"}}
        }), encoding="utf-8")
        with patch("src.cli._settings", return_value=self.settings), patch(
            "src.llm.embeddings.embed_texts",
            side_effect=lambda settings, texts: [[0.1, 0.2, 0.3] for _ in texts],
        ):
            index(scheme="both")
        stored = load_chunks(self.settings.index_dir / "chunks.jsonl")
        self.assertEqual({chunk.scheme for chunk in stored}, {"fixed", "structural"})
        self.assertTrue(search(self.settings, "B-tree", 6, "fixed"))
        self.assertTrue(search(self.settings, "B-tree", 6, "structural"))


if __name__ == "__main__":
    unittest.main()
