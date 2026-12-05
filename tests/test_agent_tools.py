from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.db.chunk_store import chunks_path, save_chunks
from src.llm.agent_tools import execute_tool, serialize_tool_result
from src.utils.chunking import chunk_file
from src.utils.config import Settings


class AgentToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.corpus = root / "corpus"
        self.settings = Settings(
            corpus_dir=self.corpus,
            index_dir=root / "index",
            object_descriptions=False,
            read_file_max_chars=60,
            list_dir_max_entries=1,
            grep_max_results=10,
        )
        first = self.corpus / "docs/a.md"
        second = self.corpus / "docs/sub/b.md"
        first.parent.mkdir(parents=True)
        second.parent.mkdir(parents=True)
        first.write_text("# A\nalpha needle\n", encoding="utf-8")
        second.write_text("# B\nbeta needle\n" + "long line\n" * 20, encoding="utf-8")
        chunks = []
        for path in (first, second):
            rel = path.relative_to(self.corpus).as_posix()
            chunks.extend(chunk_file(path, rel, "structural", {"url": "https://example.test"}, self.settings))
        save_chunks(chunks_path(self.settings.index_dir), chunks)

    def tearDown(self):
        self.temp.cleanup()

    def test_grep_respects_path_and_returns_evidence(self):
        result = execute_tool("grep_corpus", {"pattern": "needle", "path": "docs/sub"}, self.settings)
        self.assertTrue(result["ok"])
        self.assertEqual({match["rel_path"] for match in result["matches"]}, {"docs/sub/b.md"})
        self.assertTrue(result["chunks"])

    def test_grep_rejects_bad_regex_and_escape(self):
        bad = execute_tool("grep_corpus", {"pattern": "[", "regex": True}, self.settings)
        escaped = execute_tool("grep_corpus", {"pattern": "../", "path": "../"}, self.settings)
        self.assertFalse(bad["ok"])
        self.assertFalse(escaped["ok"])

    def test_read_file_limits_visible_range(self):
        result = execute_tool("read_file", {"path": "docs/sub/b.md", "start_line": 1, "end_line": 20}, self.settings)
        self.assertTrue(result["ok"])
        self.assertLessEqual(len(result["content"]), 60)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["chunk_ids"], [chunk["id"] for chunk in result["chunks"]])

    def test_tool_result_is_valid_bounded_json(self):
        result = execute_tool("grep_corpus", {"pattern": "needle"}, self.settings)
        encoded = serialize_tool_result(result, 500)
        self.assertLessEqual(len(encoded), 500)
        self.assertTrue(json.loads(encoded)["truncated"])

    def test_list_dir_has_limit(self):
        result = execute_tool("list_dir", {"path": "docs"}, self.settings)
        self.assertEqual(len(result["entries"]), 1)
        self.assertTrue(result["truncated"])

    def test_search_docs_uses_baseline_k(self):
        with patch("src.llm.agent_tools.qdrant_search", return_value=[]) as mocked:
            result = execute_tool("search_docs", {"query": "index", "k": 1}, self.settings)
        self.assertTrue(result["ok"])
        self.assertEqual(mocked.call_args.kwargs["k"], self.settings.top_k)


if __name__ == "__main__":
    unittest.main()
