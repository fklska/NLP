from __future__ import annotations

import unittest
from unittest.mock import patch

from src.llm.baseline_rag import build_source_refs, run_baseline
from src.utils.config import Settings
from src.utils.schemas import RetrievedChunk


class BaselineTests(unittest.TestCase):
    def test_empty_retrieval_does_not_call_llm(self):
        settings = Settings()
        with patch("src.llm.baseline_rag.vector_search", return_value=[]), patch("src.llm.baseline_rag.get_llm") as llm:
            record = run_baseline(settings, "question")
        self.assertEqual(record.stop_reason, "empty_retrieval")
        self.assertEqual(record.llm_calls, 0)
        llm.assert_not_called()

    def test_retrieval_error_is_separate(self):
        settings = Settings()
        with patch("src.llm.baseline_rag.vector_search", side_effect=RuntimeError("offline")):
            record = run_baseline(settings, "question")
        self.assertEqual(record.error_stage, "retrieval")
        self.assertEqual(record.stop_reason, "retrieval_error")
        self.assertFalse(record.validation["ok"])

    def test_sources_are_resolved_from_metadata(self):
        chunk = RetrievedChunk(
            id="chunk-id",
            scheme="structural",
            rel_path="docs/a.md",
            line_start=2,
            line_end=4,
            text="text",
            url="https://example.test/a#section",
            title="A",
        )
        refs = build_source_refs([chunk.id], [chunk.model_dump()])
        self.assertEqual(refs[0].url, "https://example.test/a#section")
        self.assertEqual(refs[0].line_start, 2)


if __name__ == "__main__":
    unittest.main()
