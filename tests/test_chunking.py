from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.db.chunk_store import ReverseIndex
from src.utils.chunking import chunk_file
from src.utils.config import Settings


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.path = root / "page.md"
        lines = ["# Title {#TOP}", "intro", "", "## Long section {#LONG}"]
        lines.extend(f"line {number} " + "x" * 35 for number in range(4, 22))
        self.lines = lines
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.settings = Settings(
            corpus_dir=root,
            index_dir=root / "index",
            object_descriptions=False,
            fixed_chunk_size=100,
            fixed_chunk_overlap=20,
            max_section_chars=100,
        )
        self.meta = {"title": "Page", "url": "https://example.test/page", "source_type": "docs"}

    def tearDown(self):
        self.temp.cleanup()

    def test_structural_chunks_use_absolute_lines(self):
        chunks = chunk_file(self.path, "page.md", "structural", self.meta, self.settings)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            source = "\n".join(self.lines[chunk.line_start - 1:chunk.line_end])
            self.assertIn(chunk.text, source)
        long_chunks = [chunk for chunk in chunks if chunk.line_start >= 4]
        self.assertTrue(all(chunk.url.endswith("#LONG") for chunk in long_chunks))

    def test_ids_are_deterministic(self):
        first = chunk_file(self.path, "page.md", "structural", self.meta, self.settings)
        second = chunk_file(self.path, "page.md", "structural", self.meta, self.settings)
        self.assertEqual([chunk.id for chunk in first], [chunk.id for chunk in second])

    def test_reverse_index_returns_matching_chunks(self):
        chunks = chunk_file(self.path, "page.md", "structural", self.meta, self.settings)
        reverse = ReverseIndex(chunks)
        chunk = chunks[-1]
        ids = reverse.ids_for_lines("page.md", chunk.line_start, chunk.line_start, "structural")
        self.assertIn(chunk.id, ids)


if __name__ == "__main__":
    unittest.main()
