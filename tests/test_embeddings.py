from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm.embeddings import embed_texts
from src.utils.config import Settings


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = Settings(
            index_dir=Path(self.temp.name),
            embed_backend="local",
            local_embed_model="model-a",
            local_embed_device="cpu",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_local_embeddings_are_cached(self):
        with patch("src.llm.embeddings._encode_batch", return_value=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]) as mocked:
            first = embed_texts(self.settings, ["a", "b"])
            second = embed_texts(self.settings, ["a", "b"])
        self.assertEqual(mocked.call_count, 1)
        for first_vector, second_vector in zip(first, second):
            for first_value, second_value in zip(first_vector, second_vector):
                self.assertAlmostEqual(first_value, second_value, places=6)

    def test_cache_is_separate_for_each_model(self):
        with patch("src.llm.embeddings._encode_batch", return_value=[[0.1, 0.2, 0.3]]):
            embed_texts(self.settings, ["a"])
        other = self.settings.model_copy(update={"local_embed_model": "model-b"})
        with patch("src.llm.embeddings._encode_batch", return_value=[[0.4, 0.5, 0.6, 0.7]]) as mocked:
            result = embed_texts(other, ["a"])
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(len(result[0]), 4)


if __name__ == "__main__":
    unittest.main()
