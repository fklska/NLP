from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.utils.config import Settings
from src.utils.evaluate import _has_navigation_route, _stats, ensure_review_template, write_report
from src.utils.schemas import ManualReview, RunRecord


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = Settings(results_dir=self.root / "results")
        self.questions = [
            {"id": "q1", "type": "direct", "question": "Question"},
            {"id": "q2", "type": "no_answer", "question": "Unknown"},
        ]

    def tearDown(self):
        self.temp.cleanup()

    def test_review_template_covers_all_modes(self):
        path = self.root / "reviews.json"
        ensure_review_template(path, self.questions, ["baseline", "agent"])
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 4)

    def test_stats_use_manual_review(self):
        records = [
            RunRecord(question_id="q1", question="Question", mode="baseline", scheme="structural", status="answered", answer="A"),
            RunRecord(question_id="q2", question="Unknown", mode="baseline", scheme="structural", status="insufficient_context", answer="Unknown"),
        ]
        reviews = {
            ("q1", "baseline"): ManualReview(question_id="q1", mode="baseline", grade="full", citations_support_all_facts=True),
            ("q2", "baseline"): ManualReview(question_id="q2", mode="baseline", grade="full", correct_insufficient=True),
        }
        stats = _stats(records, self.questions, reviews)
        self.assertEqual(stats["review_counts"]["full"], 2)
        self.assertEqual(stats["citations_support_all_facts"], 1)
        self.assertEqual(stats["correct_insufficient"], 1)

    def test_navigation_route_requires_journal_order(self):
        record = RunRecord(
            question_id="q1",
            question="Question",
            mode="agent",
            scheme="structural",
            status="answered",
            answer="A",
            tool_calls={"list_dir": 1, "read_file": 1},
        )
        self.settings.results_dir.mkdir(parents=True)
        (self.settings.results_dir / "journal_q1.json").write_text(json.dumps({
            "steps": [{"tool": "list_dir"}, {"tool": "read_file"}]
        }), encoding="utf-8")
        self.assertTrue(_has_navigation_route([("", record)], self.settings))

    def test_report_can_be_written_without_llm(self):
        path = write_report(self.settings, self.questions, [], [])
        self.assertTrue(path.exists())
        self.assertIn("Сравнение разбиения", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
