"""Offline smoke tests for moderation and JSONL dataset creation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import load_config
from src.crawler import WebDocument
from src.dataset_builder import build_dataset
from src.moderator import Moderator


class PipelineSmokeTests(unittest.TestCase):
    def test_config_moderation_and_dataset_generation(self) -> None:
        config = load_config("config.yaml")
        moderator = Moderator(
            {
                **config["moderation"],
                "min_word_count": 20,
                "blocked_keywords": ["restricted-term"],
            }
        )
        text = "Clear documentation supports reliable software. " * 12
        samples = moderator.moderate([WebDocument("https://example.org/article", text)])

        self.assertEqual(len(samples), 1)
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "dataset.jsonl"
            records_written = build_dataset(samples, output_path, max_words_per_chunk=25)
            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(records_written, len(records))
        self.assertGreater(records_written, 1)
        self.assertTrue(all(record["completion"] for record in records))
        self.assertTrue(all(record["source_url"] == samples[0].url for record in records))

    def test_moderation_rejects_blocked_keyword(self) -> None:
        moderator = Moderator(
            {
                "min_word_count": 1,
                "max_toxicity_score": 1.0,
                "blocked_keywords": ["restricted-term"],
                "deduplicate": True,
                "quality_threshold": 0.0,
            }
        )
        document = WebDocument(
            "https://example.org/restricted",
            "This passage contains a restricted-term in context.",
        )

        self.assertEqual(moderator.moderate([document]), [])


if __name__ == "__main__":
    unittest.main()
