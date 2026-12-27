"""Build a provenance-preserving JSON Lines dataset from approved page text."""

from __future__ import annotations

import json
from pathlib import Path

from src.moderator import ApprovedSample


def build_dataset(
    samples: list[ApprovedSample],
    output_path: str | Path,
    max_words_per_chunk: int = 500,
) -> int:
    """Write instruction/completion JSONL records and return the record count."""
    if max_words_per_chunk < 1:
        raise ValueError("max_words_per_chunk must be at least one.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as file:
        for sample in samples:
            words = sample.text.split()
            for start in range(0, len(words), max_words_per_chunk):
                chunk = " ".join(words[start : start + max_words_per_chunk]).strip()
                if not chunk:
                    continue
                record = {
                    "instruction": "Explain the following source material accurately and faithfully.",
                    "input": "",
                    "completion": chunk,
                    "source_url": sample.url,
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count
