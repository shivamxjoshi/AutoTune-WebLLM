"""Command-line entry point for crawling, moderation, dataset building, and training."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from src.config import ConfigurationError, load_config
from src.crawler import WebCrawler
from src.dataset_builder import build_dataset
from src.moderator import Moderator

LOGGER = logging.getLogger("autotune_webllm")


def _topic_urls(topics: list[str], max_results: int) -> list[str]:
    if not topics or max_results < 1:
        return []
    try:
        from duckduckgo_search import DDGS
    except ImportError as exc:
        raise RuntimeError(
            "Topic search requires duckduckgo-search. Install the pinned requirements.txt."
        ) from exc
    results: list[str] = []
    with DDGS() as search:
        for topic in topics:
            for result in search.text(topic, max_results=max_results):
                url = result.get("href")
                if isinstance(url, str):
                    results.append(url)
    return results


def run(config: dict[str, Any], dry_run: bool) -> int:
    moderation_config = config["moderation"]
    urls = list(config.get("seed_urls", []))
    remaining = max(0, int(moderation_config["max_pages"]) - len(urls))
    urls.extend(_topic_urls(config.get("search_topics", []), remaining))
    urls = list(dict.fromkeys(urls))[: int(moderation_config["max_pages"])]
    if not urls:
        raise RuntimeError("No URLs were available to crawl.")

    crawler = WebCrawler(requests_per_second=float(moderation_config["requests_per_second"]))
    documents = crawler.crawl(urls, max_pages=int(moderation_config["max_pages"]))
    LOGGER.info("Fetched readable text from %d of %d candidate URLs.", len(documents), len(urls))

    moderator = Moderator(moderation_config)
    approved = moderator.moderate(documents)
    LOGGER.info("Approved %d of %d fetched samples.", len(approved), len(documents))
    if not approved:
        raise RuntimeError("No samples passed moderation; review thresholds and source URLs.")

    dataset_path = config["training"]["dataset_path"]
    record_count = build_dataset(
        approved,
        dataset_path,
        max_words_per_chunk=int(moderation_config["max_words_per_chunk"]),
    )
    LOGGER.info("Wrote %d training records to %s.", record_count, dataset_path)
    if dry_run:
        LOGGER.info("Dry run complete; model training was not started.")
        return 0

    from src.trainer import train

    adapter_path = train(config)
    LOGGER.info("Fine-tuning complete. Adapter: %s", adapter_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect, moderate, and LoRA fine-tune a Hugging Face language model."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Crawl, moderate, and build JSONL data without starting model training.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
        return run(config, dry_run=args.dry_run)
    except (ConfigurationError, RuntimeError, OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
