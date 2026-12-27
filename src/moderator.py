"""Configurable text cleanup, heuristic quality checks, and moderation logging."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from src.crawler import WebDocument

LOGGER = logging.getLogger(__name__)
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
SENTENCE_RE = re.compile(r"[.!?]+")
BOILERPLATE_PATTERNS = (
    re.compile(r"(?im)^\s*(?:cookie policy|privacy policy|terms of service)\s*$"),
    re.compile(r"(?im)^\s*(?:subscribe|sign up|log in|read more)\s*$"),
    re.compile(r"(?im)^\s*all rights reserved\.?\s*$"),
)
# This list only detects a few obvious lexical signals. It is not a toxicity
# classifier and must not be treated as a safety guarantee.
RISK_PHRASES = ("kill yourself", "go die", "i will hurt you", "i want to hurt you")


@dataclass(frozen=True)
class ApprovedSample:
    """A normalized sample that passed configured checks."""

    url: str
    text: str
    quality_score: float
    toxicity_score: float


class Moderator:
    """Filter crawled text using configurable thresholds and transparent heuristics."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._minimum_words = int(config.get("min_word_count", 80))
        self._maximum_toxicity = float(config.get("max_toxicity_score", 0.25))
        self._quality_threshold = float(config.get("quality_threshold", 0.55))
        self._blocked_keywords = [word.casefold() for word in config.get("blocked_keywords", [])]
        self._deduplicate = bool(config.get("deduplicate", True))

    def moderate(self, documents: list[WebDocument]) -> list[ApprovedSample]:
        approved: list[ApprovedSample] = []
        seen_hashes: set[str] = set()
        for document in documents:
            text = self._clean(document.text)
            words = WORD_RE.findall(text)
            if len(words) < self._minimum_words:
                self._reject(document.url, f"word count {len(words)} is below minimum {self._minimum_words}")
                continue

            folded = text.casefold()
            blocked = next(
                (term for term in self._blocked_keywords if _contains_term(folded, term)),
                None,
            )
            if blocked:
                self._reject(document.url, f"blocked keyword matched: {blocked!r}")
                continue

            digest = hashlib.sha256(" ".join(folded.split()).encode("utf-8")).hexdigest()
            if self._deduplicate and digest in seen_hashes:
                self._reject(document.url, "duplicate text")
                continue
            seen_hashes.add(digest)

            toxicity = self._toxicity_score(folded, words)
            if toxicity > self._maximum_toxicity:
                self._reject(document.url, f"heuristic toxicity score {toxicity:.3f} exceeds limit")
                continue
            quality = self._quality_score(text, words)
            if quality < self._quality_threshold:
                self._reject(document.url, f"quality score {quality:.3f} is below threshold")
                continue
            approved.append(ApprovedSample(document.url, text, quality, toxicity))
            LOGGER.info(
                "Accepted sample: %s (words=%d, quality=%.3f, heuristic_toxicity=%.3f)",
                document.url,
                len(words),
                quality,
                toxicity,
            )
        return approved

    @staticmethod
    def _clean(text: str) -> str:
        cleaned = text.replace("\x00", " ")
        for pattern in BOILERPLATE_PATTERNS:
            cleaned = pattern.sub(" ", cleaned)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _toxicity_score(text: str, words: list[str]) -> float:
        if not words:
            return 1.0
        phrase_hits = sum(text.count(phrase) for phrase in RISK_PHRASES)
        return min(1.0, phrase_hits / max(1, len(words) / 100))

    @staticmethod
    def _quality_score(text: str, words: list[str]) -> float:
        if not words:
            return 0.0
        alpha_ratio = sum(character.isalpha() for character in text) / max(1, len(text))
        unique_ratio = len({word.casefold() for word in words}) / len(words)
        sentences = [sentence.strip() for sentence in SENTENCE_RE.split(text) if sentence.strip()]
        sentence_score = min(1.0, len(sentences) / max(1.0, len(words) / 24))
        return round(0.35 * min(1.0, alpha_ratio / 0.65) + 0.35 * unique_ratio + 0.30 * sentence_score, 4)

    @staticmethod
    def _reject(url: str, reason: str) -> None:
        LOGGER.info("Rejected sample: %s (reason: %s)", url, reason)


def _contains_term(text: str, term: str) -> bool:
    pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
    return re.search(pattern, text, flags=re.UNICODE) is not None
