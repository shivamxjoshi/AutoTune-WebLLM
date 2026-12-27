"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when the YAML configuration is invalid."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and validate supported options."""
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except OSError as exc:
        raise ConfigurationError(f"Cannot read configuration {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ConfigurationError("Configuration root must be a YAML mapping.")

    model_name = config.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ConfigurationError("'model_name' must be a non-empty Hugging Face model ID.")

    for key in ("seed_urls", "search_topics"):
        values = config.get(key, [])
        if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
            raise ConfigurationError(f"'{key}' must be a list of strings.")
        config[key] = [item.strip() for item in values if item.strip()]

    moderation = config.get("moderation", {})
    training = config.get("training", {})
    if not isinstance(moderation, dict) or not isinstance(training, dict):
        raise ConfigurationError("'moderation' and 'training' must be mappings.")

    _number(moderation, "min_word_count", 1, minimum=1, integer=True)
    _number(moderation, "max_toxicity_score", 0.25, minimum=0, maximum=1)
    _number(moderation, "quality_threshold", 0.55, minimum=0, maximum=1)
    _number(moderation, "max_pages", 20, minimum=1, integer=True)
    _number(moderation, "max_words_per_chunk", 500, minimum=1, integer=True)
    _number(moderation, "requests_per_second", 0.5, minimum=0.01)
    for key in ("deduplicate",):
        if key in moderation and not isinstance(moderation[key], bool):
            raise ConfigurationError(f"'moderation.{key}' must be true or false.")
    blocked = moderation.get("blocked_keywords", [])
    if not isinstance(blocked, list) or any(not isinstance(item, str) for item in blocked):
        raise ConfigurationError("'moderation.blocked_keywords' must be a list of strings.")
    moderation["blocked_keywords"] = [item.strip().casefold() for item in blocked if item.strip()]
    config["moderation"] = moderation

    _number(training, "lora_r", 8, minimum=1, integer=True)
    _number(training, "lora_alpha", 16, minimum=1, integer=True)
    _number(training, "epochs", 1, minimum=1)
    _number(training, "batch_size", 1, minimum=1, integer=True)
    _number(training, "learning_rate", 0.0002, minimum=0)
    _number(training, "max_seq_length", 1024, minimum=8, integer=True)
    for key, default in (
        ("output_dir", "outputs/adapter"),
        ("dataset_path", "data/approved.jsonl"),
    ):
        value = training.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"'training.{key}' must be a non-empty path.")
        training[key] = value
    if "use_4bit" in training and not isinstance(training["use_4bit"], bool):
        raise ConfigurationError("'training.use_4bit' must be true or false.")
    config["training"] = training

    if not config["seed_urls"] and not config["search_topics"]:
        raise ConfigurationError("Provide at least one 'seed_urls' entry or 'search_topics' entry.")
    return config


def _number(
    section: dict[str, Any],
    key: str,
    default: int | float,
    *,
    minimum: int | float,
    maximum: int | float | None = None,
    integer: bool = False,
) -> None:
    value = section.get(key, default)
    valid_type = isinstance(value, int) if integer else (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    if not valid_type or value < minimum or (maximum is not None and value > maximum):
        bounds = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise ConfigurationError(f"'{key}' must be a number in range {bounds}.")
    section[key] = int(value) if integer else float(value)
