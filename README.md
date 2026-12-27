# AutoTune-WebLLM

[![CI](https://github.com/shivamxjoshi/AutoTune-WebLLM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shivamxjoshi/AutoTune-WebLLM/actions/workflows/ci.yml)

A small Python pipeline for collecting a bounded set of public web pages, applying configurable quality and moderation checks, writing a JSONL dataset, and fine-tuning a Hugging Face causal language model with LoRA or QLoRA.

> **Important:** This project is an educational data-preparation and fine-tuning tool, not a fully automated safety system. The built-in toxicity signal is a small lexical heuristic, not a classifier. Review source rights, samples, and model behavior yourself before training or publishing.

## Architecture

```text
config.yaml
    |
    +-- seed URLs and/or topic search
    v
src/crawler.py       robots.txt, public HTTP(S), request pacing, body extraction
    v
src/moderator.py    cleanup, deduplication, keyword checks, quality/risk heuristics
    v
src/dataset_builder.py   instruction/completion JSONL with source URLs
    v
src/trainer.py      Transformers + PEFT LoRA/QLoRA + TRL SFTTrainer
    v
outputs/adapter/    adapter weights and tokenizer
```

The crawler fetches only the configured URLs and search results; it does not recursively follow links. It observes robots rules, waits between requests to a host, limits response size, rejects non-public destinations, and accepts only standard HTTP(S) ports. The moderation logs each accepted and rejected page with a reason.

## Quickstart

Use Python 3.10 or 3.11. Install a PyTorch build suitable for your operating system and hardware using the [official PyTorch selector](https://pytorch.org/get-started/locally/). Then install the pinned project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Review `config.yaml`, especially the model's license, source URLs, and moderation controls. Run the data pipeline without model loading or GPU training:

```bash
python main.py --config config.yaml --dry-run
```

The dry run still writes the approved examples to the configured JSONL path. When the data looks appropriate, train:

```bash
python main.py --config config.yaml
```

The adapter and tokenizer are saved to `training.output_dir`. The base model is not copied into that directory. Share or deploy the adapter only in accordance with the base model's license.

## Configuration reference

| Key | Meaning |
| --- | --- |
| `model_name` | Hugging Face model ID or supported local model path. |
| `seed_urls` | Explicit public HTTP(S) pages to fetch. |
| `search_topics` | Optional DuckDuckGo text-search queries; each contributes at most the remaining `moderation.max_pages` results. |
| `moderation.min_word_count` | Minimum extracted words for a page to be considered. |
| `moderation.max_toxicity_score` | Maximum allowed value of the built-in lexical risk heuristic, from `0.0` to `1.0`. |
| `moderation.blocked_keywords` | Case-insensitive terms that reject a sample when present. |
| `moderation.deduplicate` | Whether normalized exact duplicate text is rejected. |
| `moderation.quality_threshold` | Minimum heuristic quality score, from `0.0` to `1.0`. |
| `moderation.max_pages` | Hard maximum number of candidate pages per run. |
| `moderation.max_words_per_chunk` | Maximum whitespace-separated words per JSONL record. |
| `moderation.requests_per_second` | Maximum pace per host; the default is one request every two seconds. |
| `training.lora_r` / `training.lora_alpha` | LoRA rank and scaling. |
| `training.epochs` / `training.batch_size` / `training.learning_rate` | Basic supervised fine-tuning controls. |
| `training.use_4bit` | Enable 4-bit QLoRA quantization (requires CUDA and a compatible bitsandbytes/PyTorch setup). |
| `training.max_seq_length` | Maximum token sequence length used by TRL. |
| `training.output_dir` | Directory for the saved adapter and tokenizer. |
| `training.dataset_path` | JSONL dataset output and training input path. |

Use `seed_urls`, `search_topics`, or both. Topic search is optional and may be subject to search-provider availability and terms. There is no guarantee that a search result is high quality, licensed for reuse, or safe to train on.

## Moderation limits

Quality scoring uses simple signals such as alphabetic character ratio, word diversity, and sentence density. The toxicity score detects only a few obvious phrases and can miss harmful content or flag benign contexts. It does not understand context, language variation, coded language, or quoted speech. `blocked_keywords` is a literal substring check. These controls are triage filters, not a guarantee of safety, factuality, or policy compliance.

Inspect and curate `data/approved.jsonl` before training. Add domain-specific checks or a validated moderation model if your use case needs stronger controls, and keep a human review step for consequential applications.

## Responsible use

- Crawl only sources you are authorized to access, and comply with site terms, copyright, privacy laws, and applicable data-protection requirements.
- Do not collect sensitive personal data. Remove personal or confidential material before training.
- Respect robots.txt and rate limits; do not use this tool to bypass access controls or scrape authenticated content.
- Check the model and dataset licenses and preserve required attribution or notices.
- Evaluate the resulting adapter for memorization, privacy leakage, bias, toxicity, and factuality before deployment.
- Do not present heuristic filtering as a substitute for human review or professional safety evaluation.

## Troubleshooting

- If all pages are rejected, inspect the logged rejection reasons and adjust the word-count or quality thresholds only after reviewing the data.
- If topic search fails, use explicit `seed_urls` or check the search package/provider availability.
- QLoRA requires CUDA and a compatible PyTorch/bitsandbytes installation. For unsupported hardware, set `use_4bit: false`.
- Some model architectures use unfamiliar attention module names and may require adding an appropriate LoRA target-module mapping to `src/trainer.py`.

## License

This project is released under the MIT License. This license does not grant rights to the data you collect or to any base model; follow their respective terms.
