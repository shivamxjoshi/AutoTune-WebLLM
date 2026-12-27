"""LoRA/QLoRA supervised fine-tuning using Transformers, PEFT, and TRL."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

ATTENTION_MODULE_CANDIDATES = (
    ("q_proj", "v_proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    ("query_key_value",),
    ("c_attn",),
    ("Wqkv",),
    ("query", "value"),
)


def train(config: dict[str, Any]) -> Path:
    """Fine-tune a base model and save its PEFT adapter."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install requirements.txt and a "
            "PyTorch build appropriate for your hardware."
        ) from exc

    training = config["training"]
    dataset_path = Path(training["dataset_path"])
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Training dataset does not exist: {dataset_path}")
    if dataset_path.stat().st_size == 0:
        raise ValueError(f"Training dataset is empty: {dataset_path}")

    raw_dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    if not raw_dataset:
        raise ValueError("Training dataset contains no records.")
    dataset = raw_dataset.map(_format_record, remove_columns=raw_dataset.column_names)

    model_name = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = bool(training.get("use_4bit", False))
    cuda_available = torch.cuda.is_available()
    model_kwargs: dict[str, Any] = {"device_map": "auto"}
    if use_4bit:
        if not cuda_available:
            raise RuntimeError("4-bit QLoRA requires a supported CUDA GPU.")
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["torch_dtype"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.config.use_cache = False

    target_modules = _find_target_modules(model)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(training["lora_r"]),
        lora_alpha=int(training["lora_alpha"]),
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    bf16_enabled = cuda_available and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=training["output_dir"],
        num_train_epochs=float(training["epochs"]),
        per_device_train_batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        fp16=cuda_available and not bf16_enabled,
        bf16=bf16_enabled,
        gradient_checkpointing=cuda_available,
        optim="adamw_torch",
        remove_unused_columns=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=int(training["max_seq_length"]),
        peft_config=peft_config,
        packing=False,
    )
    LOGGER.info(
        "Starting fine-tuning: model=%s, samples=%d, LoRA targets=%s, 4-bit=%s",
        model_name,
        len(dataset),
        target_modules,
        use_4bit,
    )
    trainer.train()
    adapter_path = Path(training["output_dir"])
    adapter_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    LOGGER.info("Adapter saved to %s", adapter_path)
    return adapter_path


def _format_record(record: dict[str, Any]) -> dict[str, str]:
    instruction = str(record.get("instruction", "")).strip()
    source_input = str(record.get("input", "")).strip()
    completion = str(record.get("completion", "")).strip()
    if not completion:
        raise ValueError("Each JSONL dataset record must have a non-empty 'completion'.")
    prompt = f"### Instruction:\n{instruction}\n"
    if source_input:
        prompt += f"\n### Input:\n{source_input}\n"
    return {"text": f"{prompt}\n### Response:\n{completion}"}


def _find_target_modules(model: Any) -> list[str]:
    module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    for candidates in ATTENTION_MODULE_CANDIDATES:
        found = [candidate for candidate in candidates if candidate in module_names]
        if len(found) == len(candidates):
            return found
    raise ValueError(
        "Could not identify supported attention projection layers for LoRA. "
        "Add the architecture's projection names to ATTENTION_MODULE_CANDIDATES."
    )
