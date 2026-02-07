#!/usr/bin/env python3
"""
Fine-tune a TE-accelerated Gemma model on a text dataset.

Usage:
    python scripts/finetune.py --model google/gemma-7b
    python scripts/finetune.py --model google/gemma-7b --fp8 --num-steps 100
    python scripts/finetune.py --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

import transformer_engine as te
from transformer_engine.pytorch.quantization import get_default_fp8_recipe

# Allow imports from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import TEGemmaForCausalLM
from src.weights.loader import load_te_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class RunConfiguration:
    """Runtime configuration populated from CLI flags or a YAML file."""

    def __init__(self):
        self.model_name: str = "google/gemma-7b"
        self.mixed_precision: str = "bf16"
        self.fp8: bool = False
        self.fp8_model_weights_filename = None
        self.quantized_model_init: bool = False
        self.generation_cuda_graphs: bool = False
        self.cuda_graphs_static_batch_size: int = 64
        self.cuda_graphs_static_max_seq_len: int = 512
        self.cuda_graphs_static_max_context_len: int = 512
        self.dataset_name: str = "timdettmers/openassistant-guanaco"
        self.dataset_text_field: str = "text"
        self.learning_rate: float = 1.41e-5
        self.batch_size: int = 64
        self.max_seq_length: int = 512
        self.gradient_accumulation_steps: int = 1
        self.num_warmup_steps: int = 5
        self.num_training_steps: int = 10
        self.fuse_qkv_params: bool = False
        self.is_paged: bool = False
        self.weights_cache_dir: str = ""


def load_config(args) -> RunConfiguration:
    """Merge YAML config (if provided) with CLI overrides."""
    cfg = RunConfiguration()
    if args.config:
        with open(args.config) as f:
            yaml_cfg = yaml.safe_load(f) or {}
        for k, v in yaml_cfg.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    if args.model:
        cfg.model_name = args.model
    if args.fp8:
        cfg.fp8 = True
    if args.num_steps is not None:
        cfg.num_training_steps = args.num_steps
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_seq_length is not None:
        cfg.max_seq_length = args.max_seq_length
    if args.dataset:
        cfg.dataset_name = args.dataset
    return cfg


def get_dataloader(cfg: RunConfiguration) -> DataLoader:
    """Build a tokenized DataLoader for language-model fine-tuning."""
    dataset = load_dataset(cfg.dataset_name, split="train")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(element):
        outputs = tokenizer(
            element[cfg.dataset_text_field],
            truncation=True,
            padding=False,
            max_length=cfg.max_seq_length,
            return_overflowing_tokens=False,
            return_length=False,
        )
        return {"input_ids": outputs["input_ids"], "attention_mask": outputs["attention_mask"]}

    dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=16,
    )

    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        collate_fn=data_collator,
        drop_last=True,
    )


def download_model(cfg: RunConfiguration) -> None:
    """Download model weights if not already cached."""
    from huggingface_hub import snapshot_download

    supplied_cache_dir = cfg.weights_cache_dir if cfg.weights_cache_dir else None
    cfg.weights_cache_dir = snapshot_download(
        repo_id=cfg.model_name, cache_dir=supplied_cache_dir
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model name/path")
    parser.add_argument("--fp8", action="store_true", help="Enable FP8 precision")
    parser.add_argument("--num-steps", type=int, default=None, help="Number of training steps")
    parser.add_argument("--learning-rate", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Max sequence length")
    parser.add_argument("--dataset", type=str, default=None, help="HuggingFace dataset name")

    args = parser.parse_args()
    cfg = load_config(args)

    logger.info("Initializing TE-accelerated Gemma model: %s", cfg.model_name)
    download_model(cfg)

    config = AutoConfig.from_pretrained(cfg.model_name)
    for key, value in cfg.__dict__.items():
        setattr(config, key, value)

    model = load_te_model(TEGemmaForCausalLM, config).cuda()

    logger.info("Preparing dataset: %s", cfg.dataset_name)
    train_dataloader = get_dataloader(cfg)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    fp8_recipe = get_default_fp8_recipe() if cfg.fp8 else None

    model.train()
    logger.info("Starting training for %d steps", cfg.num_training_steps)

    step = 0
    for batch in train_dataloader:
        if step >= cfg.num_training_steps:
            break

        input_ids = batch["input_ids"].cuda()
        labels = input_ids.clone()

        with te.pytorch.autocast(enabled=cfg.fp8, recipe=fp8_recipe):
            logits = model(input_ids=input_ids)
            # Shift logits and labels for causal LM loss.
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        loss.backward()

        if (step + 1) % cfg.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        if step % 5 == 0:
            logger.info("Step %d / %d  |  Loss: %.4f", step, cfg.num_training_steps, loss.item())
        step += 1

    logger.info("Training complete. Final loss: %.4f", loss.item())


if __name__ == "__main__":
    main()
