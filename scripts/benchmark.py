#!/usr/bin/env python3
"""
Benchmark generation throughput for TE-accelerated Gemma.

Measures prefill + decode time for random inputs at configurable batch sizes
and context lengths.

Usage:
    python scripts/benchmark.py --model google/gemma-7b
    python scripts/benchmark.py --model google/gemma-7b --fp8 --cuda-graphs
    python scripts/benchmark.py --config config/default.yaml --context-length 128
"""

import argparse
import logging
import random
import string
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoConfig, AutoTokenizer

# Allow imports from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import TEGemmaForCausalLM, TEGemmaForCausalLMCudaGraphs
from src.weights.loader import load_te_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class RunConfiguration:
    """Runtime configuration for benchmarking."""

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
        self.batch_size: int = 64
        self.max_seq_length: int = 512
        self.fuse_qkv_params: bool = False
        self.is_paged: bool = False
        self.weights_cache_dir: str = ""


def load_config(args) -> RunConfiguration:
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
    if args.cuda_graphs:
        cfg.generation_cuda_graphs = True
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    return cfg


def generate_random_words(num_words: int, max_word_length: int = 8):
    """Generate random words for benchmark input."""
    return [
        "".join(random.choices(string.ascii_lowercase, k=random.randint(1, max_word_length)))
        for _ in range(num_words)
    ]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model name")
    parser.add_argument("--fp8", action="store_true", help="Enable FP8")
    parser.add_argument("--cuda-graphs", action="store_true", help="Enable CUDA Graphs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=20, help="Prefill context length")

    args = parser.parse_args()
    cfg = load_config(args)

    from huggingface_hub import snapshot_download
    supplied_cache_dir = cfg.weights_cache_dir if cfg.weights_cache_dir else None
    cfg.weights_cache_dir = snapshot_download(repo_id=cfg.model_name, cache_dir=supplied_cache_dir)

    cls = TEGemmaForCausalLMCudaGraphs if cfg.generation_cuda_graphs else TEGemmaForCausalLM
    config = AutoConfig.from_pretrained(cfg.model_name)
    for key, value in cfg.__dict__.items():
        setattr(config, key, value)

    logger.info("Loading model ...")
    model = load_te_model(cls, config).cuda()
    if cfg.generation_cuda_graphs:
        model.record()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_total_tokens = (
        cfg.max_seq_length
        if not cfg.generation_cuda_graphs
        else cfg.cuda_graphs_static_max_seq_len
    )
    max_new_tokens = max_total_tokens - args.context_length

    print(f"\n{'='*80}")
    print(
        f"Benchmark: batch_size={cfg.batch_size}, "
        f"prefill_tokens={args.context_length}, "
        f"max_new_tokens={max_new_tokens}"
    )
    print(f"{'='*80}")

    input_str = generate_random_words(cfg.batch_size, args.context_length)
    inputs = tokenizer(input_str, return_tensors="pt", padding=True)

    max_context_tokens = inputs["input_ids"].size(1)
    inputs["input_ids"] = torch.nn.functional.pad(
        inputs["input_ids"],
        (max_total_tokens - max_context_tokens, 0),
        value=tokenizer.pad_token_id,
    ).cuda()

    # Warm-up
    model.generate(inputs["input_ids"].clone(), max_new_tokens=min(5, max_new_tokens))
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()

    model.generate(inputs["input_ids"].cuda(), max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    end.record()
    torch.cuda.synchronize()

    elapsed_s = start.elapsed_time(end) / 1000.0
    tokens_generated = cfg.batch_size * max_new_tokens
    print(f"Time: {elapsed_s:.2f} s")
    print(f"Throughput: {tokens_generated / elapsed_s:.1f} tokens/s")
    print()


if __name__ == "__main__":
    main()
