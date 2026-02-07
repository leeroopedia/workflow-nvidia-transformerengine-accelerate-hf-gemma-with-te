# Accelerate HuggingFace Gemma with Transformer Engine

> Drop-in FP8 acceleration for HuggingFace Gemma models using NVIDIA Transformer Engine, with KV-cache inference and CUDA Graph support.

## Overview

### What is this?

This project replaces the decoder layers inside a HuggingFace Gemma model with NVIDIA Transformer Engine (TE) equivalents so you can run both training and text generation in FP8 precision. The swap happens transparently through monkey-patching -- the rest of the HuggingFace ecosystem (tokenizers, datasets, `generate()` API) works exactly as before.

### Why use this?

Running large language models at full BF16 precision is memory-intensive and slow. FP8 cuts memory usage and doubles throughput on Hopper / Ada GPUs, but manually converting a HuggingFace model to use TE layers is error-prone. This workflow automates the conversion, weight remapping, and KV-cache setup so you get FP8 speedups without rewriting your serving or training stack.

### When to use this?

Use this workflow when you want to:

- Serve or fine-tune a Gemma model on NVIDIA GPUs with FP8 support (H100, H200, L40S, etc.)
- Accelerate autoregressive generation with TE's fused kernels and KV caching
- Capture the decode loop with CUDA Graphs for maximum throughput

**Example use cases:**
- FP8-accelerated text generation with `model.generate()` for production serving
- Memory-efficient fine-tuning of Gemma-7B on a single GPU
- Throughput benchmarking of TE vs. baseline HuggingFace inference

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with FP8 support (Hopper / Ada architecture recommended)
- CUDA 12.0+
- NVIDIA Transformer Engine 1.7+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-transformerengine-accelerate-hf-gemma-with-te.git
cd workflow-nvidia-transformerengine-accelerate-hf-gemma-with-te
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate text with FP8 precision
python scripts/generate.py --model google/gemma-7b --fp8 --prompt "The meaning of life is"

# Fine-tune on a dataset
python scripts/finetune.py --model google/gemma-7b --fp8 --num-steps 100

# Benchmark throughput
python scripts/benchmark.py --model google/gemma-7b --fp8 --cuda-graphs
```

---

## Project Structure

```
workflow-nvidia-transformerengine-accelerate-hf-gemma-with-te/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── te_gemma_decoder.py   # TEGemmaDecoderLayer (TE TransformerLayer wrapper)
│   │   ├── te_gemma_causal_lm.py # TEGemmaForCausalLM + CUDA Graphs variant
│   │   ├── wrappers.py           # Context-phase and generation-phase wrappers
│   │   └── monkey_patch.py       # GemmaDecoderLayer monkey-patching context manager
│   ├── inference/
│   │   └── __init__.py           # Inference utilities (KV cache via TE InferenceParams)
│   └── weights/
│       ├── __init__.py
│       ├── loader.py             # Model construction + weight loading orchestration
│       └── mapping.py            # HuggingFace ↔ TE parameter name/shape mapping
└── scripts/
    ├── generate.py               # Text generation entry point
    ├── finetune.py               # Fine-tuning entry point
    └── benchmark.py              # Throughput benchmarking entry point
```

**Why this structure?**

This is an ML inference + training workflow, so the code is organized by responsibility: `models/` holds architecture definitions, `weights/` handles checkpoint loading and parameter remapping, and `scripts/` provides user-facing entry points. Configuration lives in `config/` as YAML so experiments are reproducible and diffable.

---

## Configuration

All settings can be specified in `config/default.yaml` or overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name` | HuggingFace model identifier | `google/gemma-7b` |
| `fp8` | Enable FP8 quantized execution | `false` |
| `generation_cuda_graphs` | Capture decode loop as CUDA Graph | `false` |
| `fuse_qkv_params` | Fuse Q/K/V into a single weight tensor | `false` |
| `is_paged` | Use paged KV cache | `false` |
| `batch_size` | Inference / training batch size | `64` |
| `max_seq_length` | Maximum sequence length for KV cache | `512` |
| `learning_rate` | Fine-tuning learning rate | `1.41e-5` |
| `num_training_steps` | Number of fine-tuning steps | `10` |
| `dataset_name` | HuggingFace dataset for fine-tuning | `timdettmers/openassistant-guanaco` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, each corresponding to a key concept:

#### 1. Define TE Decoder Layer

`TEGemmaDecoderLayer` (`src/models/te_gemma_decoder.py`) inherits from `te.TransformerLayer` and maps Gemma-specific architecture choices:

- **RMSNorm** with zero-centered gamma
- **GeGLU** activation (not SwiGLU)
- **Grouped Query Attention** via `num_gqa_groups`
- **No bias** in projections
- **bshd** attention format for HuggingFace compatibility

#### 2. Add Inference Support with KV Cache

TE's `InferenceParams` manages the key-value cache across generation steps:

- **Prefill phase**: all prompt tokens processed, K/V tensors cached
- **Decode phase**: single new token processed using cached K/V
- Sequence offsets tracked automatically via `pre_step()`

#### 3. Create Model Entry Point

`TEGemmaForCausalLM` (`src/models/te_gemma_causal_lm.py`) monkey-patches `GemmaDecoderLayer` during construction, then provides a custom `generate()` method that manages the KV cache and FP8 autocast.

#### 4. Load Pretrained Weights

`load_te_model()` (`src/weights/loader.py`) loads HuggingFace checkpoint shards and remaps parameter names to TE conventions using the mapping in `src/weights/mapping.py`. Supports both standard BF16 checkpoints and pre-calibrated FP8 weight files.

#### 5. Run FP8 Inference or Training

Both `scripts/generate.py` and `scripts/finetune.py` wrap the forward pass with `te.pytorch.autocast(enabled=True, recipe=...)` to enable FP8 execution. The recipe is chosen automatically based on hardware via `get_default_fp8_recipe()`.

### Advanced Options

```bash
# Generate with CUDA Graphs for decode-phase speedup
python scripts/generate.py --model google/gemma-7b --fp8 --cuda-graphs \
    --batch-size 32 --max-seq-length 1024

# Fine-tune with custom dataset and learning rate
python scripts/finetune.py --model google/gemma-7b --fp8 \
    --dataset wikitext --learning-rate 5e-6 --num-steps 500

# Use a YAML config file
python scripts/generate.py --config config/default.yaml --prompt "Once upon a time"
```

**Environment variables:**
- `HF_TOKEN` -- HuggingFace access token for gated models (e.g. `google/gemma-7b`)
- `CUDA_VISIBLE_DEVICES` -- select GPU(s)

---

## References

- [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) -- the TE library
- [TE User Guide](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html) -- official documentation
- [HuggingFace Gemma](https://huggingface.co/google/gemma-7b) -- model card
- [FP8 Training Paper](https://arxiv.org/abs/2209.05433) -- background on FP8 numerics

---

## License

Apache License 2.0 -- see [LICENSE](LICENSE) for details.
