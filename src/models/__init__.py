"""Model definitions for TE-accelerated Gemma."""

from src.models.te_gemma_decoder import TEGemmaDecoderLayer
from src.models.te_gemma_causal_lm import TEGemmaForCausalLM, TEGemmaForCausalLMCudaGraphs
from src.models.wrappers import GemmaModelWrapper, GemmaGenerationWrapper
from src.models.monkey_patch import replace_decoder

__all__ = [
    "TEGemmaDecoderLayer",
    "TEGemmaForCausalLM",
    "TEGemmaForCausalLMCudaGraphs",
    "GemmaModelWrapper",
    "GemmaGenerationWrapper",
    "replace_decoder",
]
