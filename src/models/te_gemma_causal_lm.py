"""
TE-accelerated Gemma causal language model with generation support.

Provides ``TEGemmaForCausalLM`` for standard inference and
``TEGemmaForCausalLMCudaGraphs`` for CUDA-Graph-captured generation.
Both support FP8 precision via Transformer Engine's ``autocast``.
"""

from typing import Optional
from collections import OrderedDict

import torch
from torch.amp import autocast

import transformer_engine as te
from transformer_engine.pytorch.attention import InferenceParams, RotaryPositionEmbedding
from transformer_engine.pytorch.quantization import get_default_fp8_recipe
from transformers.models.gemma.modeling_gemma import GemmaForCausalLM, GemmaConfig

from src.models.te_gemma_decoder import TEGemmaDecoderLayer
from src.models.wrappers import GemmaModelWrapper, GemmaGenerationWrapper
from src.models.monkey_patch import replace_decoder


class TEGemmaForCausalLM(GemmaForCausalLM):
    """
    HuggingFace ``GemmaForCausalLM`` with TE-accelerated decoder layers.

    The underlying ``GemmaDecoderLayer`` instances are monkey-patched with
    ``TEGemmaDecoderLayer`` during construction.  The ``generate`` method
    implements an optimized autoregressive loop using TE's ``InferenceParams``
    for KV caching and optional FP8 precision.

    Config extensions (injected at runtime):
        ``config.fp8``  -- enable FP8 quantization.
        ``config.fuse_qkv_params``  -- fuse Q/K/V into a single parameter.
        ``config.max_seq_length``  -- maximum sequence length for KV cache.
        ``config.is_paged``  -- use paged KV cache.
        ``config.generation_cuda_graphs``  -- flag checked externally.

    Args:
        config: ``GemmaConfig`` extended with the fields above.
    """

    def __init__(self, config: GemmaConfig):
        dtype = torch.bfloat16
        with replace_decoder(te_decoder_cls=TEGemmaDecoderLayer):
            super().__init__(config)

        self.config = config
        self.to(dtype).cuda()
        self.hidden_size = config.hidden_size

        self._model_context_phase = GemmaModelWrapper(self.model, dtype, self.lm_head)
        self._model_generation_phase = GemmaGenerationWrapper(
            lm_head=self.lm_head,
            model=self.model,
            dtype=dtype,
        )

        if self.config.fp8:
            self.fp8_recipe = get_default_fp8_recipe()

        # Shared RoPE embeddings (compatible with CUDA Graphs).
        self.te_rope_emb = RotaryPositionEmbedding(self.config.head_dim)(
            max_seq_len=self.config.max_position_embeddings
        ).cuda()

    # ------------------------------------------------------------------
    # Padding helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _padding_to_end(inputs: torch.Tensor, lengths: torch.Tensor, max_seq_len=None):
        """Shift left-padded sequences to right-padded (end-padded) in-place."""
        max_seq_len = torch.max(lengths) if max_seq_len is None else max_seq_len
        batch_size, max_seq_len = inputs.shape
        new_input_ids = inputs.clone()
        for i in range(batch_size):
            new_input_ids[i, : lengths[i]] = inputs[i, (max_seq_len - lengths[i]) : max_seq_len]
            new_input_ids[i, lengths[i] :] = inputs[i, 0 : (max_seq_len - lengths[i])]
        actual_max_seq_len = max_seq_len
        inputs.data = new_input_ids[:, :actual_max_seq_len]

    # ------------------------------------------------------------------
    # Buffer management
    # ------------------------------------------------------------------

    def _create_or_fetch_hidden_states_buffer(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Allocate a hidden-states buffer matching the input shape."""
        return torch.empty(
            (input_ids.shape[0], input_ids.shape[1], self.hidden_size),
            device="cuda",
            dtype=torch.float32,
        )

    def _create_or_fetch_inference_params(self, *args, **kwargs) -> InferenceParams:
        """Create a fresh ``InferenceParams`` KV cache."""
        return InferenceParams(*args, **kwargs)

    def _get_generation_buffer(self, hidden_states_buffer, data_to_copy=None):
        """
        Return a contiguous ``[B, 1, H]`` view from the start of
        *hidden_states_buffer* and optionally copy *data_to_copy* into it.
        """
        output = hidden_states_buffer.view(-1)[
            : hidden_states_buffer.shape[0] * hidden_states_buffer.shape[2]
        ]
        if data_to_copy is not None:
            output.copy_(data_to_copy.reshape(-1))
        return output.view(
            (hidden_states_buffer.shape[0], 1, hidden_states_buffer.shape[2])
        )

    # ------------------------------------------------------------------
    # Context / prefill phase
    # ------------------------------------------------------------------

    def setup_and_run_context_phase(self, input_ids, inference_params):
        """Run the full-sequence prefill and return the first generated token."""
        hidden_states = self._create_or_fetch_hidden_states_buffer(input_ids)
        hidden_states.copy_(self.model.embed_tokens(input_ids))

        lengths = input_ids.ne(0).sum(dim=1)
        inference_params.pre_step(OrderedDict(zip(list(range(len(lengths))), lengths.tolist())))

        logits = self._model_context_phase(
            hidden_states,
            attention_mask=None,
            attn_mask_type="padding_causal",
            rope_emb=self.te_rope_emb,
        )

        logits = logits[torch.arange(logits.size(0)), lengths - 1, :]
        next_tokens = torch.argmax(logits, dim=1)

        hidden_states = self._get_generation_buffer(
            hidden_states, self.model.embed_tokens(next_tokens)
        )
        return hidden_states, next_tokens

    # ------------------------------------------------------------------
    # Autoregressive generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        pad_token_id: int = 0,
        max_new_tokens: int = 0,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Autoregressively generate tokens using TE-accelerated decoding.

        Args:
            input_ids: Left-padded input token IDs ``[B, S]``.
            pad_token_id: Token ID used for padding.
            max_new_tokens: Number of new tokens to generate.

        Returns:
            Tensor of shape ``[B, S + max_new_tokens + 1]`` with input and
            generated tokens concatenated.
        """
        self.eval()

        with autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), te.pytorch.autocast(
            enabled=self.config.fp8, recipe=self.fp8_recipe if self.config.fp8 else None
        ):
            lengths = torch.sum(input_ids.ne(pad_token_id), dim=-1).squeeze()
            TEGemmaForCausalLM._padding_to_end(
                input_ids,
                lengths,
                max_seq_len=(
                    self.config.cuda_graphs_static_max_context_len
                    if self.config.generation_cuda_graphs
                    else None
                ),
            )

            batch_size = input_ids.shape[0]
            max_input_sequence_len = self.config.max_seq_length

            inference_params = self._create_or_fetch_inference_params(
                max_batch_size=batch_size,
                max_sequence_length=max_input_sequence_len,
                num_heads_kv=self.config.num_key_value_heads,
                head_dim_v=self.config.head_dim,
                head_dim_k=self.config.head_dim,
                dtype=torch.bfloat16,
                is_paged=self.config.is_paged,
                page_size=16,
                total_num_pages=batch_size * max_input_sequence_len // 16,
            )

            self._model_context_phase.set_inference_params(inference_params)
            self._model_generation_phase.set_inference_params(inference_params)

            # --- Prefill ---
            hidden_states, next_tokens = self.setup_and_run_context_phase(
                input_ids, inference_params
            )

            # --- Decode loop ---
            lengths_tensor = torch.ones((next_tokens.shape[0],), dtype=int)
            inference_params.pre_step(
                OrderedDict(zip(list(range(len(lengths_tensor))), lengths_tensor.tolist()))
            )
            output_tokens = [next_tokens]

            for _ in range(max_new_tokens):
                next_tokens = self._model_generation_phase(
                    hidden_states,
                    mask=None,
                    attn_mask_type="padding",
                    rope_emb=self.te_rope_emb,
                )
                lengths_tensor = torch.ones((next_tokens.shape[0],), dtype=int)
                inference_params.pre_step(
                    OrderedDict(zip(list(range(len(lengths_tensor))), lengths_tensor.tolist()))
                )
                output_tokens.append(next_tokens.clone())

            return torch.cat(
                (input_ids, torch.stack(output_tokens).permute([1, 0])), dim=1
            )

    def forward(self, *args, **kwargs):
        """Forward pass used during calibration to generate FP8 scaling data."""
        self._model_context_phase.set_inference_params(None)
        hidden_states = self.model.embed_tokens(kwargs["input_ids"])
        logits = self._model_context_phase(
            hidden_states,
            attention_mask=(kwargs["input_ids"] == 0),
            attn_mask_type="padding_causal",
        )
        return logits


class TEGemmaForCausalLMCudaGraphs(TEGemmaForCausalLM):
    """
    CUDA-Graph-captured variant of ``TEGemmaForCausalLM``.

    Allocates static buffers for hidden states and the KV cache so that
    tensor addresses remain stable across graph replays.  Call ``record()``
    after construction to capture the prefill and decode graphs.

    Additional config fields:
        ``config.cuda_graphs_static_batch_size``
        ``config.cuda_graphs_static_max_context_len``
    """

    def __init__(self, config: GemmaConfig):
        super().__init__(config)
        self.config = config

        self.hidden_states_buffer = torch.empty(
            (
                self.config.cuda_graphs_static_batch_size,
                self.config.cuda_graphs_static_max_context_len,
                self.config.hidden_size,
            )
        ).cuda()

        self.generation_buffer = self._get_generation_buffer(self.hidden_states_buffer)

        self.inference_params = InferenceParams(
            max_batch_size=self.config.cuda_graphs_static_batch_size,
            max_sequence_length=self.config.cuda_graphs_static_max_context_len,
            num_heads_kv=self.config.num_key_value_heads,
            head_dim_v=self.config.head_dim,
            head_dim_k=self.config.head_dim,
            dtype=torch.bfloat16,
            is_paged=self.config.is_paged,
            page_size=16,
            total_num_pages=self.config.cuda_graphs_static_batch_size
            * self.config.cuda_graphs_static_max_context_len
            // 16,
        )

        self._model_generation_phase.set_inference_params(self.inference_params)
        self._model_context_phase.set_inference_params(self.inference_params)

    def record(self):
        """Capture CUDA Graphs for both the prefill and decode phases."""
        self.eval()

        input_shape = (
            self.config.cuda_graphs_static_batch_size,
            self.config.cuda_graphs_static_max_context_len,
        )
        lengths = torch.tensor([9] * self.config.cuda_graphs_static_batch_size).to(
            device="cuda", dtype=torch.int32
        )
        self.inference_params.pre_step(
            OrderedDict(zip(list(range(len(lengths))), lengths.tolist()))
        )

        self._model_context_phase = self.record_graph(
            self._model_context_phase,
            self.hidden_states_buffer,
            attn_mask_type="padding_causal",
            rope_emb=self.te_rope_emb,
        )

        input_shape = (self.config.cuda_graphs_static_batch_size, 1)
        lengths = torch.tensor(input_shape[0] * [1], device="cuda", dtype=torch.int32)
        self.inference_params.pre_step(
            OrderedDict(zip(list(range(len(lengths))), lengths.tolist()))
        )

        self._model_generation_phase = self.record_graph(
            self._model_generation_phase,
            self.generation_buffer,
            attn_mask_type="padding",
            rope_emb=self.te_rope_emb,
        )

    def _create_or_fetch_hidden_states_buffer(self, *args, **kwargs):
        """Return the pre-allocated static hidden-states buffer."""
        return self.hidden_states_buffer

    def _create_or_fetch_inference_params(self, *args, **kwargs):
        """Reset and return the pre-allocated static InferenceParams."""
        self.inference_params.reset()
        return self.inference_params

    @torch.no_grad()
    def record_graph(self, function, input_tensor, **sample_kwargs):
        """Capture a CUDA Graph for the given callable."""
        fp8_recipe = get_default_fp8_recipe()
        with autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            graphed_function = te.pytorch.make_graphed_callables(
                function,
                (input_tensor,),
                enabled=self.config.fp8,
                recipe=fp8_recipe,
                allow_unused_input=True,
                num_warmup_iters=5,
                sample_kwargs=sample_kwargs,
            )
        return graphed_function
