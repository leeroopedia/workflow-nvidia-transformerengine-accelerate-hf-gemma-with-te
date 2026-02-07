"""
Thin wrappers around the Gemma model for context (prefill) and generation
(decode) phases.

These wrappers standardize buffer usage, mask types, rotary embeddings, and
KV-cache flow so that both phases are compatible with CUDA Graphs.
They own no parameters -- they simply delegate to the shared ``GemmaModel``
and ``lm_head``.
"""

import torch
from transformers.models.gemma.modeling_gemma import GemmaModel


class GemmaModelWrapper(torch.nn.Module):
    """
    Wraps HuggingFace ``GemmaModel`` for the **context / prefill** phase.

    Runs every decoder layer in sequence, applies the final RMSNorm, and
    projects to vocabulary logits via ``lm_head``.  All tensor operations
    use in-place copies so that pointer addresses remain stable under CUDA
    Graph capture.

    Args:
        model: The underlying ``GemmaModel`` instance.
        dtype: Compute dtype (typically ``torch.bfloat16``).
        lm_head: The language-model head (``nn.Linear``).
    """

    def __init__(
        self,
        model: GemmaModel,
        dtype: torch.dtype,
        lm_head: torch.nn.Module,
    ):
        super().__init__()
        self.model = model
        self.normalizer = torch.tensor(self.model.config.hidden_size**0.5, dtype=dtype)
        self.lm_head = lm_head

    def set_inference_params(self, inference_params):
        """Attach TE ``InferenceParams`` for KV caching."""
        self.inference_params = inference_params

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        attn_mask_type: str = "arbitrary",
        rope_emb: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Run the full decoder stack and return vocabulary logits.

        Args:
            hidden_states: Embedded token representations ``[B, S, H]``.
            attention_mask: Optional attention mask.
            attn_mask_type: TE mask type (``"padding_causal"`` for prefill).
            rope_emb: Precomputed rotary position embeddings.

        Returns:
            Logits tensor of shape ``[B, S, V]``.
        """
        with torch.no_grad():
            # Scale embeddings by sqrt(hidden_size) -- Gemma convention.
            hidden_states.data[:] = hidden_states.data[:] * self.normalizer

            for decoder_layer in self.model.layers:
                hidden_states.data[:] = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    self_attn_mask_type=self.mask if attn_mask_type is None else attn_mask_type,
                    inference_params=self.inference_params,
                    rope_emb=rope_emb,
                )[0]

        hidden_states.copy_(self.model.norm(hidden_states))
        logits = self.lm_head(hidden_states)

        if self.training:
            logits = logits.float()

        return logits


class GemmaGenerationWrapper(torch.nn.Module):
    """
    Wraps HuggingFace ``GemmaModel`` for the **single-token decode** phase.

    Takes a batch of single-token hidden states, runs them through the model,
    selects the argmax next token, and writes the new embedding back into the
    buffer in-place.

    Args:
        model: The underlying ``GemmaModel`` instance.
        lm_head: The language-model head (``nn.Linear``).
        dtype: Compute dtype (typically ``torch.bfloat16``).
    """

    def __init__(
        self,
        model: GemmaModel,
        lm_head: torch.nn.Module,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.model = model
        self.gemma_layers = GemmaModelWrapper(model, dtype, lm_head)

    def set_inference_params(self, inference_params):
        """Attach TE ``InferenceParams`` for KV caching."""
        self.inference_params = inference_params
        self.gemma_layers.set_inference_params(inference_params)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor = None,
        attn_mask_type: str = "arbitrary",
        rope_emb: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Decode one step: run model, pick argmax token, update buffer.

        Args:
            hidden_states: Token embeddings ``[B, 1, H]``.
            mask: Optional attention mask.
            attn_mask_type: TE mask type (``"padding"`` for decode).
            rope_emb: Precomputed rotary position embeddings.

        Returns:
            Next token IDs ``[B]``.
        """
        logits = self.gemma_layers(
            hidden_states, attention_mask=mask, attn_mask_type=attn_mask_type, rope_emb=rope_emb
        )

        assert logits.shape[0] == hidden_states.shape[0]
        assert logits.shape[1] == hidden_states.shape[1]

        logits = logits[:, -1, :]
        next_tokens = torch.argmax(logits, dim=1)

        # In-place copy for CUDA Graph compatibility.
        hidden_states.copy_(self.model.embed_tokens(next_tokens).unsqueeze(1))

        return next_tokens
