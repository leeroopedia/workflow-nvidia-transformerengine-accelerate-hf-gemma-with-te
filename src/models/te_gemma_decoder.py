"""
TE-accelerated Gemma decoder layer.

Wraps Transformer Engine's TransformerLayer to be a drop-in replacement for
HuggingFace's GemmaDecoderLayer, mapping Gemma architecture parameters
(RMSNorm, GeGLU activation, GQA) to their TE equivalents.
"""

import transformer_engine as te
from transformers.models.gemma.modeling_gemma import GemmaConfig


class TEGemmaDecoderLayer(te.pytorch.TransformerLayer):
    """
    Drop-in replacement for HuggingFace's ``GemmaDecoderLayer`` built on
    Transformer Engine's ``TransformerLayer``.

    This maps Gemma-specific architecture choices to TE parameters:

    - **RMSNorm** with zero-centered gamma (Gemma convention)
    - **GeGLU** activation in the MLP
    - **Grouped Query Attention** via ``num_gqa_groups``
    - **No bias** in linear projections
    - **bshd** attention input format for HuggingFace compatibility

    Args:
        config: HuggingFace ``GemmaConfig`` with model hyperparameters.
        layer_idx: Zero-indexed layer number (TE uses 1-indexed internally).
        *args: Positional args forwarded for HF compatibility.
        **kwargs: Keyword args forwarded for HF compatibility.
    """

    def __init__(self, config: GemmaConfig, layer_idx: int, *args, **kwargs):
        self.gemma_config = config

        super().__init__(
            hidden_size=config.hidden_size,
            ffn_hidden_size=config.intermediate_size,
            num_attention_heads=config.num_attention_heads,
            bias=False,
            layernorm_epsilon=config.rms_norm_eps,
            hidden_dropout=0,
            attention_dropout=0,
            fuse_qkv_params=config.fuse_qkv_params,
            normalization="RMSNorm",
            activation="geglu",
            attn_input_format="bshd",
            num_gqa_groups=config.num_key_value_heads,
            kv_channels=self.gemma_config.head_dim,
            # TE layer numbering starts from 1, not 0.
            layer_number=layer_idx + 1,
            zero_centered_gamma=True,
        )

    def forward(self, *args, **kwargs):
        """Forward pass with HF-incompatible kwargs filtered out."""
        keys_to_remove = [
            "position_ids",
            "past_key_value",
            "output_attentions",
            "use_cache",
            "cache_position",
        ]
        for key in keys_to_remove:
            kwargs.pop(key, None)

        rope_emb = kwargs.pop("rope_emb", None)

        # Return a tuple for HuggingFace compatibility.
        return (super().forward(*args, rotary_pos_emb=rope_emb, **kwargs),)
