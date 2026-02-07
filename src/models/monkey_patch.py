"""
Context manager for monkey-patching HuggingFace's ``GemmaDecoderLayer``
with a Transformer Engine replacement.

This allows HuggingFace model initialization code to construct TE-backed
layers transparently, without modifying the upstream ``transformers`` library.
"""

from contextlib import contextmanager

import transformers
from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer


@contextmanager
def replace_decoder(te_decoder_cls):
    """
    Temporarily replace ``GemmaDecoderLayer`` with a TE-backed class.

    While the context is active, any code that instantiates a
    ``GemmaDecoderLayer`` (e.g. ``GemmaForCausalLM.__init__``) will
    receive an instance of *te_decoder_cls* instead.  The original
    class is restored on exit.

    Args:
        te_decoder_cls: A class compatible with HF's ``GemmaDecoderLayer``
            interface (typically ``TEGemmaDecoderLayer``).

    Yields:
        None
    """
    original_cls = transformers.models.gemma.modeling_gemma.GemmaDecoderLayer
    transformers.models.gemma.modeling_gemma.GemmaDecoderLayer = te_decoder_cls
    try:
        yield
    finally:
        transformers.models.gemma.modeling_gemma.GemmaDecoderLayer = original_cls
