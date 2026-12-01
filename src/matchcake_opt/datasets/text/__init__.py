"""
Text data for language models: the :class:`TextDataset` source (Hugging Face ``datasets``) and BOS-aligned packing
of documents (pretraining) and of chat conversations (SFT).

A :class:`TextDataset` gives documents; a :class:`PackedTokenStream` tokenizes and packs them into
``(inputs, targets)`` batches; :class:`~matchcake_opt.datamodules.PretrainDataModule` wires both into Lightning.
"""

from .packing import (
    PackedConversationStream,
    PackedTokenLoader,
    PackedTokenStream,
    StatefulBatchStream,
    best_fit_fill_row,
    best_fit_index,
)
from .text_dataset import TextDataset

__all__ = [
    "PackedConversationStream",
    "PackedTokenLoader",
    "PackedTokenStream",
    "StatefulBatchStream",
    "TextDataset",
    "best_fit_fill_row",
    "best_fit_index",
]
