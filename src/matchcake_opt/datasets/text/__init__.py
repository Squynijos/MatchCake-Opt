"""
Text data for language models: text sources, ClimbMix download helper, BOS-aligned packing of documents
(pretraining) and of chat conversations (SFT).

A :class:`TextSource` gives documents; a :class:`PackedTokenStream` tokenizes and packs them into
``(inputs, targets)`` batches; :class:`~matchcake_opt.datamodules.PretrainDataModule` wires both into Lightning.
"""

from .download import (
    CLIMBMIX_BASE_URL,
    CLIMBMIX_MAX_SHARD,
    CLIMBMIX_VAL_SHARD,
    default_climbmix_dir,
    download_climbmix_shard,
    download_climbmix_shards,
)
from .packing import (
    PackedConversationStream,
    PackedTokenLoader,
    PackedTokenStream,
    StatefulBatchStream,
    best_fit_fill_row,
    best_fit_index,
)
from .sources import (
    HFTextDataset,
    ParquetShards,
    TextFiles,
    TextSource,
    list_parquet_files,
)

__all__ = [
    "CLIMBMIX_BASE_URL",
    "CLIMBMIX_MAX_SHARD",
    "CLIMBMIX_VAL_SHARD",
    "HFTextDataset",
    "PackedConversationStream",
    "PackedTokenLoader",
    "PackedTokenStream",
    "ParquetShards",
    "StatefulBatchStream",
    "TextFiles",
    "TextSource",
    "best_fit_fill_row",
    "best_fit_index",
    "default_climbmix_dir",
    "download_climbmix_shard",
    "download_climbmix_shards",
    "list_parquet_files",
]
