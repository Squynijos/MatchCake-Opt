"""
Text data for language-model pretraining: text sources, ClimbMix download helper and BOS-aligned packing.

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
from .packing import PackedTokenLoader, PackedTokenStream, best_fit_fill_row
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
    "PackedTokenLoader",
    "PackedTokenStream",
    "ParquetShards",
    "TextFiles",
    "TextSource",
    "best_fit_fill_row",
    "default_climbmix_dir",
    "download_climbmix_shard",
    "download_climbmix_shards",
    "list_parquet_files",
]
