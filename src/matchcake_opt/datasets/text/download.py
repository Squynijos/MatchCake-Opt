"""
Download helper for nanochat's ClimbMix pretraining shards.

Ported from ``nanochat/dataset.py`` of nanochat (https://github.com/karpathy/nanochat): same URL, shard names,
validation shard and default directory, so shards are shared with a nanochat checkout on the same machine.

Original code under the MIT License:

    MIT License

    Copyright (c) 2025 Andrej Karpathy

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Changes from the original: standard library ``urllib`` instead of ``requests``, a thread pool instead of a
process pool, ``logging`` instead of ``print``, a failed download raises instead of returning ``False``.

Command line (downloads the first 8 train shards and the val shard)::

    python -m matchcake_opt.datasets.text.download -n 8
"""

import argparse
import logging
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)

CLIMBMIX_BASE_URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
CLIMBMIX_MAX_SHARD = 6542
"""Index of the last ClimbMix shard (``shard_06542.parquet``)."""
CLIMBMIX_VAL_SHARD = CLIMBMIX_MAX_SHARD
"""nanochat pins the validation split to the last shard."""


def climbmix_shard_filename(index: int) -> str:
    return f"shard_{index:05d}.parquet"


def default_climbmix_dir() -> Path:
    """nanochat's ClimbMix directory: ``$NANOCHAT_BASE_DIR/base_data_climbmix`` (``~/.cache/nanochat`` by default)."""
    base_dir = os.environ.get("NANOCHAT_BASE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "nanochat"))
    return Path(base_dir) / "base_data_climbmix"


def download_file(url: str, path: Union[str, os.PathLike], max_attempts: int = 5, timeout: float = 30.0) -> Path:
    """
    Download ``url`` to ``path`` unless it exists, through a temporary file, with exponential backoff.

    :raises RuntimeError: When every attempt failed.
    """
    path = Path(path)
    if path.exists():
        logger.debug(f"Skipping {path} (already exists)")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    for attempt in range(1, max_attempts + 1):
        try:
            logger.info(f"Downloading {url} (attempt {attempt}/{max_attempts})")
            with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp_path, "wb") as file:
                shutil.copyfileobj(response, file, length=1024 * 1024)
            os.replace(tmp_path, path)
            return path
        except OSError as error:  # URLError and HTTPError are OSError subclasses
            logger.warning(f"Attempt {attempt}/{max_attempts} failed for {url}: {error}")
            tmp_path.unlink(missing_ok=True)
            if attempt < max_attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts.")


def download_climbmix_shard(index: int, data_dir: Optional[Union[str, os.PathLike]] = None, **kwargs) -> Path:
    """Download the ClimbMix shard ``index`` into ``data_dir`` (default :func:`default_climbmix_dir`)."""
    if not 0 <= index <= CLIMBMIX_MAX_SHARD:
        raise ValueError(f"ClimbMix shard index must be in [0, {CLIMBMIX_MAX_SHARD}], got {index}.")
    data_dir = Path(data_dir) if data_dir is not None else default_climbmix_dir()
    filename = climbmix_shard_filename(index)
    return download_file(f"{CLIMBMIX_BASE_URL}/{filename}", data_dir / filename, **kwargs)


def download_climbmix_shards(
    num_train_shards: int,
    data_dir: Optional[Union[str, os.PathLike]] = None,
    num_workers: int = 4,
    **kwargs,
) -> List[Path]:
    """
    Download the first ``num_train_shards`` ClimbMix shards plus the validation shard (always).

    Shards already on disk are skipped. Each shard is about 100 MB.

    :param num_train_shards: Number of train shards, ``-1`` for all of them.
    :param data_dir: Target directory (default :func:`default_climbmix_dir`).
    :param num_workers: Number of parallel downloads.
    :return: Paths of the train shards followed by the validation shard.
    """
    if num_train_shards < 0:
        num_train_shards = CLIMBMIX_MAX_SHARD
    indices = list(range(min(num_train_shards, CLIMBMIX_MAX_SHARD))) + [CLIMBMIX_VAL_SHARD]
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        return list(pool.map(lambda i: download_climbmix_shard(i, data_dir, **kwargs), indices))


def main(argv: Optional[List[str]] = None) -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Download nanochat's ClimbMix pretraining shards")
    parser.add_argument("-n", "--num-files", type=int, default=-1, help="Number of train shards, -1 for all")
    parser.add_argument("-w", "--num-workers", type=int, default=4, help="Number of parallel downloads")
    parser.add_argument("-d", "--data-dir", type=str, default=None, help="Target directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    paths = download_climbmix_shards(args.num_files, data_dir=args.data_dir, num_workers=args.num_workers)
    print(f"Done: {len(paths)} shards in {paths[0].parent}")


if __name__ == "__main__":  # pragma: no cover
    main()
