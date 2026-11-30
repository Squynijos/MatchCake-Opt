"""
Adapter for tokenizer directories written by nanochat (https://github.com/karpathy/nanochat).

Only the on-disk format is reused (a pickled ``tiktoken.Encoding`` in ``tokenizer.pkl``); no nanochat code is
copied here. The chat template ported from nanochat lives in :mod:`matchcake_opt.tokenizers.chat_template`.
"""

import pickle
from pathlib import Path
from typing import Union

import tiktoken

from .chat_template import BOS_TOKEN
from .tiktoken_tokenizer import TiktokenTokenizer


class NanochatTokenizer(TiktokenTokenizer):
    """
    Tokenizer trained with nanochat's ``scripts/tok_train.py``.

    nanochat saves its tokenizer as a pickled ``tiktoken.Encoding`` in ``<tokenizer_dir>/tokenizer.pkl``
    (by default ``~/.cache/nanochat/tokenizer``). It already contains ``<|bos|>`` and the chat special tokens, so
    token ids match the ones used by nanochat. The ``token_bytes.pt`` file nanochat writes next to it is not
    needed: :meth:`token_bytes` computes the same table.

    .. warning:: Loading a pickle can run arbitrary code: only load tokenizer directories you trust.

    Example config::

        tokenizer:
          class_path: matchcake_opt.tokenizers.NanochatTokenizer
          init_args: {tokenizer_dir: ~/.cache/nanochat/tokenizer}
    """

    TOKENIZER_NAME = "NanochatTokenizer"
    PICKLE_FILENAME = "tokenizer.pkl"

    def __init__(self, tokenizer_dir: Union[str, Path], *, num_threads: int = 8):
        """
        :param tokenizer_dir: Directory containing ``tokenizer.pkl``.
        :param num_threads: Threads used to encode batches of texts.
        """
        pickle_path = Path(tokenizer_dir).expanduser() / self.PICKLE_FILENAME
        if not pickle_path.exists():
            raise FileNotFoundError(f"No nanochat tokenizer found at {pickle_path}.")
        with open(pickle_path, "rb") as f:
            encoding = pickle.load(f)
        if not isinstance(encoding, tiktoken.Encoding):
            raise TypeError(f"{pickle_path} does not contain a tiktoken.Encoding (got {type(encoding)}).")
        self.tokenizer_dir = pickle_path.parent
        super().__init__(name=None, encoding=encoding, bos_token=BOS_TOKEN, num_threads=num_threads)
