"""
Command line entrypoint of the language-model pipeline (``matchcake-opt`` console script).

.. code-block:: bash

    matchcake-opt fit --config runs/pretrain_example.yaml
    matchcake-opt validate --config runs/pretrain_example.yaml --ckpt_path path/to/last.ckpt
    matchcake-opt test --config runs/pretrain_example.yaml --ckpt_path path/to/last.ckpt

A run config is a LightningCLI config with one extra top-level block, ``tokenizer``. The tokenizer is instantiated
once and shared through instantiation links:

- ``tokenizer`` -> ``data.init_args.tokenizer`` (encodes the documents),
- ``tokenizer`` -> ``model.init_args.tokenizer`` (bits per byte, decoding in callbacks),
- ``tokenizer.vocab_size`` -> ``model.init_args.backbone.init_args.vocab_size`` (the backbone's output size).

These three targets must therefore not be written in the config. The optimizer and the learning-rate scheduler are
constructor arguments of :class:`~matchcake_opt.modules.LanguageModel` (``model.init_args.optimizer`` /
``model.init_args.lr_scheduler``), not LightningCLI's top-level ``optimizer`` / ``lr_scheduler`` keys, which are
disabled.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Union

import lightning
import torch
from jsonargparse import class_from_function
from lightning.pytorch.cli import (
    ArgsType,
    LightningArgumentParser,
    LightningCLI,
    _get_short_description,
)
from lightning.pytorch.utilities import rank_zero_info

from .modules.language_model import LanguageModel
from .tokenizers.base_tokenizer import BaseTokenizer


def tokenizer_vocab_size(tokenizer: BaseTokenizer) -> int:
    """Value linked into ``model.init_args.backbone.init_args.vocab_size`` (special tokens included)."""
    return int(tokenizer.vocab_size)


def metrics_to_floats(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Scalar tensors to Python numbers, so that metrics can be dumped as JSON and compared without torch."""
    out: Dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.item()
        out[str(key)] = value
    return out


class MatchCakeOptCLI(LightningCLI):
    """
    LightningCLI of the language-model pipeline.

    Differences with a plain ``LightningCLI``:

    - a required top-level ``tokenizer`` (any :class:`~matchcake_opt.tokenizers.BaseTokenizer`), instantiated
      once and linked into the datamodule, the model and the backbone's ``vocab_size`` (see the module docstring);
    - ``model`` is a :class:`~matchcake_opt.modules.LanguageModel` (or subclass) and ``data`` any
      ``LightningDataModule`` taking a ``tokenizer`` argument, both given with ``class_path`` / ``init_args``;
    - no top-level ``optimizer`` / ``lr_scheduler``: they are ``model.init_args`` entries;
    - subcommands ``fit``, ``validate``, ``test``; more can be added by subclasses (:meth:`extra_subcommands`);
    - the metrics of the subcommand are kept in :attr:`metrics` and written to
      ``<trainer.log_dir>/<subcommand>_metrics.json``, next to the resolved ``config.yaml`` and the
      ``checkpoints/`` directory.

    Adding a subcommand (e.g. ``chat-eval``): return ``{"chat-eval": {"model", "datamodule"}}`` from
    :meth:`extra_subcommands` and implement a method ``chat_eval(self, model, datamodule, <args>)`` on the CLI. Its
    typed arguments become command line / config options of the subcommand, the instantiated components are passed
    as ``model`` / ``datamodule``, and a returned dict (or list of dicts) becomes :attr:`metrics`.
    """

    METRICS_FILENAME = "{subcommand}_metrics.json"

    def __init__(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("model_class", LanguageModel)
        kwargs.setdefault("subclass_mode_model", True)
        kwargs.setdefault("datamodule_class", lightning.LightningDataModule)
        kwargs.setdefault("subclass_mode_data", True)
        kwargs.setdefault("auto_configure_optimizers", False)
        # Resuming a run in the same log directory rewrites its config instead of aborting.
        kwargs.setdefault("save_config_kwargs", {"overwrite": True})
        self.metrics: Dict[str, Any] = {}
        """Metrics of the last subcommand that ran (see :meth:`collect_metrics`)."""
        self.metrics_path: Optional[str] = None
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ parser

    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        parser.add_subclass_arguments(BaseTokenizer, "tokenizer", required=True)
        parser.link_arguments("tokenizer", "data.init_args.tokenizer", apply_on="instantiate")
        parser.link_arguments("tokenizer", "model.init_args.tokenizer", apply_on="instantiate")
        parser.link_arguments(
            "tokenizer",
            "model.init_args.backbone.init_args.vocab_size",
            compute_fn=tokenizer_vocab_size,
            apply_on="instantiate",
        )

    @staticmethod
    def subcommands() -> Dict[str, Set[str]]:
        return {
            "fit": {"model", "train_dataloaders", "val_dataloaders", "datamodule"},
            "validate": {"model", "dataloaders", "datamodule"},
            "test": {"model", "dataloaders", "datamodule"},
        }

    @staticmethod
    def extra_subcommands() -> Dict[str, Set[str]]:
        """
        Subcommands implemented by methods of the CLI instead of the trainer: name -> method arguments filled by
        the CLI (not exposed as options). The method is the name with ``-`` replaced by ``_``.
        """
        return {}

    @classmethod
    def all_subcommands(cls) -> Dict[str, Set[str]]:
        return {**cls.subcommands(), **cls.extra_subcommands()}

    @staticmethod
    def _method_name(subcommand: str) -> str:
        return subcommand.replace("-", "_")

    def _setup_parser_kwargs(self, parser_kwargs: Dict[str, Any]) -> Any:
        names = self.all_subcommands().keys()
        main_kwargs = {k: v for k, v in parser_kwargs.items() if k not in names}
        subparser_kwargs = {k: v for k, v in parser_kwargs.items() if k in names}
        return main_kwargs, subparser_kwargs

    def _add_subcommands(self, parser: LightningArgumentParser, **kwargs: Any) -> None:
        """Same as ``LightningCLI._add_subcommands``, plus the :meth:`extra_subcommands` (methods of the CLI)."""
        self._subcommand_parsers: Dict[str, LightningArgumentParser] = {}
        parser_subcommands = parser.add_subcommands()
        trainer_class = (
            self.trainer_class if isinstance(self.trainer_class, type) else class_from_function(self.trainer_class)
        )
        extra = self.extra_subcommands()
        for subcommand in self.all_subcommands():
            klass = type(self) if subcommand in extra else trainer_class
            fn = getattr(klass, self._method_name(subcommand))
            description = _get_short_description(fn)
            subparser_kwargs = dict(kwargs.get(subcommand, {}))
            subparser_kwargs.setdefault("description", description)
            subcommand_parser = self._prepare_subcommand_parser(klass, subcommand, **subparser_kwargs)
            self._subcommand_parsers[subcommand] = subcommand_parser
            parser_subcommands.add_subcommand(subcommand, subcommand_parser, help=description)

    def _prepare_subcommand_parser(self, klass: type, subcommand: str, **kwargs: Any) -> LightningArgumentParser:
        parser = self.init_parser(**kwargs)
        self._add_arguments(parser)
        skip: Set[Union[str, int]] = set(self.all_subcommands()[subcommand])
        added = parser.add_method_arguments(klass, self._method_name(subcommand), skip=skip)
        self._subcommand_method_arguments[subcommand] = added
        return parser

    def _parse_ckpt_path(self) -> None:
        """
        With ``--ckpt_path``, the model hyperparameters saved in the checkpoint override the config (as in
        ``LightningCLI``), so ``validate`` / ``test`` rebuild the model that was trained.

        ``LightningCLI`` passes them as flat ``init_args`` with a ``_class_path`` key, which a subclass-mode
        ``model`` rejects; here they are given as a ``class_path`` / ``init_args`` block, without the values that
        come from config links (``tokenizer``, the backbone's ``vocab_size``). ``init_from`` is set to ``None``: the
        checkpoint already holds the weights, so the previous stage's checkpoint (e.g. the pretraining run an SFT
        run started from) is not read again.
        """
        if not self.config.get("subcommand"):
            return
        ckpt_path = self.config[self.config.subcommand].get("ckpt_path")
        if not ckpt_path or not Path(ckpt_path).is_file():
            return
        ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
        hparams = dict(ckpt.get("hyper_parameters", {}))
        hparams.pop("_instantiator", None)
        class_path = hparams.pop("_class_path", None)
        if not hparams or class_path is None:
            return
        hparams.pop("tokenizer", None)
        backbone = hparams.get("backbone")
        if isinstance(backbone, dict) and isinstance(backbone.get("init_args"), dict):
            backbone = {**backbone, "init_args": dict(backbone["init_args"])}
            backbone["init_args"].pop("vocab_size", None)
            hparams["backbone"] = backbone
        hparams["init_from"] = None
        model = {"class_path": class_path, "init_args": hparams}
        try:
            self.config = self.parser.parse_object({self.config.subcommand: {"model": model}}, self.config)
        except SystemExit:
            sys.stderr.write("Parsing of ckpt_path hyperparameters failed!\n")
            raise

    # ------------------------------------------------------------------ running

    def _run_subcommand(self, subcommand: str) -> None:
        method = self._method_name(subcommand)
        before_fn = getattr(self, f"before_{method}", None)
        if callable(before_fn):
            before_fn()
        if subcommand in self.extra_subcommands():
            fn = getattr(self, method)
        else:
            fn = getattr(self, method, getattr(self.trainer, method))
        fn_kwargs = self._prepare_subcommand_kwargs(subcommand)
        start = time.perf_counter()
        result = fn(**fn_kwargs)
        elapsed = time.perf_counter() - start
        self.metrics = self.collect_metrics(subcommand, result)
        self.metrics[f"{method}_time"] = elapsed
        self.save_metrics(subcommand)
        after_fn = getattr(self, f"after_{method}", None)
        if callable(after_fn):
            after_fn()

    def collect_metrics(self, subcommand: str, result: Any) -> Dict[str, Any]:
        """
        Metrics of a subcommand as a flat dict of numbers.

        ``fit`` returns nothing, so its metrics are the trainer's last logged values (``callback_metrics``: last
        ``train_loss``, last ``val_loss`` / ``val_bpb``, ...) plus ``global_step``. ``validate`` / ``test`` return
        one dict per dataloader; they are merged (keys are prefixed by Lightning when there are several).
        """
        metrics: Dict[str, Any] = {}
        if isinstance(result, dict):
            metrics.update(result)
        elif isinstance(result, (list, tuple)):
            for item in result:
                if isinstance(item, dict):
                    metrics.update(item)
        if subcommand == "fit" or not metrics:
            metrics = {**dict(self.trainer.callback_metrics), **metrics}
        metrics = metrics_to_floats(metrics)
        if subcommand == "fit":
            metrics["global_step"] = int(self.trainer.global_step)
        return metrics

    def save_metrics(self, subcommand: str) -> Optional[str]:
        """Write :attr:`metrics` as JSON in the trainer's log directory (global rank 0); returns the path."""
        log_dir = self.trainer.log_dir
        if log_dir is None or not self.trainer.is_global_zero:
            return None
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, self.METRICS_FILENAME.format(subcommand=self._method_name(subcommand)))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=4, sort_keys=True, default=str)
        self.metrics_path = path
        rank_zero_info(f"Metrics saved to {path}")
        return path


def run(args: ArgsType = None, cli_class: type = MatchCakeOptCLI, **cli_kwargs: Any) -> Dict[str, Any]:
    """
    Run one subcommand from Python and return its metrics (AutoML-friendly, like ``LightningPipeline.run()``).

    :param args: Command line arguments, e.g. ``["fit", "--config", "runs/smoke_cpu.yaml"]``, or a config dict
        ``{"fit": {...}}``. ``None`` reads ``sys.argv``.
    :param cli_class: CLI class (a subclass of :class:`MatchCakeOptCLI`).
    :param cli_kwargs: Extra keyword arguments of the CLI class.
    :return: The metrics of the subcommand (also written to ``<log_dir>/<subcommand>_metrics.json``).
    """
    cli = cli_class(args=args, **cli_kwargs)
    return dict(cli.metrics)


def main(args: Optional[Iterable[str]] = None) -> None:
    """
    Entry point of the ``matchcake-opt`` console script.

    The current directory is put on ``sys.path`` (as ``python -m`` does), so that ``class_path`` entries can name
    modules of the project the command is run from (e.g. ``my_project.models.MyFermionicLM``).
    """
    if os.getcwd() not in sys.path and "" not in sys.path:
        sys.path.insert(0, os.getcwd())
    MatchCakeOptCLI(args=None if args is None else list(args))


if __name__ == "__main__":  # pragma: no cover
    main()
