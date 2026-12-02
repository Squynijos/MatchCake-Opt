# MatchCake-Opt

[![Star on GitHub](https://img.shields.io/github/stars/MatchCake/MatchCake-Opt.svg?style=social)](https://github.com/MatchCake/MatchCake-Opt/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/MatchCake/MatchCake-Opt?style=social)](https://github.com/MatchCake/MatchCake-Opt/network/members)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-310/)
[![downloads](https://img.shields.io/pypi/dm/MatchCake-Opt)](https://pypi.org/project/MatchCake-Opt)
[![PyPI version](https://img.shields.io/pypi/v/MatchCake-Opt)](https://pypi.org/project/MatchCake-Opt)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

![Tests Workflow](https://github.com/MatchCake/MatchCake-Opt/actions/workflows/tests.yml/badge.svg)
![Dist Workflow](https://github.com/MatchCake/MatchCake-Opt/actions/workflows/build_dist.yml/badge.svg)
![Doc Workflow](https://github.com/MatchCake/MatchCake-Opt/actions/workflows/docs.yml/badge.svg)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Imports: isort](https://img.shields.io/badge/%20imports-isort-%231674b1?style=flat&labelColor=ef8336)](https://pycqa.github.io/isort/)


# Description

This package is plugin of [MatchCake](https://github.com/MatchCake/MatchCake). The main goal of this package is
to implement optimization pipelines and torch-modules that are used in MatchCake's projects.

If you’d like to request a new feature, dataset, or module, or if you have any questions or documentation requests, feel free to open a new GitHub issue [here](https://github.com/MatchCake/MatchCake-Opt/issues).

## Installation

### For users

With `python` and `pip` installed,
```bash
pip install git+https://github.com/MatchCake/MatchCake-Opt
```

With `uv` installed,
```bash
uv add "git+https://github.com/MatchCake/MatchCake-Opt"
```

To install the package with cu128 (CUDA), add `--extra cu128` to the installation commands above.


### For developers

With `python` and `pip` installed, run the following commands to install the dependencies:
```bash
python -m venv .venv
source .venv/bin/activate
pip install uv
uv sync --dev
```

With `uv` installed, run the following commands to install the dependencies:
```bash
uv venv .venv
uv sync --dev
```

If you'd like to contribute to this repository, please do so by submitting pull requests to the `dev` branch. Thank you!

## Quick Usage Exemple

```python
from typing import Optional

import numpy as np
import torch
from ax import ChoiceParameterConfig, RangeParameterConfig

from matchcake_opt.datasets import *
from matchcake_opt.modules.classification_model import ClassificationModel
from matchcake_opt.tr_pipeline.automl_pipeline import AutoMLPipeline


class LinearNN(ClassificationModel):
    MODEL_NAME = "LinearNN"
    HP_CONFIGS = [
        RangeParameterConfig(
            name="learning_rate",
            parameter_type="float",
            bounds=(1e-5, 0.1),
        ),
        RangeParameterConfig(
            name="n_neurons",
            parameter_type="int",
            bounds=(4, 2048),
        ),
    ]

    def __init__(
            self,
            input_shape: Optional[tuple[int, ...]],
            output_shape: Optional[tuple[int, ...]],
            learning_rate: float = 2e-4,
            n_neurons: int = 128,
            **kwargs,
    ):
        super().__init__(input_shape=input_shape, output_shape=output_shape, learning_rate=learning_rate, **kwargs)
        self.save_hyperparameters("learning_rate", "n_neurons")
        self.nn = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.LazyLinear(n_neurons), 
            torch.nn.ReLU(), 
            torch.nn.LazyLinear(self.output_size),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nn(x)
    
    @property
    def output_size(self):
        return int(np.prod(self.output_shape))

datamodule = DataModule.from_dataset_name("Digits2D", fold_id=0)
automl_pipeline = AutoMLPipeline(model_cls=LinearNN, datamodule=datamodule)
automl_pipeline.run()
lt_pipeline, metrics = automl_pipeline.run_best_pipeline()
print("⚡" * 20, "\nValidation Metrics:\n", metrics, "\n", "⚡" * 20)
test_metrics = lt_pipeline.run_test()
print("⚡" * 20, "\nTest Metrics:\n", test_metrics, "\n", "⚡" * 20)
```

## Language models (nanochat-style pipeline)

MatchCake-Opt can pretrain, fine-tune and evaluate a language model the way
[nanochat](https://github.com/karpathy/nanochat) does, with the training loop, data and evaluation mapped onto
PyTorch Lightning and driven by one YAML file per run. The pipeline is model-agnostic: you bring the model
(typically a fermionic one built with MatchCake); no classical GPT is shipped.

**Model contract.** `matchcake_opt.modules.LanguageModel` wraps a *backbone*: any causal `torch.nn.Module` whose
`forward` has two modes, chosen by whether `targets` is given:
`forward(ids (B, T), targets (B, T)) -> log p(targets) (B, T)` (training, validation, multiple-choice evaluation:
only the probability of the target token is computed, never the whole distribution) and
`forward(ids (B, T)) -> next token (B,)` sampled from the model (generation). From the command line it must also
accept a `vocab_size` constructor argument (filled in from the tokenizer). Optional hooks, used only if present:
`generate_step(ids, cache) -> (next_ids, cache)` (incremental decoding), `measure_last(targets=None)` (measure the
circuits of the last `forward` again, to score several answers of one prompt), `param_groups(**kwargs)` (optimizer
groups), `num_flops_per_token()` (throughput / MFU metrics). `matchcake_opt.modules.FermionicLM` is provided as a
reference backbone: a recurrent matchgate circuit whose token is the measured bit string of its token modes (the
vocabulary size must be a power of two).

**Stages.** Pretraining (val loss and bits-per-byte, samples) -> supervised fine-tuning on chat conversations ->
chat evaluation (ARC, MMLU, GSM8K with calculator tool calls, HumanEval on Linux):

```bash
matchcake-opt-llm fit --config runs/pretrain_example.yaml
matchcake-opt-llm fit --config runs/sft_example.yaml --model.init_args.init_from path/to/pretrain/last.ckpt
matchcake-opt-llm chat-eval --config runs/sft_example.yaml --ckpt_path path/to/sft/last.ckpt --tasks "ARC-Easy|GSM8K"
```

`validate` / `test --ckpt_path ...` evaluate a checkpoint, `fit --ckpt_path ...` resumes a run, any config value
can be overridden on the command line, and `--print_config` shows every option. From Python,
`matchcake_opt.tr_pipeline.llm_cli.run(["fit", "--config", ...])` runs the same command and returns its metrics.

**Config structure.** A run config has a top-level `tokenizer` block (instantiated once and linked into the data,
the model and the backbone's `vocab_size`), `data` (`PretrainDataModule` or `SFTDataModule`), `model` and
`trainer`. `optimizer` and `lr_scheduler` are constructor arguments of the model, so they go **under
`model.init_args`** (not top-level):

```yaml
tokenizer:
  class_path: matchcake_opt.tokenizers.JsonTokenizer
  init_args:
    path: runs/data/tokenizer.json
    bos_token: "<|bos|>"
    chat_template: {user_start: "<|user_start|>", user_end: "<|user_end|>", ...}   # all 8 markers, see runs/
data:
  class_path: matchcake_opt.datamodules.PretrainDataModule
  init_args: {train_source: ..., val_source: ..., seq_len: 256, device_batch_size: 32, total_batch_size_tokens: 65536}
model:
  class_path: matchcake_opt.modules.LanguageModel
  init_args:
    backbone: {class_path: matchcake_opt.modules.FermionicLM, init_args: {n_extra_modes: 2, n_layers: 4}}  # or yours
    optimizer: {class_path: torch.optim.AdamW, init_args: {lr: 1.0e-3, weight_decay: 0.0}}
    lr_scheduler:
      class_path: matchcake_opt.optim.WarmupWarmdownLR
      init_args: {warmup_steps: 40, warmdown_ratio: 0.65, final_lr_frac: 0.05}
trainer: {max_steps: 5000, val_check_interval: 2000, check_val_every_n_epoch: null, callbacks: [...]}
```

**Data and tokenizer.** Text comes from `matchcake_opt.datasets.text.TextDataset`, a thin wrapper around
`datasets.load_dataset`: `path` is a Hub dataset id or a builder (`parquet`, `json`, `text`) with local `data_files`,
so any dataset is selected in the config. The tokenizer (`JsonTokenizer`) is read from a `tokenizer.json` file of
the Hugging Face `tokenizers` library (e.g. one you trained), used as is: nothing is added to it. No special token
is fixed in the code: the BOS token (`bos_token`) and the 8 chat markers (`chat_template`, a `ChatTemplate`, needed
for SFT and chat evaluation) are named in the config and must be special tokens of the file.

**Example configs** in [`runs/`](runs): `pretrain_example.yaml` (ClimbMix shards streamed from the Hub, tokenizer of `runs/data/tokenizer.json`),
`sft_example.yaml` (nanochat's SmolTalk + MMLU + GSM8K mixture, chat evaluation every 200 steps) and
`chat_eval_example.yaml` (all `chat-eval` options); the datasets are downloaded on first use. `smoke_cpu.yaml` and
`sft_smoke_cpu.yaml` are tiny CPU runs (a few seconds, `FermionicLM`) on the local text in `runs/data/`. The configs
in `runs/` are examples to copy and edit freely: the tests use their own copies in `tests/llm_fixtures/`.

See [notebooks/llm_pipeline_tutorial.ipynb](notebooks/llm_pipeline_tutorial.ipynb) for a CPU walk-through of the
whole pipeline (tokenizer, plugging in a backbone, pretraining, sampling, SFT and chat evaluation).

## Notebooks

For more detailed examples see
- [notebooks/ligthning_pipeline_tutorial.ipynb](notebooks/ligthning_pipeline_tutorial.ipynb) for an introduction to the lightning pipeline.
- [notebooks/automl_pipeline_tutorial.ipynb](notebooks/automl_pipeline_tutorial.ipynb) for an introduction to the AutoML pipeline.
- [notebooks/llm_pipeline_tutorial.ipynb](notebooks/llm_pipeline_tutorial.ipynb) for an introduction to the language-model pipeline.


## References


## License
[Apache License 2.0](LICENSE)


## Acknowledgements


## Citation
```
@INPROCEEDINGS{10821385,
  author={Gince, Jérémie and Pagé, Jean-Michel and Armenta, Marco and Sarkar, Ayana and Kourtis, Stefanos},
  booktitle={2024 IEEE International Conference on Quantum Computing and Engineering (QCE)}, 
  title={Fermionic Machine Learning}, 
  year={2024},
  volume={01},
  number={},
  pages={1672-1678},
  keywords={Runtime;Quantum entanglement;Computational modeling;Benchmark testing;Rendering (computer graphics);Hardware;Kernel;Integrated circuit modeling;Quantum circuit;Standards;Quantum machine learning;quantum kernel methods;matchgate circuits;fermionic quantum computation;data classification},
  doi={10.1109/QCE60285.2024.00195}
}
```
