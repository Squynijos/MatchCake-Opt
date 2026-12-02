"""
Chat evaluation: per-task accuracy of a chat model on nanochat's benchmarks.

- **Categorical** tasks (ARC-Easy, ARC-Challenge, MMLU): for each answer letter of a question, the
  log-probability of that letter right after the prompt (``model.forward_train(ids, targets)`` with the letter as
  target of the last prompt position); the answer is the most probable letter. The first letter calls the model, the
  others use the backbone's ``measure_last`` hook when it has one (same circuits, measured again), else call it
  again.
- **Generative** tasks (GSM8K, HumanEval): completions are sampled with
  :meth:`~matchcake_opt.modules.LanguageModel.generate` (no KV cache unless the backbone has ``generate_step``),
  with the calculator tool (:class:`~matchcake_opt.generation.tools.CalculatorTool`) executing the model's
  ``<|python_start|>...<|python_end|>`` calls, then checked by the task (``Task.evaluate``). A problem passes if
  any of its ``num_samples`` completions passes (pass@k).

Prompts longer than ``max_prompt_tokens`` (usually the training ``seq_len``) are truncated **from the left** (the
end of the prompt, which the answer depends on, is kept); the number of truncated prompts is reported per task.

Under ``torch.distributed`` the problems are sharded across ranks (problem / batch ``i`` goes to rank
``i % world_size``) and the counts are summed with ``all_reduce``: every rank must call the evaluation.

Ported from ``scripts/chat_eval.py`` of nanochat (https://github.com/karpathy/nanochat).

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

Changes from the original: no ChatCORE aggregate, left truncation of long prompts with a count,
the task-name registry is extensible (:func:`register_eval_task`), results are :class:`TaskResult` objects
(accuracy, counts, timing) that can be saved as JSON (:func:`save_results`), generation uses
``LanguageModel.generate`` (with the tool hook) instead of nanochat's KV-cache ``Engine``, platform checks for code
execution, and the per-problem seed is ``seed + problem index`` (results do not depend on the number of ranks).
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from functools import partial
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.distributed as dist
from lightning.pytorch.utilities import rank_zero_info, rank_zero_warn

from ..generation.code_sandbox import check_platform, is_supported_platform
from ..generation.tools import CalculatorTool
from ..tasks.arc import ARC
from ..tasks.common import Task
from ..tasks.gsm8k import GSM8K
from ..tasks.humaneval import HumanEval
from ..tasks.mmlu import MMLU
from ..tokenizers.chat_template import Conversation, require_chat_template

TaskFactory = Callable[[], Task]
"""Builds an evaluation task (called once per evaluation, so loading stays lazy)."""

CHAT_EVAL_TASKS: Dict[str, TaskFactory] = {
    "ARC-Easy": partial(ARC, subset="ARC-Easy", split="test"),
    "ARC-Challenge": partial(ARC, subset="ARC-Challenge", split="test"),
    "MMLU": partial(MMLU, subset="all", split="test"),
    "GSM8K": partial(GSM8K, subset="main", split="test"),
    "HumanEval": HumanEval,
}
"""Task names accepted by ``--tasks`` (nanochat's names and splits). Extend with :func:`register_eval_task`."""

DEFAULT_TASKS = "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval"
"""All of nanochat's chat-eval tasks, in nanochat's order."""

TASK_SEPARATOR = "|"

TasksArg = Union[str, Sequence[str], Mapping[str, Task]]
"""Tasks to evaluate: ``"ARC-Easy|GSM8K"``, a list of registered names, or a mapping ``name -> Task``."""

ReduceFn = Callable[[List[int]], List[int]]
"""Sums integer counts over all ranks (``all_reduce``); identity on a single process."""


def register_eval_task(name: str, factory: TaskFactory, overwrite: bool = False) -> None:
    """
    Make a task available by name to :func:`run_chat_eval`, the ``chat-eval`` command and
    :class:`~matchcake_opt.lightning_callbacks.ChatEvalCallback`.

    :param name: Name used in ``--tasks`` (must not contain ``|``).
    :param factory: Zero-argument callable returning the task, e.g. ``functools.partial(ARC, "ARC-Easy", "validation")``.
    :param overwrite: Replace an existing entry instead of raising ``KeyError``.
    """
    if not name or TASK_SEPARATOR in name or name != name.strip():
        raise ValueError(f"Invalid task name {name!r}: non-empty, no surrounding spaces, no {TASK_SEPARATOR!r}.")
    if name in CHAT_EVAL_TASKS and not overwrite:
        raise KeyError(f"An evaluation task named {name!r} is already registered (pass overwrite=True).")
    CHAT_EVAL_TASKS[name] = factory


def parse_task_names(tasks: Union[str, Sequence[str]]) -> List[str]:
    """``"ARC-Easy|GSM8K"`` (or a list of names) -> ``["ARC-Easy", "GSM8K"]``, checked against the registry."""
    names = tasks.split(TASK_SEPARATOR) if isinstance(tasks, str) else list(tasks)
    names = [name.strip() for name in names if name.strip()]
    if not names:
        raise ValueError("No evaluation task given.")
    unknown = [name for name in names if name not in CHAT_EVAL_TASKS]
    if unknown:
        raise ValueError(f"Unknown evaluation task(s) {unknown}; available: {sorted(CHAT_EVAL_TASKS)}.")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Evaluation task(s) given more than once: {duplicates}.")
    return names


def build_eval_task(name: str) -> Task:
    """The registered task ``name`` (see :data:`CHAT_EVAL_TASKS`)."""
    if name not in CHAT_EVAL_TASKS:
        raise ValueError(f"Unknown evaluation task {name!r}; available: {sorted(CHAT_EVAL_TASKS)}.")
    return CHAT_EVAL_TASKS[name]()


def resolve_tasks(tasks: TasksArg) -> Dict[str, Task]:
    """Name -> task for any :data:`TasksArg`."""
    if isinstance(tasks, Mapping):
        if not tasks:
            raise ValueError("No evaluation task given.")
        return dict(tasks)
    return {name: build_eval_task(name) for name in parse_task_names(tasks)}


# ---------------------------------------------------------------------- results


@dataclass
class TaskResult:
    """Outcome of one task. Counts are over all ranks."""

    task: str
    eval_type: str
    accuracy: float
    num_passed: int
    num_problems: int
    num_truncated: int
    """Prompts truncated from the left to ``max_prompt_tokens``."""
    max_prompt_tokens: Optional[int] = None
    time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def accuracies(results: Mapping[str, TaskResult]) -> Dict[str, float]:
    """``{task: accuracy}``."""
    return {name: result.accuracy for name, result in results.items()}


def results_to_metrics(results: Mapping[str, TaskResult], prefix: str = "") -> Dict[str, float]:
    """
    Flat metrics: ``<prefix><task>_acc``, ``<prefix><task>_num_problems`` and ``<prefix><task>_num_truncated``
    for every task.
    """
    metrics: Dict[str, float] = {}
    for name, result in results.items():
        metrics[f"{prefix}{name}_acc"] = float(result.accuracy)
        metrics[f"{prefix}{name}_num_problems"] = int(result.num_problems)
        metrics[f"{prefix}{name}_num_truncated"] = int(result.num_truncated)
    return metrics


def save_results(results: Mapping[str, TaskResult], path: Union[str, os.PathLike], **metadata: Any) -> str:
    """
    Write the results as JSON: ``{**metadata, "accuracy": {task: acc}, "results": {task: TaskResult fields}}``.

    :return: The path written.
    """
    payload = {
        **metadata,
        "accuracy": accuracies(results),
        "results": {name: result.to_dict() for name, result in results.items()},
    }
    directory = os.path.dirname(os.fspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, default=str)
    return os.fspath(path)


# ---------------------------------------------------------------------- helpers


def get_dist_info() -> Tuple[int, int]:
    """``(rank, world_size)`` of ``torch.distributed`` if initialized, else ``(0, 1)``."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def make_all_reduce(device: torch.device) -> ReduceFn:
    """A :data:`ReduceFn` summing over ``torch.distributed`` ranks (identity when not initialized)."""

    def reduce(values: List[int]) -> List[int]:
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            return list(values)
        tensor = torch.tensor(values, dtype=torch.long, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return [int(v) for v in tensor.tolist()]

    return reduce


def model_device(model: torch.nn.Module) -> torch.device:
    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    for parameter in model.parameters():
        return parameter.device
    return torch.device("cpu")


def num_problems_to_run(task: Task, max_problems: Optional[int]) -> int:
    """``len(task)``, capped by ``max_problems`` (``None`` or negative: no cap; nanochat's ``-1``)."""
    total = len(task)
    if max_problems is None or max_problems < 0:
        return total
    return min(total, max_problems)


def render_prompt(
    tokenizer: Any, conversation: Conversation, max_prompt_tokens: Optional[int]
) -> Tuple[List[int], bool]:
    """
    Completion prompt (ends with ``<|assistant_start|>``) truncated from the left to ``max_prompt_tokens``.

    :return: ``(ids, truncated)``.
    """
    ids = tokenizer.render_for_completion(conversation)
    if max_prompt_tokens is not None and max_prompt_tokens > 0 and len(ids) > max_prompt_tokens:
        return ids[-max_prompt_tokens:], True
    return ids, False


def requires_code_execution(task: Task) -> bool:
    """Whether evaluating ``task`` runs generated code with the default (Linux-only) sandbox."""
    return isinstance(task, HumanEval) and task.executor is None


def letter_token_ids(tokenizer: Any, letters: Sequence[str], cache: Dict[str, int]) -> List[int]:
    """Token id of each answer letter; each letter must be exactly one token (as in nanochat)."""
    ids = []
    for letter in letters:
        if letter not in cache:
            encoded = tokenizer.encode(letter)
            if len(encoded) != 1:
                raise ValueError(f"Answer letter {letter!r} must be a single token, got ids {encoded}.")
            cache[letter] = encoded[0]
        ids.append(cache[letter])
    return ids


# ---------------------------------------------------------------------- evaluation loops


@torch.no_grad()
def run_categorical_eval(
    task: Task,
    model: torch.nn.Module,
    tokenizer: Any,
    batch_size: int = 8,
    max_problems: Optional[int] = None,
    max_prompt_tokens: Optional[int] = None,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[int, int, int]:
    """
    Categorical evaluation of this rank's share of the problems (batches ``rank, rank + world_size, ...``).

    Prompts of a batch are right-padded with BOS (the padded positions are after the answer position, so they do
    not influence it in a causal model). Candidate ``j`` of every question of the batch is scored at once: the
    target of the last prompt position is that letter (the other targets are BOS and not read). The first candidate
    calls ``model.forward_train(ids, targets)``; the next ones call the backbone's ``measure_last(targets)`` hook
    when it exists (the circuits of that call measured again), else ``model.forward_train(ids, targets)`` again.

    :return: Local ``(num_passed, num_problems, num_truncated)``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    device = model_device(model)
    bos = tokenizer.bos_token_id
    measure_last = getattr(getattr(model, "backbone", model), "measure_last", None)
    num_problems = num_problems_to_run(task, max_problems)
    num_batches = -(-num_problems // batch_size)
    cache: Dict[str, int] = {}
    num_passed = total = num_truncated = 0
    for batch_index in range(rank, num_batches, world_size):
        start, stop = batch_index * batch_size, min((batch_index + 1) * batch_size, num_problems)
        conversations = [task[i] for i in range(start, stop)]
        prompts = []
        for conversation in conversations:
            ids, truncated = render_prompt(tokenizer, conversation, max_prompt_tokens)
            prompts.append(ids)
            num_truncated += int(truncated)
        max_length = max(len(ids) for ids in prompts)
        inputs = torch.tensor(
            [ids + [bos] * (max_length - len(ids)) for ids in prompts], dtype=torch.long, device=device
        )
        rows = torch.arange(len(prompts), device=device)
        answer_positions = torch.tensor([len(ids) - 1 for ids in prompts], device=device)
        candidates = [letter_token_ids(tokenizer, conversation["letters"], cache) for conversation in conversations]
        num_candidates = max(len(c) for c in candidates)
        scores = torch.full((len(prompts), num_candidates), float("-inf"), device=device)
        for j in range(num_candidates):
            letter_ids = torch.tensor([c[j] if j < len(c) else bos for c in candidates], device=device)
            targets = torch.full_like(inputs, bos)
            targets[rows, answer_positions] = letter_ids
            if j > 0 and measure_last is not None:
                log_probs = measure_last(targets)
            else:
                log_probs = model.forward_train(inputs, targets)  # type: ignore[operator]
            has_candidate = torch.tensor([j < len(c) for c in candidates], device=device)
            scores[:, j] = torch.where(has_candidate, log_probs[rows, answer_positions].float(), scores[:, j])
        for row, conversation in enumerate(conversations):
            predicted = conversation["letters"][int(scores[row].argmax().item())]
            num_passed += int(task.evaluate(conversation, predicted))
            total += 1
    return num_passed, total, num_truncated


def run_generative_eval(
    task: Task,
    model: torch.nn.Module,
    tokenizer: Any,
    num_samples: int = 1,
    max_new_tokens: int = 512,
    seed: Optional[int] = 42,
    max_problems: Optional[int] = None,
    max_prompt_tokens: Optional[int] = None,
    use_tools: bool = True,
    use_cache: bool = True,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[int, int, int]:
    """
    Generative evaluation of this rank's share of the problems (problems ``rank, rank + world_size, ...``).

    Each prompt is completed ``num_samples`` times in one batch by ``model.generate`` until ``<|assistant_end|>``
    or BOS (excluded from the decoded completion) or ``max_new_tokens``. Without the backbone's ``generate_step``
    hook the context given to the backbone is cropped to the last ``max_prompt_tokens`` tokens (a sliding window
    for backbones with a fixed maximum length).

    :return: Local ``(num_passed, num_problems, num_truncated)``.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    generate = getattr(model, "generate", None)
    if not callable(generate):
        raise TypeError(f"Generative evaluation needs a model with a `generate` method, got {type(model).__name__}.")
    template = require_chat_template(tokenizer)
    stop_ids = [tokenizer.encode_special(template.assistant_end), tokenizer.bos_token_id]
    num_problems = num_problems_to_run(task, max_problems)
    max_context = max_prompt_tokens if max_prompt_tokens is not None and max_prompt_tokens > 0 else None
    num_passed = total = num_truncated = 0
    for index in range(rank, num_problems, world_size):
        conversation = task[index]
        prompt, truncated = render_prompt(tokenizer, conversation, max_prompt_tokens)
        num_truncated += int(truncated)
        tool = CalculatorTool(tokenizer) if use_tools else None
        out = generate(
            [prompt] * num_samples,
            max_new_tokens=max_new_tokens,
            seed=None if seed is None else seed + index,
            stop_token_ids=stop_ids,
            max_context=max_context,
            use_cache=use_cache,
            on_token=tool,
        )
        completions = []
        for row in out[:, len(prompt) :].tolist():
            for position, token in enumerate(row):
                if token in stop_ids:
                    row = row[:position]
                    break
            completions.append(tokenizer.decode(row))
        outcomes = [task.evaluate(conversation, completion) for completion in completions]
        num_passed += int(any(outcomes))
        total += 1
    return num_passed, total, num_truncated


def evaluate_task(
    name: str,
    task: Task,
    model: torch.nn.Module,
    tokenizer: Any,
    batch_size: int = 8,
    num_samples: int = 1,
    max_new_tokens: int = 512,
    seed: Optional[int] = 42,
    max_problems: Optional[int] = None,
    max_prompt_tokens: Optional[int] = None,
    use_tools: bool = True,
    use_cache: bool = True,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    reduce_fn: Optional[ReduceFn] = None,
) -> TaskResult:
    """
    Evaluate one task (categorical or generative from ``task.eval_type``) and sum the counts over the ranks.

    ``rank`` / ``world_size`` / ``reduce_fn`` default to ``torch.distributed`` (single process when it is not
    initialized); they can be given explicitly, e.g. to test the sharding.
    """
    default_rank, default_world_size = get_dist_info()
    rank = default_rank if rank is None else rank
    world_size = default_world_size if world_size is None else world_size
    reduce = make_all_reduce(model_device(model)) if reduce_fn is None else reduce_fn
    start = time.perf_counter()
    eval_type = task.eval_type
    if eval_type == "categorical":
        local = run_categorical_eval(
            task,
            model,
            tokenizer,
            batch_size=batch_size,
            max_problems=max_problems,
            max_prompt_tokens=max_prompt_tokens,
            rank=rank,
            world_size=world_size,
        )
    elif eval_type == "generative":
        local = run_generative_eval(
            task,
            model,
            tokenizer,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            seed=seed,
            max_problems=max_problems,
            max_prompt_tokens=max_prompt_tokens,
            use_tools=use_tools,
            use_cache=use_cache,
            rank=rank,
            world_size=world_size,
        )
    else:
        raise ValueError(f"Unsupported evaluation type {eval_type!r} of task {name!r}.")
    num_passed, num_problems, num_truncated = reduce(list(local))
    return TaskResult(
        task=name,
        eval_type=eval_type,
        accuracy=num_passed / num_problems if num_problems > 0 else 0.0,
        num_passed=num_passed,
        num_problems=num_problems,
        num_truncated=num_truncated,
        max_prompt_tokens=max_prompt_tokens if max_prompt_tokens is not None and max_prompt_tokens > 0 else None,
        time=time.perf_counter() - start,
    )


def run_chat_eval(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: TasksArg = DEFAULT_TASKS,
    batch_size: int = 8,
    num_samples: int = 1,
    max_new_tokens: int = 512,
    seed: Optional[int] = 42,
    max_problems: Optional[int] = None,
    max_generative_problems: Optional[int] = None,
    max_prompt_tokens: Optional[int] = None,
    use_tools: bool = True,
    use_cache: bool = True,
    skip_unsupported: bool = False,
    verbose: bool = True,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    reduce_fn: Optional[ReduceFn] = None,
) -> Dict[str, TaskResult]:
    """
    Evaluate a chat model on several tasks, one after the other (nanochat's ``chat_eval.py``).

    :param model: A :class:`~matchcake_opt.modules.LanguageModel` (``model.forward_train(ids, targets) -> log-probabilities``
        and ``generate``).
    :param tokenizer: Its tokenizer (chat template).
    :param tasks: ``"ARC-Easy|GSM8K"``, a list of registered names, or a mapping ``name -> Task``.
    :param batch_size: Problems per forward pass for categorical tasks.
    :param num_samples: Completions per problem for generative tasks (pass@``num_samples``).
    :param max_new_tokens: Maximum generated tokens per completion.
    :param seed: Base seed; problem ``i`` is sampled with ``seed + i``.
    :param max_problems: Evaluate only the first ``max_problems`` problems of every task (``None`` / negative: all).
    :param max_generative_problems: Same for generative tasks only (``None``: ``max_problems``).
    :param max_prompt_tokens: Left-truncate longer prompts and count them (usually the training ``seq_len``;
        ``None`` / ``<= 0``: no truncation). Also crops the generation context (see :func:`run_generative_eval`).
    :param use_tools: Run the calculator tool while sampling.
    :param use_cache: Use the backbone's ``generate_step`` hook when present.
    :param skip_unsupported: Skip (with a warning) tasks that need code execution on a platform without the
        sandbox (HumanEval off Linux) instead of raising
        :class:`~matchcake_opt.generation.code_sandbox.UnsupportedPlatformError`.
    :param verbose: Print one line per task (rank zero).
    :param rank: Rank of this process (default: ``torch.distributed``'s).
    :param world_size: Number of processes (default: ``torch.distributed``'s).
    :param reduce_fn: Sum of counts over the processes (default: ``torch.distributed.all_reduce``).
    :return: ``{task name: TaskResult}`` in the order of ``tasks`` (see :func:`accuracies`,
        :func:`results_to_metrics`, :func:`save_results`).
    """
    named_tasks = resolve_tasks(tasks)
    results: Dict[str, TaskResult] = {}
    was_training = model.training
    model.eval()
    try:
        for name, task in named_tasks.items():
            if requires_code_execution(task) and not is_supported_platform():
                if skip_unsupported:
                    rank_zero_warn(f"Skipping chat evaluation task {name!r}: code execution needs Linux.")
                    continue
                check_platform()
            limit = max_problems
            if task.eval_type == "generative" and max_generative_problems is not None:
                limit = max_generative_problems
            result = evaluate_task(
                name,
                task,
                model,
                tokenizer,
                batch_size=batch_size,
                num_samples=num_samples,
                max_new_tokens=max_new_tokens,
                seed=seed,
                max_problems=limit,
                max_prompt_tokens=max_prompt_tokens,
                use_tools=use_tools,
                use_cache=use_cache,
                rank=rank,
                world_size=world_size,
                reduce_fn=reduce_fn,
            )
            results[name] = result
            if verbose:
                rank_zero_info(
                    f"{name}: {100 * result.accuracy:.2f}% ({result.num_passed}/{result.num_problems}, "
                    f"{result.num_truncated} truncated prompts, {result.time:.1f}s)"
                )
    finally:
        model.train(was_training)
    return results
