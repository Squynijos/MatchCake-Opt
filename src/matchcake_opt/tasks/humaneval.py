"""
HumanEval Python coding benchmark (https://huggingface.co/datasets/openai/openai_humaneval). 164 problems: a
function signature and docstring to complete, checked by unit tests.

Ported from ``tasks/humaneval.py`` of nanochat (https://github.com/karpathy/nanochat), MIT License,
Copyright (c) 2025 Andrej Karpathy (full notice in :mod:`matchcake_opt.tasks.common`).

The completion is checked by **running** it with its tests. Running model-written code needs the sandboxed
executor of the chat-eval feature (PR 7, ``matchcake_opt.generation.code_sandbox.execute_code``, a port of nanochat's
``code_sandbox.py``). Until it exists, :meth:`HumanEval.evaluate` needs an explicit ``executor``.
"""

import importlib
import re
from typing import Any, Callable, Dict, Optional

from ..tokenizers.chat_template import Conversation
from .common import HubTask

CodeExecutor = Callable[[str], Any]
"""Runs a Python program and returns its outcome: an object with a ``success`` attribute (nanochat's
``ExecutionResult``) or a bool."""

DEFAULT_EXECUTOR_MODULE = "matchcake_opt.generation.code_sandbox"
"""Module expected to provide ``execute_code(program) -> ExecutionResult`` (added by PR 7)."""


def extract_imports(prompt: str) -> str:
    """The import statements at the beginning of a code block (stops at the first other non-comment line)."""
    imports = []
    for line in prompt.split("\n"):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)
        elif stripped and not stripped.startswith("#"):
            break
    return "\n".join(imports)


def extract_program(completion: str) -> str:
    """
    Python code of a completion: the first fenced block (```` ```python ```` or ```` ``` ````) if there is one,
    otherwise the whole completion (stripped).
    """
    matches = re.findall(r"```(?:python)?\s*\n(.*?)\n```", completion, re.DOTALL)
    if matches:
        return matches[0].strip()
    return completion.strip()


def default_executor() -> CodeExecutor:
    """``execute_code`` of :data:`DEFAULT_EXECUTOR_MODULE`, or ``NotImplementedError`` while it does not exist."""
    try:
        module = importlib.import_module(DEFAULT_EXECUTOR_MODULE)
    except ImportError as error:
        raise NotImplementedError(
            "HumanEval.evaluate runs the completion, which needs a sandboxed code executor: it is added by the "
            f"chat-eval feature ({DEFAULT_EXECUTOR_MODULE}.execute_code). Pass HumanEval(executor=...) meanwhile."
        ) from error
    executor: CodeExecutor = getattr(module, "execute_code")
    return executor


class HumanEval(HubTask):
    """
    HumanEval problems: the user message is the function prompt, the reference assistant message the full solution.

    Generative evaluation: :meth:`evaluate` builds a program (prompt imports + extracted completion + tests +
    ``check(entry_point)``, :meth:`build_program`) and runs it with ``executor``.

    :param executor: Callable running a program (see :data:`CodeExecutor`). ``None`` uses the sandboxed
        ``execute_code`` of the chat-eval feature (PR 7) once available.
    """

    hub_path = "openai/openai_humaneval"
    hub_name = "openai_humaneval"

    def __init__(
        self,
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        executor: Optional[CodeExecutor] = None,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(split="test", start=start, stop=stop, step=step, load_kwargs=load_kwargs)
        self.executor = executor

    @property
    def eval_type(self) -> str:
        return "generative"

    def get_example(self, index: int) -> Conversation:
        row = self.ds[index]
        prompt = row["prompt"]  # beginning of the program: imports, signature, docstring
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"{prompt}\n{row['canonical_solution']}"},
        ]
        return {"messages": messages, "entry_point": row["entry_point"], "test": row["test"]}

    @staticmethod
    def build_program(conversation: Conversation, completion: str) -> str:
        """The program run by :meth:`evaluate`: the completion with the prompt's imports, the tests and the check."""
        imports = extract_imports(conversation["messages"][0]["content"])
        return (
            imports
            + "\n\n"
            + extract_program(completion)
            + "\n\n"
            + conversation["test"]
            + "\n"
            + f"check({conversation['entry_point']})"
        )

    def evaluate(self, conversation: Conversation, completion: Any) -> bool:
        """Whether the completion passes the problem's tests (runs code: use a sandboxed ``executor``)."""
        executor = self.executor if self.executor is not None else default_executor()
        result = executor(self.build_program(conversation, completion))
        return bool(getattr(result, "success", result))
