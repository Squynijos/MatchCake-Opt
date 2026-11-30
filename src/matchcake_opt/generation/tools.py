"""
Tool use during generation: nanochat's calculator.

A chat model fine-tuned on GSM8K learns to write calculator calls inside its answer::

    ... she earned <|python_start|>0.2*50<|python_end|><|output_start|>10.0<|output_end|> dollars ...

The model writes the expression between ``<|python_start|>`` and ``<|python_end|>``; the result (between
``<|output_start|>`` and ``<|output_end|>``) is **not** sampled but computed and forced into the sequence.
:class:`CalculatorTool` is that state machine, plugged into :meth:`~matchcake_opt.modules.LanguageModel.generate`
through its ``on_token`` hook.

Ported from ``use_calculator`` and the tool-use logic of ``Engine.generate`` in nanochat's ``nanochat/engine.py``
(https://github.com/karpathy/nanochat).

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

Changes from the original: the expression is evaluated by walking its syntax tree (:func:`safe_eval`, a whitelist
of numbers, ``+ - * / //``, unary signs, parentheses and ``"...".count("...")``) instead of ``eval`` with a
character whitelist and a ``SIGALRM`` timeout (Unix only). Without loops, calls or ``**`` an expression cannot
run for long, so no timeout is needed and it works on every platform. The accepted inputs are those of nanochat.
"""

import ast
import operator
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ..tokenizers.chat_template import DEFAULT_CHAT_TEMPLATE

Number = Union[int, float]

MAX_EXPRESSION_LENGTH = 1000
"""Longer expressions are rejected (defensive bound; GSM8K expressions are a few dozen characters)."""

MATH_CHARS = frozenset("0123456789*+-/.() ")
"""Characters of a pure math expression (nanochat's whitelist)."""

STRING_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ ")
"""Characters of a string expression such as ``'strawberry'.count('r')`` (nanochat's whitelist)."""

DANGEROUS_PATTERNS = (
    "__",
    "import",
    "exec",
    "eval",
    "compile",
    "open",
    "file",
    "input",
    "raw_input",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
)
"""Substrings that make nanochat reject a string expression (kept for identical accept / reject behaviour)."""

_BINARY_OPERATORS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPERATORS: Dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class UnsafeExpression(ValueError):
    """The expression uses something outside the calculator's whitelist."""


def safe_eval(expression: str, allow_count: bool = False) -> Union[Number, int]:
    """
    Evaluate an arithmetic expression without ``eval``.

    Accepted: int / float literals, ``+ - * / //``, unary ``+`` / ``-``, parentheses and, with ``allow_count``,
    ``<string literal>.count(<string literal>)``. Everything else (names, other calls, attributes, ``**``, ``%``,
    comparisons, ...) raises :class:`UnsafeExpression`; arithmetic errors (division by zero, ...) propagate.
    """
    tree = ast.parse(expression.strip(), mode="eval")

    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
                raise UnsafeExpression(f"Unsupported constant {node.value!r}.")
            if isinstance(node.value, str) and not allow_count:
                raise UnsafeExpression("Strings are only allowed in .count() expressions.")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(left, str) or isinstance(right, str):
                raise UnsafeExpression("No arithmetic on strings.")
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            operand = visit(node.operand)
            if isinstance(operand, str):
                raise UnsafeExpression("No arithmetic on strings.")
            return _UNARY_OPERATORS[type(node.op)](operand)
        if (
            allow_count
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "count"
            and not node.keywords
            and len(node.args) == 1
        ):
            target, argument = visit(node.func.value), visit(node.args[0])
            if not isinstance(target, str) or not isinstance(argument, str):
                raise UnsafeExpression(".count() is only allowed on string literals.")
            return target.count(argument)
        raise UnsafeExpression(f"Unsupported syntax: {type(node).__name__}.")

    result = visit(tree)
    if isinstance(result, str):
        raise UnsafeExpression("The result must be a number.")
    return result


def use_calculator(expression: str) -> Optional[Number]:
    """
    The calculator tool: evaluate the expression written by the model, or ``None`` if it is invalid.

    Same accepted inputs as nanochat's ``use_calculator``: commas are removed (``1,000`` -> ``1000``), then either
    a pure math expression (digits, ``+ - * / . ( )`` and spaces, but no ``**``) or a string expression using
    ``.count()`` (e.g. ``'strawberry'.count('r')``). Invalid or failing expressions give ``None`` (the model
    then gets no tool output, as in nanochat).
    """
    expression = expression.replace(",", "")
    if not expression.strip() or len(expression) > MAX_EXPRESSION_LENGTH:
        return None
    if all(char in MATH_CHARS for char in expression):
        if "**" in expression:
            return None
        allow_count = False
    else:
        if not all(char in STRING_CHARS for char in expression):
            return None
        lowered = expression.lower()
        if any(pattern in lowered for pattern in DANGEROUS_PATTERNS) or ".count(" not in expression:
            return None
        allow_count = True
    try:
        return safe_eval(expression, allow_count=allow_count)
    except (SyntaxError, ValueError, TypeError, ArithmeticError, RecursionError, MemoryError):
        return None


class _RowState:
    def __init__(self) -> None:
        self.in_python_block = False
        self.expression_tokens: List[int] = []


class CalculatorTool:
    """
    Tool-use state machine of nanochat's engine, as an ``on_token`` hook of
    :meth:`~matchcake_opt.modules.LanguageModel.generate` (one state per generated row).

    - ``<|python_start|>`` opens an expression; the following tokens are collected;
    - ``<|python_end|>`` closes it: the expression is decoded and evaluated with ``calculator``; if the result is
      not ``None``, ``<|output_start|> str(result) <|output_end|>`` is returned, and ``generate`` forces these
      tokens next instead of sampling them.

    Create one instance per ``generate`` call (or call :meth:`reset`).

    :param tokenizer: Tokenizer of the model (chat special tokens, ``encode`` / ``decode``).
    :param calculator: Function evaluating an expression, :func:`use_calculator` by default.
    """

    def __init__(self, tokenizer: Any, calculator: Callable[[str], Optional[Any]] = use_calculator):
        self.tokenizer = tokenizer
        self.calculator = calculator
        template = getattr(tokenizer, "chat_template", DEFAULT_CHAT_TEMPLATE)
        self.python_start = tokenizer.encode_special(template.python_start)
        self.python_end = tokenizer.encode_special(template.python_end)
        self.output_start = tokenizer.encode_special(template.output_start)
        self.output_end = tokenizer.encode_special(template.output_end)
        self._rows: Dict[int, _RowState] = {}
        self.calls: List[Dict[str, Any]] = []
        """Every tool call: ``{"row", "expression", "result"}`` (for inspection and tests)."""

    def reset(self) -> None:
        self._rows.clear()
        self.calls.clear()

    def __call__(self, row: int, token: int) -> Sequence[int]:
        state = self._rows.setdefault(row, _RowState())
        if token == self.python_start:
            state.in_python_block = True
            state.expression_tokens = []
        elif token == self.python_end and state.in_python_block:
            state.in_python_block = False
            tokens, state.expression_tokens = state.expression_tokens, []
            if tokens:
                expression = self.tokenizer.decode(tokens)
                result = self.calculator(expression)
                self.calls.append({"row": row, "expression": expression, "result": result})
                if result is not None:
                    return [self.output_start, *self.tokenizer.encode(str(result)), self.output_end]
        elif state.in_python_block:
            state.expression_tokens.append(token)
        return []
