"""
Text generation helpers for the language-model pipeline: the calculator tool used while sampling chat answers,
and the sandbox that runs generated code (HumanEval). Next tokens are sampled by the backbone itself.
"""

from .code_sandbox import (
    ExecutionResult,
    UnsupportedPlatformError,
    execute_code,
    is_supported_platform,
)
from .tools import CalculatorTool, safe_eval, use_calculator

__all__ = [
    "CalculatorTool",
    "ExecutionResult",
    "UnsupportedPlatformError",
    "execute_code",
    "is_supported_platform",
    "safe_eval",
    "use_calculator",
]
