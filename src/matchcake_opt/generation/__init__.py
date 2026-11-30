"""
Text generation helpers for the language-model pipeline: next-token sampling, the calculator tool used while
sampling chat answers, and the sandbox that runs generated code (HumanEval).
"""

from .code_sandbox import (
    ExecutionResult,
    UnsupportedPlatformError,
    execute_code,
    is_supported_platform,
)
from .sampling import sample_next_token
from .tools import CalculatorTool, safe_eval, use_calculator

__all__ = [
    "CalculatorTool",
    "ExecutionResult",
    "UnsupportedPlatformError",
    "execute_code",
    "is_supported_platform",
    "safe_eval",
    "sample_next_token",
    "use_calculator",
]
