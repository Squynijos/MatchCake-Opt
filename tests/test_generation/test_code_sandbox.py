"""Sandboxed code execution: Linux only. The execution tests are skipped elsewhere (e.g. on Windows dev machines)."""

import sys

import pytest

from matchcake_opt.generation import code_sandbox
from matchcake_opt.generation.code_sandbox import (
    ExecutionResult,
    UnsupportedPlatformError,
    build_sandboxed_program,
    execute_code,
    is_supported_platform,
)
from matchcake_opt.tasks import HumanEval

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the sandbox runs on Linux only")


@pytest.mark.parametrize(
    "platform, supported", [("linux", True), ("win32", False), ("darwin", False), ("cygwin", False)]
)
def test_is_supported_platform(platform, supported):
    assert is_supported_platform(platform) is supported


def test_raises_off_linux(monkeypatch):
    monkeypatch.setattr(code_sandbox, "is_supported_platform", lambda platform=None: False)
    with pytest.raises(UnsupportedPlatformError, match="only supported on Linux"):
        execute_code("print(1)")


def test_program_runs_the_guard_first():
    program = build_sandboxed_program("print('hi')", maximum_memory_bytes=1024)
    assert program.index("resource.setrlimit") < program.index("exec(compile(")
    assert "maximum_memory_bytes = 1024" in program
    assert repr("print('hi')") in program
    assert "maximum_memory_bytes = None" in build_sandboxed_program("x", maximum_memory_bytes=None)


def test_humaneval_default_executor_is_the_sandbox():
    from matchcake_opt.tasks.humaneval import default_executor

    assert default_executor() is execute_code


@linux_only
class TestExecuteCode:
    def test_success(self):
        result = execute_code("print('hello world')")
        assert result == ExecutionResult(success=True, stdout="hello world\n", stderr="")

    def test_exception(self):
        result = execute_code("raise ValueError('boom')")
        assert not result.success
        assert result.error == "ValueError: boom"

    def test_timeout(self):
        result = execute_code("while True:\n    pass", timeout=0.5)
        assert result.timeout and not result.success

    def test_memory_limit(self):
        result = execute_code("x = bytearray(512 * 1024 * 1024)", maximum_memory_bytes=128 * 1024 * 1024)
        assert not result.success and result.memory_exceeded

    def test_destructive_functions_are_disabled(self, tmp_path):
        target = tmp_path / "keep.txt"
        target.write_text("x")
        result = execute_code(f"import os\nos.remove({str(target)!r})")
        assert not result.success
        assert target.exists()

    def test_humaneval_evaluate(self):
        conversation = {
            "messages": [{"role": "user", "content": "def f(x):\n"}, {"role": "assistant", "content": ""}],
            "entry_point": "f",
            "test": "def check(candidate):\n    assert candidate(1) == 2\n",
        }
        task = HumanEval()
        assert task.evaluate(conversation, "```python\ndef f(x):\n    return x + 1\n```")
        assert not task.evaluate(conversation, "def f(x):\n    return x")


def test_invalid_arguments(monkeypatch):
    monkeypatch.setattr(code_sandbox, "is_supported_platform", lambda platform=None: True)
    with pytest.raises(ValueError):
        execute_code("pass", timeout=0)
    with pytest.raises(ValueError):
        execute_code("pass", maximum_memory_bytes=0)
