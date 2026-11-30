"""
Sandboxed execution of Python code written by a language model (HumanEval evaluation).

Inspired by OpenAI's HumanEval code
(https://github.com/openai/human-eval/blob/master/human_eval/execution.py), ported from ``nanochat/execution.py``
(https://github.com/karpathy/nanochat).

The code runs in a fresh Python subprocess. What is covered:

- each execution runs in its own process, killed by the parent on timeout;
- a fresh interpreter (no access to the parent's memory) with a scrubbed environment (``PATH`` only);
- memory limits through ``resource.setrlimit`` (256 MB by default);
- stdout and stderr are captured, stdin is closed;
- the code runs in a temporary directory deleted afterwards;
- destructive functions are disabled (e.g. ``os.system``, ``os.kill``, ``shutil.rmtree``, ``subprocess.Popen``).

What is **not** covered:

- this is not a security sandbox: Python's dynamic features (``ctypes``, re-importing modules, ...) can bypass the
  restrictions;
- network access is not blocked;
- no kernel-level isolation (no seccomp, containers or virtual machines).

It protects against accidental damage by generated code, not against adversarial code. Run untrusted models in a
container or a VM.

**Linux only** (decision of the pipeline plan): the guard relies on ``resource`` limits and POSIX paths. On other
platforms :func:`execute_code` raises :class:`UnsupportedPlatformError` instead of running code without limits.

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

Changes from the original: Linux only (:class:`UnsupportedPlatformError` elsewhere, nanochat skips the limits on
macOS), argument validation; the guard and the subprocess call are unchanged.
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

DEFAULT_TIMEOUT = 5.0
"""Seconds before the subprocess is killed (nanochat's default)."""

DEFAULT_MAXIMUM_MEMORY_BYTES = 256 * 1024 * 1024
"""Address-space / data / stack limit of the subprocess (nanochat's default, 256 MB)."""


class UnsupportedPlatformError(RuntimeError):
    """Sandboxed code execution is only supported on Linux."""


def is_supported_platform(platform: Optional[str] = None) -> bool:
    """Whether :func:`execute_code` can run on ``platform`` (default: ``sys.platform``): Linux only."""
    return (sys.platform if platform is None else platform).startswith("linux")


def check_platform() -> None:
    """Raise :class:`UnsupportedPlatformError` if code execution is not supported here."""
    if not is_supported_platform():
        raise UnsupportedPlatformError(
            "Sandboxed code execution (HumanEval) is only supported on Linux (it relies on `resource` limits); "
            f"this platform is {sys.platform!r}. Run the HumanEval evaluation on Linux (e.g. WSL or a container), "
            "or pass HumanEval(executor=...) with your own sandbox."
        )


@dataclass
class ExecutionResult:
    """Result of executing Python code in the sandbox."""

    success: bool
    stdout: str
    stderr: str
    error: Optional[str] = None
    timeout: bool = False
    memory_exceeded: bool = False


# The guard runs in the subprocess before the untrusted code. It applies the resource limits and disables
# destructive functions to protect against accidents (a fork bomb, deleting files, killing other processes, ...).
# It is trivially bypassable by adversarial code, see the module docstring.
GUARD = r"""
import faulthandler, builtins, os, shutil, subprocess, sys
maximum_memory_bytes = {maximum_memory_bytes}
if maximum_memory_bytes is not None:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
faulthandler.disable()
builtins.exit = None
builtins.quit = None
builtins.help = None
os.environ["OMP_NUM_THREADS"] = "1"
for name in ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir",
             "setuid", "fork", "forkpty", "killpg", "rename", "renames", "truncate",
             "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot",
             "lchflags", "lchmod", "lchown", "getcwd", "chdir"):
    setattr(os, name, None)
for name in ("rmtree", "move", "chown"):
    setattr(shutil, name, None)
subprocess.Popen = None
for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
    sys.modules[name] = None
"""


def build_sandboxed_program(code: str, maximum_memory_bytes: Optional[int] = DEFAULT_MAXIMUM_MEMORY_BYTES) -> str:
    """The script given to the subprocess: the guard, then ``code`` executed with fresh globals."""
    guard = GUARD.format(maximum_memory_bytes=maximum_memory_bytes)
    return guard + f"\nexec(compile({code!r}, '<llm>', 'exec'), {{'__name__': '__main__'}})\n"


def execute_code(
    code: str,
    timeout: float = DEFAULT_TIMEOUT,
    maximum_memory_bytes: Optional[int] = DEFAULT_MAXIMUM_MEMORY_BYTES,
) -> ExecutionResult:
    """
    Execute Python code in a sandboxed subprocess (see the module docstring for what is and is not protected).

    :param code: Python source to execute.
    :param timeout: Seconds before the process is killed (``ExecutionResult.timeout`` is then ``True``).
    :param maximum_memory_bytes: Memory limit of the process, ``None`` to disable it.
    :return: An :class:`ExecutionResult`; ``success`` is ``True`` when the process exits with code 0.
    :raises UnsupportedPlatformError: when not on Linux.

    >>> execute_code("print('hello world')").stdout  # doctest: +SKIP
    'hello world\\n'
    """
    check_platform()
    if timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout}.")
    if maximum_memory_bytes is not None and maximum_memory_bytes <= 0:
        raise ValueError(f"maximum_memory_bytes must be > 0 or None, got {maximum_memory_bytes}.")
    program = build_sandboxed_program(code, maximum_memory_bytes)

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            process = subprocess.run(
                [sys.executable, "-c", program],
                cwd=tmpdir,  # writes land in the temporary directory, deleted afterwards
                env={"PATH": "/usr/bin:/bin"},  # scrubbed environment
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            # subprocess.run kills the child process on timeout
            return ExecutionResult(
                success=False, stdout="", stderr="", error="Execution timed out (process killed)", timeout=True
            )

    success = process.returncode == 0
    stderr = process.stderr
    # the last line of the traceback names the exception, e.g. "TypeError: ..."
    error = None if success else (stderr.strip().splitlines() or ["Execution failed"])[-1]
    return ExecutionResult(
        success=success,
        stdout=process.stdout,
        stderr=stderr,
        error=error,
        memory_exceeded="MemoryError" in stderr,
    )
