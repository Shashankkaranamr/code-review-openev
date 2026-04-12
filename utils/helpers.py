"""Utility helpers for code execution, normalization, and similarity scoring."""

from __future__ import annotations

import ast
import io
import multiprocessing
import re
import sys
import textwrap
import traceback
from contextlib import redirect_stdout, redirect_stderr
from difflib import SequenceMatcher
from typing import Any, Dict, Optional, Tuple


def _execute_code(code: str, queue: multiprocessing.Queue) -> None:
    """Run code in a child process and return results via queue."""
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            restricted_globals: Dict[str, Any] = {"__builtins__": __builtins__}
            exec(compile(code, "<task>", "exec"), restricted_globals)  # noqa: S102
        queue.put((stdout_capture.getvalue(), stderr_capture.getvalue(), True))
    except Exception:
        queue.put(("", traceback.format_exc(), False))


def safe_exec(
    code: str,
    timeout: int = 2,
    timeout_concept: Optional[int] = None,
    globals_dict: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, bool]:
    """Execute *code* safely and return (stdout, stderr, success).

    Executes code in a separate process with a hard timeout to avoid hangs.
    ``timeout_concept`` is kept for backward compatibility with older callers.
    """
    _ = globals_dict  # Not used in sandboxed execution path.
    effective_timeout = timeout_concept if timeout_concept is not None else timeout
    queue: multiprocessing.Queue = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_execute_code, args=(code, queue))
    proc.start()
    proc.join(max(1, int(effective_timeout)))

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return ("", "Timeout: Code execution exceeded time limit.", False)

    if not queue.empty():
        return queue.get()

    return ("", "Unknown execution error.", False)


def normalize_code(code: str) -> str:
    """Normalize whitespace and strip comments for comparison."""
    code = textwrap.dedent(code).strip()
    # Remove single-line comments
    code = re.sub(r"#.*$", "", code, flags=re.MULTILINE)
    # Remove docstrings (simple heuristic)
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    code = re.sub(r"'''[\s\S]*?'''", "", code)
    # Collapse whitespace
    lines = [line.rstrip() for line in code.splitlines() if line.strip()]
    return "\n".join(lines)


def similarity_score(a: str, b: str) -> float:
    """Return a 0-1 similarity ratio between two strings."""
    return SequenceMatcher(None, a, b).ratio()


def is_valid_python(code: str) -> bool:
    """Return True if *code* parses as valid Python."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def count_lines(code: str) -> int:
    """Count non-empty, non-comment lines."""
    return len(
        [
            line
            for line in code.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    )


def extract_function_name(code: str) -> Optional[str]:
    """Extract the first function name from code."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                return node.name
    except SyntaxError:
        pass
    return None


def has_type_hints(code: str) -> bool:
    """Check whether function definitions include type annotations."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.returns is not None:
                    return True
                for arg in node.args.args:
                    if arg.annotation is not None:
                        return True
    except SyntaxError:
        pass
    return False


def complexity_heuristic(code: str) -> int:
    """Very simple cyclomatic-complexity-like heuristic."""
    keywords = ["if ", "elif ", "else:", "for ", "while ", "except ", "with "]
    score = 1  # base
    for line in code.splitlines():
        stripped = line.strip()
        for kw in keywords:
            if stripped.startswith(kw):
                score += 1
                break
    return score


# Hackathon / evaluator: per-task scores must lie strictly in (0, 1), not 0.0 or 1.0.
_VALIDATOR_TASK_SCORE_EPS = 1e-4


def normalize_validator_task_score(score: float) -> float:
    """Map a score in [0, 1] to (0, 1) for validators that reject exact endpoints."""
    s = float(score)
    lo = _VALIDATOR_TASK_SCORE_EPS
    hi = 1.0 - _VALIDATOR_TASK_SCORE_EPS
    if s <= 0.0:
        return lo
    if s >= 1.0:
        return hi
    return s
