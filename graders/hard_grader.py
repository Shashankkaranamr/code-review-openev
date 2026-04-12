"""Grader for Hard-level tasks: correctness + performance + code quality."""

from __future__ import annotations

import ast
from typing import Any, List

from graders.base import BaseGrader
from models.schemas import Action, EnvironmentState, Reward, TestCase
from utils.helpers import (
    complexity_heuristic,
    count_lines,
    has_type_hints,
    is_valid_python,
    normalize_code,
    normalize_validator_task_score,
    safe_exec,
    similarity_score,
)


class HardGrader(BaseGrader):
    """Deterministic grader for hard tasks.

    Scoring rubric (dense per-step):
    - ``analyze``       → 0.05 for analysis
    - ``identify_bug``  → 0.10 for correct identification
    - ``fix``           → 0.25 based on test pass rate
    - ``refactor``      → 0.35 based on quality heuristics
    - ``final_answer``  → 0.25 for explanation quality
    """

    def grade_step(self, action: Action, state: EnvironmentState) -> Reward:
        if self._check_loop(state, action):
            return self._loop_penalty()

        if action.action_type == "analyze":
            return self._grade_analyze(action, state)
        elif action.action_type == "identify_bug":
            return self._grade_identify(action, state)
        elif action.action_type == "fix":
            return self._grade_fix(action, state)
        elif action.action_type == "refactor":
            return self._grade_refactor(action, state)
        elif action.action_type == "final_answer":
            return self._grade_final_answer(action, state)
        else:
            return self._redundant_penalty("Unexpected action type.")

    # ── per-action ──────────────────────────────────────────────────────

    def _grade_analyze(self, action: Action, state: EnvironmentState) -> Reward:
        if state.analysis_done:
            return self._redundant_penalty("Analysis already done.")
        state.analysis_done = True
        score = 0.05
        return Reward(score=score, feedback="Analysis step recorded.")

    def _grade_identify(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        score = 0.0
        bug_type = str(action.payload.get("bug_type", "")).lower()
        if task.bug_type and task.bug_type.lower() in bug_type:
            score += 0.05
        if len(action.reasoning) > 20:
            score += 0.05
        state.bugs_identified.append(bug_type)
        return Reward(score=round(score, 4), feedback="Bug identification recorded.")

    def _grade_fix(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        fixed_code = str(action.payload.get("fixed_code", ""))

        if not fixed_code.strip():
            return Reward(score=0.0, feedback="No fixed code provided.")

        if not is_valid_python(fixed_code):
            return Reward(score=0.02, feedback="Fixed code has syntax errors.")

        # Run test cases
        if task.test_cases:
            pass_rate = self._run_tests(fixed_code, task.test_cases)
        else:
            if task.correct_fix:
                sim = similarity_score(
                    normalize_code(fixed_code), normalize_code(task.correct_fix)
                )
                pass_rate = sim
            else:
                pass_rate = 0.5

        score = 0.25 * pass_rate
        state.fixes_applied.append(fixed_code)
        feedback = f"Fix test pass rate: {pass_rate:.0%}."
        return Reward(score=round(score, 4), feedback=feedback)

    def _grade_refactor(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        refactored = str(action.payload.get("refactored_code", ""))

        if not refactored.strip():
            return Reward(score=0.0, feedback="No refactored code provided.")

        if not is_valid_python(refactored):
            return Reward(score=0.02, feedback="Refactored code has syntax errors.")

        if state.refactor_done:
            return self._redundant_penalty("Refactoring already done.")

        score = 0.0
        feedback_parts: list[str] = []

        # 1. Correctness: run tests on refactored code
        if task.test_cases:
            pass_rate = self._run_tests(refactored, task.test_cases)
            score += 0.10 * pass_rate
            feedback_parts.append(f"Correctness: {pass_rate:.0%}.")
        else:
            score += 0.05
            feedback_parts.append("No test cases; partial credit.")

        # 2. Type hints
        if has_type_hints(refactored):
            score += 0.05
            feedback_parts.append("Type hints present.")
        else:
            feedback_parts.append("Missing type hints.")

        # 3. Code quality: compare complexity
        original_complexity = complexity_heuristic(task.code_snippet)
        refactored_complexity = complexity_heuristic(refactored)
        if refactored_complexity <= original_complexity:
            score += 0.05
            feedback_parts.append("Complexity maintained or reduced.")

        # 4. Similarity to optimal solution
        if task.optimal_solution:
            sim = similarity_score(
                normalize_code(refactored), normalize_code(task.optimal_solution)
            )
            opt_score = 0.10 * sim
            score += opt_score
            feedback_parts.append(f"Similarity to optimal: {sim:.0%}.")
        else:
            score += 0.05

        # 5. Docstring / explanation in payload
        explanation = str(action.payload.get("explanation", ""))
        if len(explanation) > 50:
            score += 0.05
            feedback_parts.append("Explanation provided.")

        state.refactor_done = True
        return Reward(score=round(min(score, 0.35), 4), feedback=" ".join(feedback_parts))

    def _grade_final_answer(self, action: Action, state: EnvironmentState) -> Reward:
        score = 0.0
        feedback_parts: list[str] = []

        if state.fixes_applied:
            score += 0.05
            feedback_parts.append("Fix was attempted.")
        if state.refactor_done:
            score += 0.05
            feedback_parts.append("Refactoring was done.")
        if len(action.reasoning) > 50:
            score += 0.10
            feedback_parts.append("Detailed explanation provided.")
        elif len(action.reasoning) > 20:
            score += 0.05
            feedback_parts.append("Brief explanation provided.")

        return Reward(
            score=round(min(score, 0.25), 4),
            feedback=" ".join(feedback_parts) if feedback_parts else "Final answer recorded.",
        )

    # ── test runner ─────────────────────────────────────────────────────

    def _run_tests(self, code: str, test_cases: List[TestCase]) -> float:
        if not test_cases:
            return 0.0
        passed = 0
        for tc in test_cases:
            try:
                test_code = _build_test_code(code, tc.input)
                stdout, stderr, success = safe_exec(test_code)
                if success and stdout.strip() == tc.expected_output.strip():
                    passed += 1
            except Exception:
                continue
        return passed / len(test_cases)

    # ── final ───────────────────────────────────────────────────────────

    def grade_final(self, state: EnvironmentState) -> float:
        if not state.action_history:
            return normalize_validator_task_score(0.0)
        total = sum(h.get("reward", 0.0) for h in state.action_history)
        return normalize_validator_task_score(round(min(total, 1.0), 4))


def _extract_func(code: str) -> str:
    """Extract the first function/class name for test invocation."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                return node.name
            if isinstance(node, ast.ClassDef):
                return node.name
    except SyntaxError:
        pass
    return "solution"


def _build_test_code(code: str, test_input: str) -> str:
    """Build executable test code, handling both function calls and class-based expressions.

    If the test input contains semicolons or '=' (class-based invocations like
    ``cache=LRUCache(2); cache.put(1,1); cache.get(1)``), we split them into
    statements and wrap the last expression in ``print(repr(...))``.
    Otherwise we call ``func_name(test_input)`` in the standard way.
    """
    if ";" in test_input or ("=" in test_input and "==" not in test_input):
        # Class-based test: split on semicolons
        parts = [p.strip() for p in test_input.split(";") if p.strip()]
        setup_lines = parts[:-1]
        final_expr = parts[-1]
        lines = [code, ""]
        lines.extend(setup_lines)
        lines.append(f"_result = {final_expr}")
        lines.append("print(repr(_result))")
        return "\n".join(lines)
    else:
        func_name = _extract_func(code)
        return f"{code}\n\n_result = {func_name}({test_input})\nprint(repr(_result))"
