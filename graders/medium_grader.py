"""Grader for Medium-level tasks: fix the bug and pass test cases."""

from __future__ import annotations

from typing import Any, List

from graders.base import BaseGrader
from models.schemas import Action, EnvironmentState, Reward, TestCase
from utils.helpers import (
    is_valid_python,
    normalize_code,
    normalize_validator_task_score,
    safe_exec,
    similarity_score,
)


class MediumGrader(BaseGrader):
    """Deterministic grader for medium tasks.

    Scoring rubric (dense per-step):
    - ``analyze``       → 0.10 for relevant analysis
    - ``identify_bug``  → 0.15 for correct identification
    - ``fix``           → up to 0.80 based on test-case pass rate
    - ``final_answer``  → 0.25 scaled by test results
    - Other actions     → small penalty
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
        elif action.action_type == "final_answer":
            return self._grade_final_answer(action, state)
        else:
            return self._redundant_penalty(
                f"Action '{action.action_type}' is unexpected for medium tasks."
            )

    # ── per-action ──────────────────────────────────────────────────────

    def _grade_analyze(self, action: Action, state: EnvironmentState) -> Reward:
        if state.analysis_done:
            return self._redundant_penalty("Analysis already done.")
        state.analysis_done = True
        reasoning_lower = action.reasoning.lower()
        task = state.task
        relevance = 0.0
        if task.bug_type and task.bug_type.lower() in reasoning_lower:
            relevance += 0.5
        if task.bug_location and any(
            w in reasoning_lower for w in task.bug_location.lower().split()
        ):
            relevance += 0.5
        score = 0.05 + 0.05 * relevance
        return Reward(score=round(score, 4), feedback="Analysis recorded.")

    def _grade_identify(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        score = 0.0
        payload = action.payload
        bug_type = str(payload.get("bug_type", "")).lower()
        if task.bug_type and task.bug_type.lower() in bug_type:
            score += 0.10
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
            return Reward(score=0.05, feedback="Fixed code has syntax errors.")

        # Run test cases
        if task.test_cases:
            pass_rate = self._run_tests(fixed_code, task.test_cases, task)
        else:
            # Fall back to similarity with correct fix
            if task.correct_fix:
                sim = similarity_score(
                    normalize_code(fixed_code), normalize_code(task.correct_fix)
                )
                pass_rate = sim
            else:
                pass_rate = 0.5 if is_valid_python(fixed_code) else 0.0

        score = 0.80 * pass_rate
        state.fixes_applied.append(fixed_code)

        if pass_rate >= 1.0:
            feedback = "All test cases passed!"
        elif pass_rate > 0.0:
            feedback = f"Partial test pass: {pass_rate:.0%} of tests passed."
        else:
            feedback = "No test cases passed."

        return Reward(score=round(score, 4), feedback=feedback)

    def _grade_final_answer(self, action: Action, state: EnvironmentState) -> Reward:
        score = 0.0
        feedback_parts: list[str] = []

        if state.fixes_applied:
            score += 0.15
            feedback_parts.append("Fix was attempted before final answer.")

        if len(action.reasoning) > 30:
            score += 0.10
            feedback_parts.append("Explanation provided.")

        return Reward(
            score=round(score, 4),
            feedback=" ".join(feedback_parts) if feedback_parts else "Final answer recorded.",
        )

    # ── test runner ─────────────────────────────────────────────────────

    def _run_tests(
        self,
        code: str,
        test_cases: List[TestCase],
        task: Any,
    ) -> float:
        """Run test cases against the fixed code and return pass rate."""
        if not test_cases:
            return 0.0

        passed = 0
        for tc in test_cases:
            try:
                test_code = _build_test_code(code, tc.input)
                stdout, stderr, success = safe_exec(test_code)
                if success:
                    actual = stdout.strip()
                    expected = tc.expected_output.strip()
                    if actual == expected:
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
    import ast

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
    """Build executable test code, handling both function calls and class-based expressions."""
    if ";" in test_input or ("=" in test_input and "==" not in test_input):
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
