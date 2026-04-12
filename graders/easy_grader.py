"""Grader for Easy-level tasks: identify bug location + type."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from graders.base import BaseGrader
from models.schemas import Action, EnvironmentState, Reward
from utils.helpers import normalize_validator_task_score


class EasyGrader(BaseGrader):
    """Deterministic grader for easy tasks.

    Scoring rubric (per-step dense rewards):
    - ``analyze``       → 0.15 if reasoning mentions the bug area
    - ``identify_bug``  → up to 0.80 (bug_type match + location match + reasoning)
    - ``final_answer``  → 0.35 scaled by accumulated evidence
    - Other actions     → small penalty (wrong action for difficulty)
    """

    def grade_step(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task

        # Loop guard
        if self._check_loop(state, action):
            return self._loop_penalty()

        if action.action_type == "analyze":
            return self._grade_analyze(action, state)
        elif action.action_type == "identify_bug":
            return self._grade_identify(action, state)
        elif action.action_type == "final_answer":
            return self._grade_final_answer(action, state)
        else:
            return self._redundant_penalty(
                f"Action '{action.action_type}' is not expected for easy tasks."
            )

    # ── per-action grading ──────────────────────────────────────────────

    def _grade_analyze(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        if state.analysis_done:
            return self._redundant_penalty("Analysis already performed.")

        reasoning_lower = action.reasoning.lower()
        # Check if the reasoning touches on the bug area
        relevance = 0.0
        if task.bug_type and task.bug_type.lower() in reasoning_lower:
            relevance += 0.5
        if task.bug_location and any(
            part in reasoning_lower for part in task.bug_location.lower().split()
        ):
            relevance += 0.5

        score = 0.05 + 0.10 * relevance  # 0.05 – 0.15
        state.analysis_done = True
        return Reward(
            score=round(score, 4),
            feedback="Analysis step recorded." if relevance < 0.5
            else "Good analysis – identified relevant area.",
        )

    def _grade_identify(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        payload = action.payload
        score = 0.0
        feedback_parts: list[str] = []

        # Bug type match
        identified_type = str(payload.get("bug_type", "")).lower().strip()
        if task.bug_type and _fuzzy_match(identified_type, task.bug_type.lower()):
            score += 0.35
            feedback_parts.append("Correct bug type.")
        else:
            feedback_parts.append("Bug type incorrect or missing.")

        # Bug location match
        identified_loc = str(payload.get("bug_location", "")).lower().strip()
        if task.bug_location and _fuzzy_match(identified_loc, task.bug_location.lower()):
            score += 0.35
            feedback_parts.append("Correct bug location.")
        else:
            feedback_parts.append("Bug location incorrect or missing.")

        # Reasoning quality
        if len(action.reasoning) > 30:
            score += 0.10
            feedback_parts.append("Reasoning provided.")

        state.bugs_identified.append(identified_type)
        return Reward(score=round(score, 4), feedback=" ".join(feedback_parts))

    def _grade_final_answer(self, action: Action, state: EnvironmentState) -> Reward:
        task = state.task
        payload = action.payload
        score = 0.0
        feedback_parts: list[str] = []

        # Check if bug was identified earlier
        if state.bugs_identified:
            score += 0.15
            feedback_parts.append("Bug was identified before final answer.")

        # Check final answer payload
        answer_type = str(payload.get("bug_type", "")).lower().strip()
        answer_loc = str(payload.get("bug_location", "")).lower().strip()

        if task.bug_type and _fuzzy_match(answer_type, task.bug_type.lower()):
            score += 0.10
            feedback_parts.append("Final answer bug type correct.")
        if task.bug_location and _fuzzy_match(answer_loc, task.bug_location.lower()):
            score += 0.10
            feedback_parts.append("Final answer bug location correct.")

        return Reward(score=round(score, 4), feedback=" ".join(feedback_parts))

    # ── final grading ───────────────────────────────────────────────────

    def grade_final(self, state: EnvironmentState) -> float:
        """Aggregate all step rewards into a final 0-1 score."""
        if not state.action_history:
            return normalize_validator_task_score(0.0)
        total = sum(h.get("reward", 0.0) for h in state.action_history)
        # Normalize: max theoretical = ~1.0
        return normalize_validator_task_score(round(min(total, 1.0), 4))


# ── helpers ─────────────────────────────────────────────────────────────────

def _fuzzy_match(candidate: str, reference: str, threshold: float = 0.55) -> bool:
    """Return True if candidate is 'close enough' to reference."""
    if not candidate or not reference:
        return False
    # Exact substring check first
    if reference in candidate or candidate in reference:
        return True
    return SequenceMatcher(None, candidate, reference).ratio() >= threshold
