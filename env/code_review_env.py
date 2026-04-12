"""CodeReviewEnv – the core OpenEnv environment for multi-step code review."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from models.schemas import (
    Action,
    DifficultyLevel,
    EnvironmentState,
    Observation,
    Reward,
    StepResult,
    TaskDefinition,
)
from graders.easy_grader import EasyGrader
from graders.medium_grader import MediumGrader
from graders.hard_grader import HardGrader
from graders.base import BaseGrader
from tasks.definitions import get_task, get_all_tasks
from utils.helpers import normalize_validator_task_score


class CodeReviewEnv:
    """OpenEnv-compatible environment for AI-driven code review.

    Lifecycle::

        env = CodeReviewEnv()
        obs = env.reset(task_id="easy_001")
        while True:
            action = agent.decide(obs)
            obs, reward, done, info = env.step(action)
            if done:
                break

    The environment supports three difficulty levels, each backed by a
    dedicated deterministic grader.
    """

    # Map difficulty → grader
    _GRADERS: Dict[DifficultyLevel, BaseGrader] = {
        DifficultyLevel.EASY: EasyGrader(),
        DifficultyLevel.MEDIUM: MediumGrader(),
        DifficultyLevel.HARD: HardGrader(),
    }

    DEFAULT_MAX_STEPS = 10

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS) -> None:
        self._max_steps = max_steps
        self._state: Optional[EnvironmentState] = None
        self._grader: Optional[BaseGrader] = None

    # ── public API ──────────────────────────────────────────────────────

    def reset(self, task_id: str) -> Observation:
        """Reset the environment for a new task and return the initial observation."""
        task = get_task(task_id)
        self._state = EnvironmentState(
            task=task,
            step_count=0,
            max_steps=self._max_steps,
            done=False,
            action_history=[],
            cumulative_reward=0.0,
            bugs_identified=[],
            fixes_applied=[],
            analysis_done=False,
            refactor_done=False,
        )
        self._grader = self._GRADERS[task.difficulty]
        return self._make_observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """Execute *action* and return ``(observation, reward, done, info)``."""
        if self._state is None:
            raise RuntimeError("Environment not initialised. Call reset() first.")
        if self._state.done:
            raise RuntimeError("Episode already finished. Call reset().")

        state = self._state
        grader = self._grader
        assert grader is not None

        # Grade the step
        reward_obj: Reward = grader.grade_step(action, state)
        reward_value = reward_obj.score

        # Record in history
        state.action_history.append(
            {
                "step": state.step_count,
                "action_type": action.action_type,
                "reasoning": action.reasoning,
                "payload": action.payload,
                "reward": reward_value,
                "feedback": reward_obj.feedback,
            }
        )
        state.step_count += 1
        state.cumulative_reward += reward_value

        # Check termination
        done = False
        if action.action_type == "final_answer":
            done = True
        elif state.step_count >= state.max_steps:
            done = True

        state.done = done

        info: Dict[str, Any] = {
            "feedback": reward_obj.feedback,
            "step": state.step_count,
            "cumulative_reward": round(state.cumulative_reward, 4),
        }
        # Optional: surfaced for inference stdout `error=` (sample pre-checklist).
        fb = reward_obj.feedback or ""
        fb_l = fb.lower()
        if (reward_value == 0.0 and fb.strip()) or any(
            x in fb_l
            for x in (
                "looping detected",
                "syntax errors",
                "syntax error",
                "no fixed code",
                "no refactored code",
            )
        ):
            info["last_action_error"] = fb
        else:
            info["last_action_error"] = None

        if done:
            final_score = normalize_validator_task_score(grader.grade_final(state))
            info["final_score"] = final_score

        obs = self._make_observation()
        return obs, reward_value, done, info

    def state(self) -> Dict[str, Any]:
        """Return a serialisable snapshot of the current state."""
        if self._state is None:
            return {"initialised": False}
        return self._state.model_dump()

    # ── helpers ─────────────────────────────────────────────────────────

    def _make_observation(self) -> Observation:
        state = self._state
        assert state is not None
        return Observation(
            task_id=state.task.task_id,
            task_description=state.task.description,
            code_snippet=state.task.code_snippet,
            expected_behavior=state.task.expected_behavior,
            history=[
                {
                    "step": h["step"],
                    "action_type": h["action_type"],
                    "reward": h["reward"],
                    "feedback": h["feedback"],
                }
                for h in state.action_history
            ],
        )

    @staticmethod
    def list_tasks() -> List[Dict[str, str]]:
        """Return a summary list of all available tasks."""
        return [
            {
                "task_id": t.task_id,
                "task_name": t.task_name,
                "difficulty": t.difficulty.value,
            }
            for t in get_all_tasks()
        ]
