"""Base grader – abstract interface that all difficulty-specific graders implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from models.schemas import Action, Reward, TaskDefinition, EnvironmentState


class BaseGrader(ABC):
    """Deterministic grader base class.

    Every grader must implement:
    - ``grade_step``  – score a single agent action (dense reward).
    - ``grade_final`` – compute the final task-level score.
    """

    @abstractmethod
    def grade_step(
        self,
        action: Action,
        state: EnvironmentState,
    ) -> Reward:
        """Return a ``Reward`` for a single step.  Must be deterministic."""
        ...

    @abstractmethod
    def grade_final(self, state: EnvironmentState) -> float:
        """Return a final score in [0.0, 1.0] when the episode ends."""
        ...

    # ── shared helpers ──────────────────────────────────────────────────

    @staticmethod
    def _check_loop(state: EnvironmentState, action: Action) -> bool:
        """Return True if the agent is repeating the same action."""
        if len(state.action_history) < 2:
            return False
        last = state.action_history[-1]
        if (
            last.get("action_type") == action.action_type
            and last.get("payload") == action.payload
        ):
            return True
        return False

    @staticmethod
    def _loop_penalty() -> Reward:
        return Reward(score=0.0, feedback="Looping detected – repeating the same action. Strong penalty.")

    @staticmethod
    def _redundant_penalty(msg: str = "Redundant action.") -> Reward:
        return Reward(score=0.05, feedback=msg)
