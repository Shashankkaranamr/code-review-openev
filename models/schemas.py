"""Pydantic schemas for observations, actions, rewards, tasks, and environment state."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ACTION_TYPES = ["analyze", "identify_bug", "fix", "refactor", "final_answer"]


class ActionType(str, Enum):
    ANALYZE = "analyze"
    IDENTIFY_BUG = "identify_bug"
    FIX = "fix"
    REFACTOR = "refactor"
    FINAL_ANSWER = "final_answer"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


# ---------------------------------------------------------------------------
# Core schemas
# ---------------------------------------------------------------------------
class Observation(BaseModel):
    """What the agent observes at each step."""

    task_id: str = Field(..., description="Unique identifier for the task")
    task_description: str = Field(..., description="Human-readable description of the task")
    code_snippet: str = Field(..., description="The code to review")
    expected_behavior: str = Field(..., description="What the code should do")
    history: List[Dict[str, Any]] = Field(
        default_factory=list, description="List of previous (action, reward, observation) tuples"
    )


class Action(BaseModel):
    """An action the agent takes."""

    action_type: Literal["analyze", "identify_bug", "fix", "refactor", "final_answer"] = Field(
        ..., description="Type of action to perform"
    )
    reasoning: str = Field(..., description="Agent's reasoning for the action")
    payload: Dict[str, Any] = Field(
        default_factory=dict, description="Action-specific data"
    )

    @field_validator("action_type")
    @classmethod
    def validate_action_type(cls, v: str) -> str:
        if v not in ACTION_TYPES:
            raise ValueError(f"action_type must be one of {ACTION_TYPES}, got '{v}'")
        return v


class Reward(BaseModel):
    """Reward returned to the agent after a step."""

    score: float = Field(..., ge=0.0, le=1.0, description="Reward score between 0 and 1")
    feedback: str = Field(..., description="Human-readable feedback on the action")


class TestCase(BaseModel):
    """A test case for medium-difficulty tasks."""

    input: str = Field(..., description="Input to pass to the function")
    expected_output: str = Field(..., description="Expected output from the function")


class TaskDefinition(BaseModel):
    """Full definition of a code-review task."""

    task_id: str
    task_name: str
    difficulty: DifficultyLevel
    description: str
    code_snippet: str
    expected_behavior: str
    bug_type: Optional[str] = None
    bug_location: Optional[str] = None
    correct_fix: Optional[str] = None
    test_cases: Optional[List[TestCase]] = None
    optimal_solution: Optional[str] = None
    performance_notes: Optional[str] = None
    hints: List[str] = Field(default_factory=list)


class EnvironmentState(BaseModel):
    """Internal state of the environment."""

    task: TaskDefinition
    step_count: int = 0
    max_steps: int = 10
    done: bool = False
    action_history: List[Dict[str, Any]] = Field(default_factory=list)
    cumulative_reward: float = 0.0
    bugs_identified: List[str] = Field(default_factory=list)
    fixes_applied: List[str] = Field(default_factory=list)
    analysis_done: bool = False
    refactor_done: bool = False


class StepResult(BaseModel):
    """Result returned from environment.step()."""

    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
