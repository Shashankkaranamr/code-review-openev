"""Inference script – runs all tasks using an OpenAI-compatible LLM.

Required environment variables:
    API_BASE_URL  – base URL for the OpenAI-compatible API
    MODEL_NAME    – model identifier (e.g. deepseek-coder)
    HF_TOKEN      – authentication token (sent as Bearer token)

Optional performance / behavior toggles (defaults preserve the original single-threaded, full-prompt setup):
    INFERENCE_PARALLEL_TASKS       – set to 1/true to run tasks in parallel (stdout replayed in task-list order).
    INFERENCE_MAX_PARALLEL_WORKERS – max threads when parallel (default 4).
    INFERENCE_COMPACT_PROMPTS      – set to 1/true to omit repeated full code block after the first user turn.
    INFERENCE_HTTP_TIMEOUT_SECONDS  – total HTTP timeout for LLM calls (default 600). Set to 0 to omit (provider default).
    INFERENCE_HTTP_CONNECT_TIMEOUT_SECONDS – connect timeout (default 30).

Output format (STRICT):
    [START]
    task: <task_name>

    [STEP]
    action: <action_type>
    reward: <float>

    [END]
    final_score: <float>
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, TextIO

from openai import OpenAI

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

# ── project imports ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.code_review_env import CodeReviewEnv
from models.schemas import Action, Observation
from tasks.definitions import TaskDefinition, get_all_tasks
from utils.helpers import normalize_validator_task_score

# ── configuration ───────────────────────────────────────────────────────────


def _load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE pairs from .env into process env if missing."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_paths = [
        os.path.join(base_dir, ".env"),
        os.path.join(base_dir, "env", ".env"),
    ]
    for env_path in candidate_paths:
        if not os.path.exists(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        except Exception:
            # Keep inference resilient; env vars can still come from shell.
            continue


_load_dotenv_if_present()

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

MAX_STEPS = 10


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def build_client() -> OpenAI:
    """Create an OpenAI client pointing at the configured endpoint."""
    kwargs: Dict[str, Any] = {
        "base_url": API_BASE_URL,
        "api_key": HF_TOKEN or "no-key",
    }
    raw_timeout = os.environ.get("INFERENCE_HTTP_TIMEOUT_SECONDS", "600").strip()
    raw_connect = os.environ.get("INFERENCE_HTTP_CONNECT_TIMEOUT_SECONDS", "30").strip()
    if raw_timeout and raw_timeout != "0":
        total = float(raw_timeout)
        connect = float(raw_connect) if raw_connect else 30.0
        if httpx is not None:
            kwargs["timeout"] = httpx.Timeout(total, connect=connect)
        else:
            kwargs["timeout"] = total
    return OpenAI(**kwargs)


# ── prompt engineering ──────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert AI code reviewer. You will be given a buggy code snippet and must review it step-by-step.

Available actions (respond with JSON):
{
  "action_type": "<one of: analyze, identify_bug, fix, refactor, final_answer>",
  "reasoning": "<your detailed reasoning>",
  "payload": { ... action-specific data ... }
}

## Action guidelines:
1. **analyze**: Examine the code. No payload needed.
2. **identify_bug**: Set payload to {"bug_type": "...", "bug_location": "..."}.
3. **fix**: Set payload to {"fixed_code": "...the corrected Python code..."}.
4. **refactor**: Set payload to {"refactored_code": "...optimized code...", "explanation": "..."}.
5. **final_answer**: Summarize findings. Set payload to {"bug_type": "...", "bug_location": "...", "summary": "..."}.

## Rules:
- For EASY tasks: analyze → identify_bug → final_answer
- For MEDIUM tasks: analyze → identify_bug → fix → final_answer
- For HARD tasks: analyze → identify_bug → fix → refactor → final_answer
- Always provide detailed reasoning.
- Respond with ONLY valid JSON, no markdown fences.
"""


def build_user_message(
    obs: Observation,
    difficulty: str,
    *,
    compact_context: bool = False,
) -> str:
    """Format the observation into a user message for the LLM."""
    history_str = ""
    if obs.history:
        history_str = "\n\nPrevious steps:\n"
        for h in obs.history:
            history_str += (
                f"  Step {h['step']}: {h['action_type']} → reward={h['reward']:.4f} "
                f"({h['feedback']})\n"
            )

    if not compact_context:
        return (
            f"Task ID: {obs.task_id}\n"
            f"Difficulty: {difficulty}\n"
            f"Description: {obs.task_description}\n\n"
            f"Code:\n```python\n{obs.code_snippet}```\n\n"
            f"Expected behavior: {obs.expected_behavior}"
            f"{history_str}\n\n"
            f"Respond with your next action as JSON."
        )

    # Same semantics: model still has full code in the first user message in the thread.
    return (
        f"Task ID: {obs.task_id}\n"
        f"Difficulty: {difficulty}\n"
        f"Task description (reminder): {obs.task_description}\n"
        "Use the same Python code and expected behavior from the first user message in this conversation.\n"
        f"{history_str}\n\n"
        "Respond with your next action as JSON."
    )


def parse_action(response_text: str) -> Action:
    """Parse the LLM response into an Action object."""
    text = response_text.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON in the response
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                data = json.loads(text[start:end])
            except json.JSONDecodeError:
                # Fallback: return a final_answer to avoid infinite loops
                return Action(
                    action_type="final_answer",
                    reasoning="Failed to parse LLM response.",
                    payload={"summary": text},
                )
        else:
            return Action(
                action_type="final_answer",
                reasoning="Failed to parse LLM response.",
                payload={"summary": text},
            )

    return Action(
        action_type=data.get("action_type", "final_answer"),
        reasoning=data.get("reasoning", ""),
        payload=data.get("payload", {}),
    )


def call_llm(
    client: OpenAI,
    messages: List[Dict[str, str]],
) -> str:
    """Call the LLM and return the assistant message text."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.0,
            max_tokens=2048,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"LLM call failed: {e}", file=sys.stderr)
        return json.dumps(
            {
                "action_type": "final_answer",
                "reasoning": f"LLM error: {e}",
                "payload": {"summary": "Error during inference."},
            }
        )


# ── main loop ───────────────────────────────────────────────────────────────


def run_task(
    client: OpenAI,
    env: CodeReviewEnv,
    task_id: str,
    task_name: str,
    difficulty: str,
    *,
    out: TextIO = sys.stdout,
    compact_prompts: bool = False,
) -> float:
    """Run a single task and return the final score. Log lines go to *out* (e.g. StringIO when parallel)."""
    print(
        f"[START] task={task_name} env=code-review-assistant model={MODEL_NAME}",
        flush=True,
        file=out,
    )

    obs = env.reset(task_id)
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    rewards_list: List[float] = []
    steps_taken = 0
    _start_ts = time.time()

    for step_idx in range(1, MAX_STEPS + 1):
        compact_ctx = compact_prompts and len(messages) > 1
        user_msg = build_user_message(obs, difficulty, compact_context=compact_ctx)
        messages.append({"role": "user", "content": user_msg})

        response_text = call_llm(client, messages)
        messages.append({"role": "assistant", "content": response_text})

        action = parse_action(response_text)
        obs, reward, done, info = env.step(action)
        rewards_list.append(reward)
        steps_taken = step_idx

        done_str = str(done).lower()
        print(
            f"[STEP] step={step_idx} action={action.action_type} reward={reward:.6f} done={done_str} error=null",
            flush=True,
            file=out,
        )

        if done:
            break

    final_score = sum(rewards_list)
    final_score = min(max(final_score, 0.0), 1.0)
    final_score = normalize_validator_task_score(final_score)
    success = final_score >= 0.1
    # Do not use :.2f for score= — values in (0,1) like 1e-4 or 0.9999 round to "0.00"/"1.00"
    # and parsers reject exact 0.0/1.0 per hackathon task validation.
    rewards_str = ",".join([f"{r:.6f}" for r in rewards_list])
    _ = _start_ts  # Keep timing import/use in place for strict format extensions if needed.
    print(
        f"[END] success={str(success).lower()} steps={steps_taken} score={final_score:.6f} rewards={rewards_str}",
        flush=True,
        file=out,
    )
    return final_score


def _parallel_workers(n_tasks: int) -> int:
    cap = int(os.environ.get("INFERENCE_MAX_PARALLEL_WORKERS", "4"))
    cap = max(1, cap)
    return min(n_tasks, cap) if n_tasks else 1


def _run_one_task_parallel(
    task_index: int,
    task_def: TaskDefinition,
    compact_prompts: bool,
) -> tuple[int, float, str]:
    """Isolated client/env per task; captured stdout for ordered replay."""
    buf = io.StringIO()
    try:
        client = build_client()
        env = CodeReviewEnv(max_steps=MAX_STEPS)
        score = run_task(
            client,
            env,
            task_def.task_id,
            task_def.task_name,
            task_def.difficulty.value,
            out=buf,
            compact_prompts=compact_prompts,
        )
        return task_index, score, buf.getvalue()
    except Exception as e:
        print(f"Error on task {task_def.task_id}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return task_index, normalize_validator_task_score(0.0), buf.getvalue()


def main() -> None:
    """Entry point – run all tasks and report aggregate score."""
    all_tasks = get_all_tasks()
    scores: List[float] = []
    compact = _env_truthy("INFERENCE_COMPACT_PROMPTS", default=False)
    parallel = _env_truthy("INFERENCE_PARALLEL_TASKS", default=False)

    if parallel and len(all_tasks) > 1:
        workers = _parallel_workers(len(all_tasks))
        results: List[tuple[int, float, str]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [
                ex.submit(_run_one_task_parallel, i, td, compact)
                for i, td in enumerate(all_tasks)
            ]
            for fut in as_completed(futures):
                results.append(fut.result())
        results.sort(key=lambda x: x[0])
        for _i, score, text in results:
            sys.stdout.write(text)
            scores.append(score)
        sys.stdout.flush()
    else:
        client = build_client()
        env = CodeReviewEnv(max_steps=MAX_STEPS)
        for task_def in all_tasks:
            try:
                score = run_task(
                    client,
                    env,
                    task_def.task_id,
                    task_def.task_name,
                    task_def.difficulty.value,
                    out=sys.stdout,
                    compact_prompts=compact,
                )
                scores.append(score)
            except Exception as e:
                print(f"Error on task {task_def.task_id}: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                scores.append(normalize_validator_task_score(0.0))

    avg_score = sum(scores) / len(scores) if scores else 0.0
    avg_score = normalize_validator_task_score(avg_score)
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"Aggregate score across {len(scores)} tasks: {avg_score:.6f}", file=sys.stderr)
    print(f"{'='*50}", file=sys.stderr)


if __name__ == "__main__":
    main()
