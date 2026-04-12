"""Inference script – runs all tasks using an OpenAI-compatible LLM.

Required environment variables:
    API_BASE_URL  – base URL for the OpenAI-compatible API
    MODEL_NAME    – model identifier (e.g. deepseek-coder)
    HF_TOKEN      – authentication token (sent as Bearer token)

Optional performance / behavior toggles (defaults preserve the original single-threaded, full-prompt setup):
    INFERENCE_JSON_RETRY            – set to 0/false to disable one extra LLM turn on unparseable JSON (default on).
    INFERENCE_PARALLEL_TASKS       – set to 1/true to run tasks in parallel (stdout replayed in task-list order).
    INFERENCE_MAX_PARALLEL_WORKERS – max threads when parallel (default 4).
    INFERENCE_COMPACT_PROMPTS      – set to 1/true to omit repeated full code block after the first user turn.
    INFERENCE_HTTP_TIMEOUT_SECONDS  – total HTTP timeout for LLM calls (default 600). Set to 0 to omit (provider default).
    INFERENCE_HTTP_CONNECT_TIMEOUT_SECONDS – connect timeout (default 30).

Output format (STRICT, stdout per task):
    [START] task=<task_name> env=code-review-assistant model=<model_name>
    [STEP]  step=<n> action=<action_type> reward=<float> done=<true|false> error=<null|"msg">
    [END] success=<true|false> steps=<n> score=<float> rewards=<...>
  (Two spaces after [STEP]; error from env last_action_error when set.)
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
from models.schemas import ACTION_TYPES, Action, Observation
from tasks.definitions import TaskDefinition, get_all_tasks
from utils.helpers import normalize_validator_task_score

# One repair turn when the model returns non-JSON or unparseable content (default: on).
RETRY_JSON_USER_MSG = (
    "Your previous reply could not be parsed as a single JSON object. "
    "Respond again with ONLY one JSON object using exactly these keys: "
    '"action_type", "reasoning", "payload". '
    "Use double quotes for all JSON strings. No markdown fences, no prose before or after the JSON."
)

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

# Pre-submission checklist: defaults only for API_BASE_URL and MODEL_NAME; HF_TOKEN has no default.
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.getenv("HF_TOKEN")
# Optional — only if you use from_docker_image(); unused in this synchronous CodeReviewEnv runner.
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

MAX_STEPS = 10


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def build_client() -> OpenAI:
    """Create an OpenAI client pointing at the configured endpoint."""
    kwargs: Dict[str, Any] = {
        "base_url": API_BASE_URL or "https://api.openai.com/v1",
        "api_key": HF_TOKEN if HF_TOKEN is not None else "no-key",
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
You are an expert AI code reviewer. You work step-by-step against a deterministic grader.

## Output contract (critical)
Respond with **only one JSON object** and **no other text**. Keys must be exactly:
  "action_type", "reasoning", "payload"
- Use double quotes for JSON strings.
- Do not wrap the JSON in markdown code fences.
- "reasoning": at most ~6 short sentences; put executable code and identifiers inside "payload", not only in reasoning.

## action_type values
analyze | identify_bug | fix | refactor | final_answer

## Payload shapes (must match keys exactly)
1. analyze → payload {} (empty object).
2. identify_bug → payload {"bug_type": "<string>", "bug_location": "<string>"} — location must name a line, function, or construct.
3. fix → payload {"fixed_code": "<full corrected Python for the snippet>"} — must be syntactically valid, runnable Python.
4. refactor → payload {"refactored_code": "<string>", "explanation": "<non-empty string>"}.
5. final_answer → payload {"bug_type": "<string>", "bug_location": "<string>", "summary": "<concise string>"}.

## Episode order (follow grader expectations)
- **easy**: analyze → identify_bug → final_answer
- **medium**: analyze → identify_bug → fix → final_answer
- **hard**: analyze → identify_bug → fix → refactor → final_answer

## Examples (synthetic — shape only)
{"action_type":"analyze","reasoning":"I will read the control flow.","payload":{}}
{"action_type":"identify_bug","reasoning":"The loop bound is wrong.","payload":{"bug_type":"off-by-one","bug_location":"for loop range"}}
{"action_type":"fix","reasoning":"Use len(nums)-1 as upper bound.","payload":{"fixed_code":"def f(nums):\\n    return nums[len(nums)-1]"}}
{"action_type":"refactor","reasoning":"Add type hints and simplify.","payload":{"refactored_code":"def f(x: int) -> int: ...","explanation":"Clarified types."}}
{"action_type":"final_answer","reasoning":"Done.","payload":{"bug_type":"off-by-one","bug_location":"range","summary":"Fixed endpoint."}}

## Strategy
- Read environment **Previous steps** feedback; avoid repeating the same wrong action.
- Before **fix**, ensure you identified the bug; **fixed_code** must address that bug.
- If the last step had low reward or syntax feedback, correct the issue before advancing.
"""


def _difficulty_checklist(difficulty: str) -> str:
    if difficulty == "easy":
        return (
            "\n\n--- Episode checklist (easy) ---\n"
            "Target path: analyze → identify_bug → final_answer.\n"
            "Before final_answer: bug_type and bug_location must be concrete (not vague).\n"
        )
    if difficulty == "medium":
        return (
            "\n\n--- Episode checklist (medium) ---\n"
            "Target path: analyze → identify_bug → fix → final_answer.\n"
            "fix.fixed_code must be a complete replacement snippet that compiles.\n"
            "Do not send final_answer until after a real fix attempt.\n"
        )
    return (
        "\n\n--- Episode checklist (hard) ---\n"
        "Target path: analyze → identify_bug → fix → refactor → final_answer.\n"
        "refactor needs both refactored_code and explanation meeting the task brief.\n"
        "Then close with final_answer summarizing bug, fix, and refactor rationale.\n"
    )


def _format_history_line(entry: Dict[str, Any], max_feedback_len: int = 220) -> str:
    fb = str(entry.get("feedback", ""))
    if len(fb) > max_feedback_len:
        fb = fb[: max_feedback_len - 3] + "..."
    return (
        f"  Step {entry.get('step')}: {entry.get('action_type')} → "
        f"reward={float(entry.get('reward', 0)):.4f} — {fb}\n"
    )


def build_user_message(
    obs: Observation,
    difficulty: str,
    *,
    compact_context: bool = False,
) -> str:
    """Format the observation into a user message for the LLM."""
    history_str = ""
    if obs.history:
        history_str = "\n\nPrevious steps (read feedback — adjust before repeating):\n"
        for h in obs.history:
            history_str += _format_history_line(h)

    checklist = _difficulty_checklist(difficulty)

    if not compact_context:
        return (
            f"Task ID: {obs.task_id}\n"
            f"Difficulty: {difficulty}\n"
            f"Description: {obs.task_description}\n\n"
            f"Code:\n```python\n{obs.code_snippet}```\n\n"
            f"Expected behavior: {obs.expected_behavior}"
            f"{history_str}"
            f"{checklist}\n"
            "Respond with your next action as a single JSON object only."
        )

    return (
        f"Task ID: {obs.task_id}\n"
        f"Difficulty: {difficulty}\n"
        f"Task description (reminder): {obs.task_description}\n"
        "Use the same Python code and expected behavior from the first user message in this conversation.\n"
        f"{history_str}"
        f"{checklist}\n"
        "Respond with your next action as a single JSON object only."
    )


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    out: List[str] = []
    for line in lines:
        if line.strip().startswith("```"):
            continue
        out.append(line)
    return "\n".join(out).strip()


def extract_first_json_dict(text: str) -> Dict[str, Any] | None:
    """Return the first top-level JSON object in *text*, or None."""
    text = _strip_code_fences(text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_action(response_text: str) -> Action:
    """Parse the LLM response into an Action object."""
    data = extract_first_json_dict(response_text or "")
    if data is None:
        return Action(
            action_type="final_answer",
            reasoning="Failed to parse LLM response.",
            payload={"summary": (response_text or "")[:2000]},
        )

    raw_type = data.get("action_type", "final_answer")
    if not isinstance(raw_type, str) or raw_type not in ACTION_TYPES:
        return Action(
            action_type="analyze",
            reasoning=(
                f"(Parse repair) Invalid action_type {raw_type!r}; "
                "defaulting to analyze. Reply next with a valid action_type."
            )[:8000],
            payload={},
        )

    pl = data.get("payload")
    if pl is None:
        pl = {}
    elif not isinstance(pl, dict):
        pl = {"_non_object_payload": str(pl)}

    reasoning = data.get("reasoning", "")
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)

    return Action(
        action_type=raw_type,  # type: ignore[arg-type]
        reasoning=reasoning[:8000],
        payload=pl,
    )


def validate_and_repair_action(action: Action, difficulty: str) -> Action:
    """Ensure payloads are usable before env.step (graders penalize empty fields)."""
    at = action.action_type
    pl = dict(action.payload)
    rv = (action.reasoning or "").strip()

    if at == "fix":
        code = pl.get("fixed_code")
        if not isinstance(code, str) or not code.strip():
            return Action(
                action_type="analyze",
                reasoning=(
                    (rv + " [Repair: fix requires non-empty string payload.fixed_code.]").strip()
                )[:8000],
                payload={},
            )

    if at == "refactor":
        rc = pl.get("refactored_code")
        ex = pl.get("explanation", "")
        if not isinstance(rc, str) or not rc.strip():
            return Action(
                action_type="analyze",
                reasoning=(
                    (rv + " [Repair: refactor requires non-empty refactored_code.]").strip()
                )[:8000],
                payload={},
            )
        if not isinstance(ex, str) or not ex.strip():
            return Action(
                action_type="analyze",
                reasoning=(
                    (rv + " [Repair: refactor requires non-empty explanation.]").strip()
                )[:8000],
                payload={},
            )

    if at == "identify_bug":
        bt = pl.get("bug_type", "")
        bl = pl.get("bug_location", "")
        if not isinstance(bt, str):
            bt = str(bt)
        if not isinstance(bl, str):
            bl = str(bl)
        if not bt.strip():
            bt = "unspecified"
        if not bl.strip():
            bl = "unspecified"
        return Action(action_type=at, reasoning=rv[:8000], payload={**pl, "bug_type": bt, "bug_location": bl})

    if at == "final_answer":
        summ = pl.get("summary", "")
        if not isinstance(summ, str) or not summ.strip():
            summ = rv[:1200] if rv else "No summary provided."
        bt = pl.get("bug_type", "unspecified")
        bl = pl.get("bug_location", "unspecified")
        if not isinstance(bt, str) or not bt.strip():
            bt = "unspecified"
        if not isinstance(bl, str) or not bl.strip():
            bl = "unspecified"
        return Action(
            action_type=at,
            reasoning=rv[:8000],
            payload={**pl, "bug_type": bt, "bug_location": bl, "summary": summ},
        )

    return Action(action_type=at, reasoning=rv[:8000], payload=pl)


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


def _format_error_for_stdout(err: Any) -> str:
    """Format `error=` for [STEP] lines: `null` or one double-quoted token, no newlines."""
    if err is None:
        return "null"
    s = str(err).strip()
    if not s:
        return "null"
    s = " ".join(s.split())
    s = s.replace('"', "'")[:400]
    return f'"{s}"'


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
        json_ok = extract_first_json_dict(response_text) is not None
        if not json_ok and _env_truthy("INFERENCE_JSON_RETRY", default=True):
            messages.append({"role": "assistant", "content": response_text})
            messages.append({"role": "user", "content": RETRY_JSON_USER_MSG})
            response_text = call_llm(client, messages)
            messages.append({"role": "assistant", "content": response_text})
        else:
            messages.append({"role": "assistant", "content": response_text})

        action = validate_and_repair_action(parse_action(response_text), difficulty)
        obs, reward, done, info = env.step(action)
        rewards_list.append(reward)
        steps_taken = step_idx

        done_str = str(done).lower()
        err_disp = _format_error_for_stdout(info.get("last_action_error"))
        print(
            f"[STEP]  step={step_idx} action={action.action_type} reward={reward:.6f} done={done_str} error={err_disp}",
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
