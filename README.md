---
title: Code Review Assistant
sdk: docker
app_port: 7860
---

# 🔍 Code Review Assistant — OpenEnv Environment

A production-ready **OpenEnv** environment where an AI agent performs multi-step
code review on real-world Python bugs. The agent must analyze, identify, fix,
refactor, and explain buggy code across three difficulty levels.

---

## 📋 Purpose

This environment simulates the workflow of a senior developer reviewing pull
requests. The agent is presented with buggy Python code and must methodically
work through it — identifying the bug type and location, proposing a fix,
optionally refactoring for quality, and providing a final summary.

Grading is **fully deterministic**: no randomness, no LLM-based judging.
Easy tasks use fuzzy string matching, medium tasks run actual test cases,
and hard tasks combine test execution with code-quality heuristics.

---

## 🏁 Round 1 alignment (for judges and validators)

This section maps the repo to the published Round 1 requirements so automated and human review do not have to infer details from the code alone.

### OpenEnv HTTP surface

The live environment exposes the usual FastAPI routes (default port **7860**):

| Method | Path | Role |
|--------|------|------|
| `POST` | `/reset` | Start or re-sample a task; returns initial observation. |
| `POST` | `/step` | Apply one structured `Action`; returns observation, reward, done, info. |
| `GET` | `/state` | Serialized environment state. |
| `GET` | `/health` | Liveness for uptime checks. |

Typed request/response bodies are defined in `models/schemas.py`. Manifest and spaces metadata live in `openenv.yaml` and this file’s YAML frontmatter.

### Hugging Face Spaces

The competition expects a **containerized Hugging Face Space** that starts cleanly, responds to health checks, and accepts `POST /reset` (Phase 1 gate). Configure the Space per HF/OpenEnv instructions (this repo uses **`sdk: docker`** in the frontmatter above). If the round requires an **`openenv` tag** or specific Space settings, apply those on the Hugging Face side when publishing; the app itself listens on **7860** inside the container.

### Tasks and graders

Round 1 asks for **at least three** graded tasks with **easy → medium → hard** progression and scores in **0.0–1.0**. This environment ships **nine** tasks (three per tier) in `tasks/definitions.py`, each with a deterministic grader under `graders/`. Step rewards are shaped (dense signal, penalties for redundancy and loops); the episode score is capped at **1.0** (see Reward System below).

### Baseline inference (`inference.py`)

- **Location:** `inference.py` at the **repository root** (required name).
- **Client:** `openai.OpenAI` against an OpenAI-compatible API.
- **Environment variables (mandatory for the official script):** `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN` (used as the client API key / Bearer token). Some high-level docs mention `OPENAI_API_KEY`; **this submission follows the Round 1 mandatory names above**, not `OPENAI_API_KEY`.
- **Stdout:** Strict **`[START]`**, **`[STEP]`**, **`[END]`** lines as in the **Output Format** section below; field names, order, and spacing matter for log parsers.
- **Runtime limits:** Keep a full run **under ~20 minutes** and within roughly **2 vCPU** and **8 GB RAM** (see **Constraints** below).

### Validation checklist

1. `docker build` / `docker run` (or Space rebuild) succeeds.
2. `openenv validate` passes on the submitted tree.
3. Run any **organizer-provided pre-submission validation script** if supplied for the round (in addition to local checks).

**Reproducibility:** Tables under **Baseline Scores** below are **illustrative** (model version, temperature, and provider behavior affect exact numbers). For comparable reruns, fix `MODEL_NAME` and provider settings and run `python inference.py` with the same env vars.

### Round 1 scoring rubric (published weights)

Human and agentic review use a fixed breakdown (from the Round 1 brief). Weights are for the **competition score**, not the in-env reward alone.

| Criterion | Weight | What reviewers assess |
|-----------|--------|------------------------|
| Real-world utility | **30%** | Genuine task, depth of modeling, usefulness for training or evaluating agents. |
| Task & grader quality | **25%** | Clear objectives, fair deterministic graders, **0.0–1.0** scores, meaningful **easy → hard** progression. |
| Environment design | **20%** | State handling, action/observation design, reward shaping, episode boundaries. |
| Code quality & spec compliance | **15%** | OpenEnv spec, structure, typing, docs, tests, Dockerfile/Space, baseline reruns. |
| Creativity & novelty | **10%** | Fresh domain/mechanics, interesting reward design. |

### Evaluation phases (Round 1)

1. **Phase 1 — Automated validation (pass/fail):** Space deploys and responds; OpenEnv spec (`openenv.yaml`, typed models, `step` / `reset` / `state`); Dockerfile builds; baseline inference completes with scores; **≥3** tasks with graders in **0.0–1.0**.  
2. **Phase 2 — Agentic evaluation:** Baseline and reference agents rerun across environments; variance checks.  
3. **Phase 3 — Human review:** Top submissions reviewed for utility, creativity, and exploits.

### Disqualification (Round 1)

Submissions can be disqualified when, among other issues:

- The environment **does not deploy** or **does not respond** to checks.
- The work is **plagiarized** or a **trivial modification** of an existing environment.
- Graders **always return the same score** (no meaningful discrimination).
- There is **no baseline inference script** (or it does not run to completion as required).

---

## 🎯 Action Space

| Action | Description | Required Payload |
|---|---|---|
| `analyze` | Read and understand the code | *(none)* |
| `identify_bug` | Pinpoint the bug | `{bug_type, bug_location}` |
| `fix` | Provide corrected code | `{fixed_code}` |
| `refactor` | Optimize + add type hints | `{refactored_code, explanation}` |
| `final_answer` | Summarize findings | `{bug_type, bug_location, summary}` |

## 👁 Observation Space

Each observation contains:

| Field | Type | Description |
|---|---|---|
| `task_id` | `str` | Unique task identifier |
| `task_description` | `str` | What the agent should do |
| `code_snippet` | `str` | The buggy Python code |
| `expected_behavior` | `str` | Correct behavior description |
| `history` | `list[dict]` | Previous actions, rewards, feedback |

---

## 📝 Tasks (9 total)

### Easy (identify bug location + type)
| ID | Name | Bug Type |
|---|---|---|
| `easy_001` | off_by_one_range | Off-by-one error |
| `easy_002` | wrong_comparison_operator | Wrong operator |
| `easy_003` | missing_return | Missing return |

### Medium (fix bug and match expected output)
| ID | Name | Bug Type |
|---|---|---|
| `medium_001` | binary_search_fix | Boundary error |
| `medium_002` | flatten_nested_list | Logic error |
| `medium_003` | merge_sorted_arrays | Missing logic |

### Hard (refactor + optimize + explain)
| ID | Name | Bug Type |
|---|---|---|
| `hard_001` | memoized_fibonacci_refactor | Performance |
| `hard_002` | lru_cache_implementation | Logic error |
| `hard_003` | rate_limiter_refactor | Missing cleanup |

---

## 🏗 Project Structure

```
├── env/
│   ├── __init__.py
│   └── code_review_env.py      # Core environment (reset/step/state)
├── models/
│   ├── __init__.py
│   └── schemas.py              # Pydantic models
├── tasks/
│   ├── __init__.py
│   └── definitions.py          # 9 task definitions
├── graders/
│   ├── __init__.py
│   ├── base.py                 # Abstract grader
│   ├── easy_grader.py          # Bug identification scoring
│   ├── medium_grader.py        # Test-case execution scoring
│   └── hard_grader.py          # Quality + performance scoring
├── utils/
│   ├── __init__.py
│   └── helpers.py              # Code exec, similarity, heuristics
├── main.py                     # FastAPI server entry point
├── inference.py                # Baseline agent script
├── openenv.yaml                # OpenEnv manifest
├── Dockerfile                  # Container build
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🚀 Setup & Running

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized runs)

### Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your-api-key-here"

# Run API server
python main.py
```

### Docker

```bash
# Build
docker build -t code-review-env .

# Run server (validator-compatible)
docker run --rm \
  -p 7860:7860 \
  -e API_BASE_URL="https://api.openai.com/v1" \
  -e MODEL_NAME="gpt-4o-mini" \
  -e HF_TOKEN="your-api-key-here" \
  code-review-env
```

### Validate OpenEnv

```bash
openenv validate
```

### Inference efficiency (optional env vars)

Defaults match the original behavior (serial tasks, full prompt every step, HTTP timeouts enabled).

| Variable | Default | Purpose |
|----------|---------|---------|
| `INFERENCE_PARALLEL_TASKS` | off | Set `1` / `true` to run tasks in parallel; `[START]`…`[END]` blocks are printed in task order. |
| `INFERENCE_MAX_PARALLEL_WORKERS` | `4` | Thread pool size cap when parallel is on. |
| `INFERENCE_COMPACT_PROMPTS` | off | Set `1` / `true` to stop re-sending the full code block after the first user turn (code stays in chat history). |
| `INFERENCE_HTTP_TIMEOUT_SECONDS` | `600` | Total LLM HTTP timeout (seconds). Set `0` to use the SDK default (no explicit cap). |
| `INFERENCE_HTTP_CONNECT_TIMEOUT_SECONDS` | `30` | Connect timeout when a total timeout is set. |
| `INFERENCE_JSON_RETRY` | on | Set `0` / `false` to skip the extra LLM turn when the reply is not parseable JSON. |

**Revert to “known good” quickly:** unset the optional variables above (or remove them from the Space), then either stay on the same commit (defaults are conservative) or run `git revert <commit>` to roll back the change set entirely—usually under a minute plus your usual Space rebuild.

---

## 📊 Reward System

### Dense Per-Step Rewards

| Condition | Reward |
|---|---|
| Correct step toward solution | **+0.05 to +0.50** |
| Redundant / repeated action | **+0.05** (penalty) |
| Looping (same action twice) | **0.00** (strong penalty) |
| Wrong action for difficulty | **+0.05** (penalty) |

### Final Score

The final score is the **sum of all step rewards**, capped at 1.0.
This aligns the cumulative dense rewards with the grader's final assessment.

---

## 📈 Baseline Scores

| Difficulty | Random Agent | GPT-4o-mini | GPT-4o |
|---|---|---|---|
| Easy | ~0.10 | ~0.55 | ~0.75 |
| Medium | ~0.05 | ~0.45 | ~0.70 |
| Hard | ~0.03 | ~0.35 | ~0.60 |
| **Average** | **~0.06** | **~0.45** | **~0.68** |

*Scores are approximate and depend on prompt engineering.*

---

## 🔧 Constraints

- **Deterministic grading** — no randomness in scoring
- **Max 10 steps** per task
- **< 20 minutes** total runtime (inference / evaluation budget)
- **~2 vCPU, < 8 GB RAM** (typical judge/Space sizing)
- **Real-world bugs** — no toy problems

---

## 📜 Output Format

The inference script prints logs in this exact format:

```
[START] task=<task_name> env=code-review-assistant model=<model_name>
[STEP]  step=<n> action=<action_type> reward=<float> done=<true|false> error=<null|"quoted message">
[END] success=<true|false> steps=<n> score=<float> rewards=<comma-separated-floats>
```

Use two spaces after `[STEP]` to match the official sample. Use enough precision for `reward` and `score` (e.g. six decimals) so values strictly inside `(0, 1)` are not rounded to `0.00` or `1.00` in logs. The `error` field is `null` unless the environment sets `last_action_error` (e.g. looping or syntax feedback).

---

## 📄 License

MIT
