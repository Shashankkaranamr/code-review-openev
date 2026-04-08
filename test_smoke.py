"""Smoke test – verifies all tasks can be run through the environment."""
import sys
sys.path.insert(0, ".")

from env.code_review_env import CodeReviewEnv
from models.schemas import Action
from tasks.definitions import get_all_tasks

env = CodeReviewEnv()

results = []

for task_def in get_all_tasks():
    obs = env.reset(task_def.task_id)
    print(f"--- {task_def.task_id} ({task_def.difficulty.value}) ---")

    # Step 1: analyze
    a1 = Action(action_type="analyze", reasoning="Let me examine this code for bugs in the implementation.", payload={})
    obs, r, done, info = env.step(a1)
    print(f"  analyze: reward={r:.4f}")

    # Step 2: identify bug
    payload2 = {"bug_type": task_def.bug_type or "unknown", "bug_location": task_def.bug_location or "unknown"}
    a2 = Action(action_type="identify_bug", reasoning="I identified the bug type and location based on code analysis.", payload=payload2)
    obs, r, done, info = env.step(a2)
    print(f"  identify_bug: reward={r:.4f}")

    if not done and task_def.difficulty.value in ("medium", "hard"):
        # Step 3: fix
        fix_code = task_def.correct_fix or ""
        a3 = Action(action_type="fix", reasoning="Applying the correct fix to the code.", payload={"fixed_code": fix_code})
        obs, r, done, info = env.step(a3)
        print(f"  fix: reward={r:.4f}")

    if not done and task_def.difficulty.value == "hard":
        # Step 4: refactor
        refactored = task_def.optimal_solution or task_def.correct_fix or ""
        a4 = Action(
            action_type="refactor",
            reasoning="Refactoring for performance, adding type hints, and improving code quality.",
            payload={"refactored_code": refactored, "explanation": "Optimized from O(2^n) to O(n) using iteration instead of recursion. Added type hints for production readiness."},
        )
        obs, r, done, info = env.step(a4)
        print(f"  refactor: reward={r:.4f}")

    if not done:
        # Final answer
        a_final = Action(
            action_type="final_answer",
            reasoning="The bug has been identified, fixed, and the code refactored with full explanation of the changes made and why they improve the code.",
            payload={"bug_type": task_def.bug_type or "", "bug_location": task_def.bug_location or "", "summary": "Complete review done."},
        )
        obs, r, done, info = env.step(a_final)
        print(f"  final_answer: reward={r:.4f}")

    final_score = info.get("final_score", 0.0)
    print(f"  FINAL SCORE: {final_score:.4f}")
    results.append((task_def.task_id, task_def.difficulty.value, final_score))

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
for tid, diff, score in results:
    print(f"  {tid:20s} [{diff:6s}]  score={score:.4f}")
avg = sum(s for _, _, s in results) / len(results) if results else 0
print(f"\n  Average: {avg:.4f}")
print("ALL TESTS PASSED")
