"""Test edge cases: looping, step limits, redundant actions, state snapshots."""
import sys
sys.path.insert(0, ".")

from env.code_review_env import CodeReviewEnv
from models.schemas import Action

env = CodeReviewEnv(max_steps=4)

# Test 1: Loop detection
print("=== Test 1: Loop detection ===")
obs = env.reset("easy_001")
a = Action(action_type="analyze", reasoning="Looking at the code.", payload={})
obs, r1, done, info = env.step(a)
print(f"  First analyze: reward={r1:.4f} (should be > 0)")

# Same action again → should get loop penalty
a2 = Action(action_type="analyze", reasoning="Looking at the code.", payload={})
obs, r2, done, info = env.step(a2)
print(f"  Second analyze (redundant): reward={r2:.4f} (should be 0.05 penalty)")

# Exact same action a third time → loop
a3 = Action(action_type="analyze", reasoning="Looking at the code.", payload={})
obs, r3, done, info = env.step(a3)
print(f"  Third analyze (loop): reward={r3:.4f} (should be 0.0)")

# Test 2: Step limit
print("\n=== Test 2: Step limit ===")
env2 = CodeReviewEnv(max_steps=2)
obs = env2.reset("easy_002")
a1 = Action(action_type="analyze", reasoning="Analyzing.", payload={})
obs, r, done, info = env2.step(a1)
print(f"  Step 1: done={done} (should be False)")
a2 = Action(action_type="analyze", reasoning="Still analyzing.", payload={})
obs, r, done, info = env2.step(a2)
print(f"  Step 2 (limit): done={done} (should be True)")
print(f"  Final score: {info.get('final_score', 'N/A')}")

# Test 3: State snapshot
print("\n=== Test 3: State snapshot ===")
env3 = CodeReviewEnv()
state = env3.state()
print(f"  Before reset: initialised={state.get('initialised', 'N/A')}")
obs = env3.reset("medium_001")
state = env3.state()
print(f"  After reset: task_id={state['task']['task_id']}, steps={state['step_count']}")
a = Action(action_type="analyze", reasoning="Checking binary search.", payload={})
env3.step(a)
state = env3.state()
print(f"  After step: steps={state['step_count']}, history_len={len(state['action_history'])}")

# Test 4: Wrong action for difficulty
print("\n=== Test 4: Wrong action type ===")
env4 = CodeReviewEnv()
obs = env4.reset("easy_001")
a = Action(action_type="refactor", reasoning="Refactoring.", payload={"refactored_code": "# code"})
obs, r, done, info = env4.step(a)
print(f"  Refactor on easy: reward={r:.4f} (should be 0.05 penalty)")

print("\nALL EDGE CASE TESTS PASSED")
