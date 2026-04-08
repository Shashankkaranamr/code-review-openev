"""Task definitions – real-world Python bugs at Easy / Medium / Hard levels.

Each task is a ``TaskDefinition`` with all the metadata the graders need
to score agent actions deterministically.
"""

from __future__ import annotations

import textwrap
from typing import Dict, List

from models.schemas import DifficultyLevel, TaskDefinition, TestCase

# ── Easy Tasks ──────────────────────────────────────────────────────────────

EASY_TASKS: List[TaskDefinition] = [
    TaskDefinition(
        task_id="easy_001",
        task_name="off_by_one_range",
        difficulty=DifficultyLevel.EASY,
        description=(
            "The function is supposed to return the sum of numbers from 1 to n "
            "(inclusive), but it has an off-by-one error in the range call."
        ),
        code_snippet=textwrap.dedent("""\
            def sum_1_to_n(n):
                total = 0
                for i in range(1, n):  # bug: should be range(1, n+1)
                    total += i
                return total
        """),
        expected_behavior="sum_1_to_n(5) should return 15 (1+2+3+4+5).",
        bug_type="off-by-one",
        bug_location="line 3",
        correct_fix="range(1, n + 1)",
        hints=["Check the upper bound of the range() call."],
    ),
    TaskDefinition(
        task_id="easy_002",
        task_name="wrong_comparison_operator",
        difficulty=DifficultyLevel.EASY,
        description=(
            "The function should return the maximum value in a list, but uses "
            "the wrong comparison operator."
        ),
        code_snippet=textwrap.dedent("""\
            def find_max(lst):
                if not lst:
                    return None
                max_val = lst[0]
                for val in lst[1:]:
                    if val < max_val:  # bug: should be >
                        max_val = val
                return max_val
        """),
        expected_behavior="find_max([3, 1, 4, 1, 5]) should return 5.",
        bug_type="wrong-operator",
        bug_location="line 6",
        correct_fix="if val > max_val:",
        hints=["Look at the comparison inside the loop."],
    ),
    TaskDefinition(
        task_id="easy_003",
        task_name="missing_return",
        difficulty=DifficultyLevel.EASY,
        description=(
            "The function checks whether a string is a palindrome but forgets "
            "to return the result."
        ),
        code_snippet=textwrap.dedent("""\
            def is_palindrome(s):
                cleaned = s.lower().replace(' ', '')
                result = cleaned == cleaned[::-1]
                # bug: missing return statement
        """),
        expected_behavior="is_palindrome('racecar') should return True.",
        bug_type="missing-return",
        bug_location="line 4",
        correct_fix="return result",
        hints=["The function computes the answer but never gives it back."],
    ),
]

# ── Medium Tasks ────────────────────────────────────────────────────────────

MEDIUM_TASKS: List[TaskDefinition] = [
    TaskDefinition(
        task_id="medium_001",
        task_name="binary_search_fix",
        difficulty=DifficultyLevel.MEDIUM,
        description=(
            "This binary search implementation has two bugs: the midpoint "
            "calculation can overflow for very large lists, and the boundary "
            "updates are incorrect causing infinite loops."
        ),
        code_snippet=textwrap.dedent("""\
            def binary_search(arr, target):
                low = 0
                high = len(arr) - 1
                while low <= high:
                    mid = (low + high) // 2  # potential overflow in other languages
                    if arr[mid] == target:
                        return mid
                    elif arr[mid] < target:
                        low = mid  # bug: should be mid + 1
                    else:
                        high = mid  # bug: should be mid - 1
                return -1
        """),
        expected_behavior="binary_search([1,2,3,4,5,6,7,8,9,10], 7) should return 6.",
        bug_type="boundary-error",
        bug_location="lines 9 and 11",
        correct_fix=textwrap.dedent("""\
            def binary_search(arr, target):
                low = 0
                high = len(arr) - 1
                while low <= high:
                    mid = low + (high - low) // 2
                    if arr[mid] == target:
                        return mid
                    elif arr[mid] < target:
                        low = mid + 1
                    else:
                        high = mid - 1
                return -1
        """),
        test_cases=[
            TestCase(input="[1,2,3,4,5,6,7,8,9,10], 7", expected_output="6"),
            TestCase(input="[1,2,3,4,5], 1", expected_output="0"),
            TestCase(input="[1,2,3,4,5], 5", expected_output="4"),
            TestCase(input="[1,2,3,4,5], 6", expected_output="-1"),
            TestCase(input="[], 1", expected_output="-1"),
        ],
        hints=[
            "Boundary updates must exclude the midpoint.",
            "Use low + (high - low) // 2 to avoid overflow.",
        ],
    ),
    TaskDefinition(
        task_id="medium_002",
        task_name="flatten_nested_list",
        difficulty=DifficultyLevel.MEDIUM,
        description=(
            "This recursive function should flatten arbitrarily nested lists "
            "but has a bug in the base-case check and the recursive call."
        ),
        code_snippet=textwrap.dedent("""\
            def flatten(lst):
                result = []
                for item in lst:
                    if type(item) == list:  # bug: should use isinstance
                        result.append(flatten(item))  # bug: should extend
                    else:
                        result.append(item)
                return result
        """),
        expected_behavior="flatten([1, [2, [3, 4], 5], 6]) should return [1, 2, 3, 4, 5, 6].",
        bug_type="logic-error",
        bug_location="lines 4 and 5",
        correct_fix=textwrap.dedent("""\
            def flatten(lst):
                result = []
                for item in lst:
                    if isinstance(item, list):
                        result.extend(flatten(item))
                    else:
                        result.append(item)
                return result
        """),
        test_cases=[
            TestCase(input="[1, [2, [3, 4], 5], 6]", expected_output="[1, 2, 3, 4, 5, 6]"),
            TestCase(input="[[1, 2], [3, [4, 5]]]", expected_output="[1, 2, 3, 4, 5]"),
            TestCase(input="[1, 2, 3]", expected_output="[1, 2, 3]"),
            TestCase(input="[]", expected_output="[]"),
        ],
        hints=[
            "isinstance() is more Pythonic than type() == ...",
            "Think about append vs extend.",
        ],
    ),
    TaskDefinition(
        task_id="medium_003",
        task_name="merge_sorted_arrays",
        difficulty=DifficultyLevel.MEDIUM,
        description=(
            "This function should merge two sorted arrays into one sorted array "
            "but has bugs in index handling and the final merge of remaining elements."
        ),
        code_snippet=textwrap.dedent("""\
            def merge_sorted(a, b):
                result = []
                i = j = 0
                while i < len(a) and j < len(b):
                    if a[i] <= b[j]:
                        result.append(a[i])
                        i += 1
                    else:
                        result.append(b[j])
                        j += 1
                # bug: only appends remaining of a, forgets b
                result.extend(a[i:])
                return result
        """),
        expected_behavior="merge_sorted([1,3,5], [2,4,6]) should return [1,2,3,4,5,6].",
        bug_type="missing-logic",
        bug_location="line 12-13",
        correct_fix=textwrap.dedent("""\
            def merge_sorted(a, b):
                result = []
                i = j = 0
                while i < len(a) and j < len(b):
                    if a[i] <= b[j]:
                        result.append(a[i])
                        i += 1
                    else:
                        result.append(b[j])
                        j += 1
                result.extend(a[i:])
                result.extend(b[j:])
                return result
        """),
        test_cases=[
            TestCase(input="[1,3,5], [2,4,6]", expected_output="[1, 2, 3, 4, 5, 6]"),
            TestCase(input="[1,2,3], []", expected_output="[1, 2, 3]"),
            TestCase(input="[], [4,5,6]", expected_output="[4, 5, 6]"),
            TestCase(input="[1], [2]", expected_output="[1, 2]"),
        ],
        hints=[
            "After the while loop, there may be leftover elements in BOTH arrays."
        ],
    ),
]

# ── Hard Tasks ──────────────────────────────────────────────────────────────

HARD_TASKS: List[TaskDefinition] = [
    TaskDefinition(
        task_id="hard_001",
        task_name="memoized_fibonacci_refactor",
        difficulty=DifficultyLevel.HARD,
        description=(
            "The function computes Fibonacci numbers using naive recursion, "
            "leading to exponential time complexity. Fix correctness bugs, "
            "refactor to use memoization or iteration, add type hints, and "
            "explain the optimization."
        ),
        code_snippet=textwrap.dedent("""\
            def fibonacci(n):
                if n <= 0:
                    return 0
                if n == 1:
                    return 1
                return fibonacci(n - 1) + fibonacci(n - 2)
        """),
        expected_behavior=(
            "fibonacci(10) should return 55, fibonacci(30) should return 832040, "
            "and run in O(n) time."
        ),
        bug_type="performance",
        bug_location="entire function (exponential time)",
        correct_fix=textwrap.dedent("""\
            def fibonacci(n: int) -> int:
                if n <= 0:
                    return 0
                if n == 1:
                    return 1
                a, b = 0, 1
                for _ in range(2, n + 1):
                    a, b = b, a + b
                return b
        """),
        optimal_solution=textwrap.dedent("""\
            def fibonacci(n: int) -> int:
                \"\"\"Compute the n-th Fibonacci number in O(n) time and O(1) space.\"\"\"
                if n <= 0:
                    return 0
                if n == 1:
                    return 1
                a, b = 0, 1
                for _ in range(2, n + 1):
                    a, b = b, a + b
                return b
        """),
        test_cases=[
            TestCase(input="0", expected_output="0"),
            TestCase(input="1", expected_output="1"),
            TestCase(input="10", expected_output="55"),
            TestCase(input="30", expected_output="832040"),
        ],
        performance_notes="Must run in O(n) time. Naive recursion is O(2^n).",
        hints=[
            "Memoization or bottom-up iteration removes redundant computation.",
            "Add type hints for production readiness.",
        ],
    ),
    TaskDefinition(
        task_id="hard_002",
        task_name="lru_cache_implementation",
        difficulty=DifficultyLevel.HARD,
        description=(
            "Implement a correct and optimized LRU cache. The current "
            "implementation uses a plain dict and has bugs in eviction logic "
            "and capacity handling. Refactor to use OrderedDict or a "
            "doubly-linked list, add type hints, and explain design choices."
        ),
        code_snippet=textwrap.dedent("""\
            class LRUCache:
                def __init__(self, capacity):
                    self.capacity = capacity
                    self.cache = {}

                def get(self, key):
                    if key in self.cache:
                        return self.cache[key]
                    return -1

                def put(self, key, value):
                    self.cache[key] = value
                    if len(self.cache) > self.capacity:
                        # bug: removes arbitrary key, not least recently used
                        first_key = list(self.cache.keys())[0]
                        del self.cache[first_key]
        """),
        expected_behavior=(
            "LRU cache with correct eviction: get() should update recency, "
            "put() should evict the least-recently-used item when over capacity."
        ),
        bug_type="logic-error",
        bug_location="get() does not update recency; put() eviction is wrong",
        correct_fix=textwrap.dedent("""\
            from collections import OrderedDict

            class LRUCache:
                def __init__(self, capacity: int) -> None:
                    self.capacity: int = capacity
                    self.cache: OrderedDict = OrderedDict()

                def get(self, key: int) -> int:
                    if key in self.cache:
                        self.cache.move_to_end(key)
                        return self.cache[key]
                    return -1

                def put(self, key: int, value: int) -> None:
                    if key in self.cache:
                        self.cache.move_to_end(key)
                    self.cache[key] = value
                    if len(self.cache) > self.capacity:
                        self.cache.popitem(last=False)
        """),
        optimal_solution=textwrap.dedent("""\
            from collections import OrderedDict
            from typing import Optional

            class LRUCache:
                \"\"\"Least-Recently-Used cache with O(1) get and put operations.\"\"\"

                def __init__(self, capacity: int) -> None:
                    self.capacity: int = capacity
                    self.cache: OrderedDict[int, int] = OrderedDict()

                def get(self, key: int) -> int:
                    if key in self.cache:
                        self.cache.move_to_end(key)
                        return self.cache[key]
                    return -1

                def put(self, key: int, value: int) -> None:
                    if key in self.cache:
                        self.cache.move_to_end(key)
                    self.cache[key] = value
                    if len(self.cache) > self.capacity:
                        self.cache.popitem(last=False)
        """),
        test_cases=[
            TestCase(
                input="cache=LRUCache(2); cache.put(1,1); cache.put(2,2); cache.get(1)",
                expected_output="1",
            ),
            TestCase(
                input="cache=LRUCache(2); cache.put(1,1); cache.put(2,2); cache.put(3,3); cache.get(2)",
                expected_output="2",
            ),
            TestCase(
                input="cache=LRUCache(2); cache.put(1,1); cache.put(2,2); cache.put(3,3); cache.get(1)",
                expected_output="-1",
            ),
        ],
        performance_notes="get and put must be O(1) amortized.",
        hints=[
            "OrderedDict provides O(1) move_to_end and popitem.",
            "Always update recency on both get() and put().",
        ],
    ),
    TaskDefinition(
        task_id="hard_003",
        task_name="rate_limiter_refactor",
        difficulty=DifficultyLevel.HARD,
        description=(
            "This rate limiter uses a naive list-based approach that is O(n) "
            "per request. It also has a bug where expired timestamps are never "
            "cleaned. Refactor to use collections.deque for O(1) amortized "
            "operations, add type hints, and explain the sliding window approach."
        ),
        code_snippet=textwrap.dedent("""\
            import time

            class RateLimiter:
                def __init__(self, max_requests, window_seconds):
                    self.max_requests = max_requests
                    self.window = window_seconds
                    self.requests = []  # stores timestamps

                def allow_request(self):
                    now = time.time()
                    # bug: never removes old timestamps
                    self.requests.append(now)
                    return len(self.requests) <= self.max_requests
        """),
        expected_behavior=(
            "Rate limiter that correctly allows max_requests within the "
            "sliding window, pruning expired timestamps efficiently."
        ),
        bug_type="missing-cleanup",
        bug_location="allow_request() never prunes old entries",
        correct_fix=textwrap.dedent("""\
            import time
            from collections import deque

            class RateLimiter:
                def __init__(self, max_requests: int, window_seconds: float) -> None:
                    self.max_requests: int = max_requests
                    self.window: float = window_seconds
                    self.requests: deque = deque()

                def allow_request(self) -> bool:
                    now = time.time()
                    while self.requests and now - self.requests[0] > self.window:
                        self.requests.popleft()
                    if len(self.requests) < self.max_requests:
                        self.requests.append(now)
                        return True
                    return False
        """),
        optimal_solution=textwrap.dedent("""\
            import time
            from collections import deque
            from typing import Optional

            class RateLimiter:
                \"\"\"Sliding-window rate limiter with O(1) amortized allow_request().

                Uses a deque of timestamps.  Old timestamps are pruned from the
                left on every call, keeping the window accurate.
                \"\"\"

                def __init__(self, max_requests: int, window_seconds: float) -> None:
                    self.max_requests: int = max_requests
                    self.window: float = window_seconds
                    self.requests: deque[float] = deque()

                def allow_request(self, timestamp: Optional[float] = None) -> bool:
                    now = timestamp if timestamp is not None else time.time()
                    while self.requests and now - self.requests[0] > self.window:
                        self.requests.popleft()
                    if len(self.requests) < self.max_requests:
                        self.requests.append(now)
                        return True
                    return False
        """),
        test_cases=[
            TestCase(input="rl=RateLimiter(3,1.0); [rl.allow_request() for _ in range(4)]",
                     expected_output="[True, True, True, False]"),
        ],
        performance_notes="O(1) amortized per call using deque.",
        hints=[
            "deque.popleft() is O(1) vs list.pop(0) which is O(n).",
            "Prune timestamps older than now - window before counting.",
        ],
    ),
]

# ── Registry ────────────────────────────────────────────────────────────────



TASK_REGISTRY: Dict[str, TaskDefinition] = {}
for _task in EASY_TASKS + MEDIUM_TASKS + HARD_TASKS:
    TASK_REGISTRY[_task.task_id] = _task


def get_task(task_id: str) -> TaskDefinition:
    """Retrieve a task by its ID.  Raises KeyError if not found."""
    return TASK_REGISTRY[task_id]


def get_all_tasks() -> List[TaskDefinition]:
    """Return all registered tasks in order."""
    return list(TASK_REGISTRY.values())
