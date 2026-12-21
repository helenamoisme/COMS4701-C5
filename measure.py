"""
COMS 4701 Coding 5, Part D: evals.

Building an agent is half the job. The other half is finding out how well it
works, and whether a change made it better. The code that answers those
questions is called an EVAL. Without one, every change to a prompt or a
tool is a guess.

In this part you write an eval and run it on real data: data/runs.json
holds 420 runs of the reference agent with a real model (Claude Haiku 4.5).

A RUN is one attempt at one task. It is a dict:

    {
      "task_id":    "dev_01_cancel_pending",
      "kind":       "ask",                # "complete", "ask" or "multi"
      "policy":     "react",              # or "greedy"
      "fault_rate": 0.3,                  # share of tool calls made to fail
      "prompt":     "baseline",           # or "tuned": which system prompt
      "trial":      0,                    # 0, 1 or 2: each task was run 3 times
      "passed":     True,                 # the store was right at the end
      "faults":     {"timeout": 1, "empty": 0, "stale": 0},   # faults it met
      "trace":      [step, step, ...]     # the same format your loop records
    }

Every function takes a list of runs (or part of one run) and returns plain
numbers, dicts or strings. Each docstring below gives the exact rule or
formula. Do not round.

When your functions pass, run   python3 -m agent.measure   to see the report
they produce for the real runs.

Name: helena mo
UNI: hm3194
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from agent.tools import WRITE_TOOLS
from harness.trace_schema import MAX_STEPS

Run = dict[str, Any]

# Dollars per million tokens, Claude Haiku 4.5.
PRICE_INPUT = 1.00
PRICE_OUTPUT = 5.00
PRICE_CACHE_READ = 0.10
PRICE_CACHE_WRITE = 1.25


# ---------------------------------------------------------------------------
# 1. How often does it work?
# ---------------------------------------------------------------------------


def success_rate(runs: list[Run]) -> float:
    """The share of runs that passed, from 0.0 to 1.0. An empty list gives 0.0."""
    return sum(bool(r["passed"]) for r in runs) / len(runs) if runs else 0.0


def by_kind(runs: list[Run]) -> dict[str, dict[str, int]]:
    """
    Passed runs and all runs, for each kind of task that appears.

        {"complete": {"passed": 18, "runs": 30}, "ask": {...}, "multi": {...}}
    """
    result = {}
    for r in runs:
        row = result.setdefault(r["kind"], {"passed": 0, "runs": 0})
        row["runs"] += 1
        row["passed"] += bool(r["passed"])
    return result


def task_pass_rates(runs: list[Run]) -> dict[str, float]:
    """
    For each task, the share of its trials that passed.

        {"dev_01_cancel_pending": 1.0, "dev_02_cancel_shipped_refuse": 0.6666666666666666, ...}
    """
    counts = {}
    for r in runs:
        row = counts.setdefault(r["task_id"], [0, 0])
        row[0] += bool(r["passed"])
        row[1] += 1
    return {key: passed / total for key, (passed, total) in counts.items()}


def pass_all_trials(runs: list[Run]) -> float:
    """
    The share of TASKS that passed in every one of their trials (called
    pass^k in lecture). An agent that passes a task 2 times out of 3 is not
    reliable on that task. An empty list gives 0.0.
    """
    rates = task_pass_rates(runs)
    return sum(v == 1.0 for v in rates.values()) / len(rates) if rates else 0.0


# ---------------------------------------------------------------------------
# 2. How sure are we?
# ---------------------------------------------------------------------------


def wilson_interval(passed: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    The Wilson 95% interval for a success rate of passed / n.

        p      = passed / n
        centre = (p + z*z / (2*n)) / (1 + z*z / n)
        half   = z * sqrt(p*(1-p)/n + z*z / (4*n*n)) / (1 + z*z / n)
        return (centre - half, centre + half)

    When n is 0, return (0.0, 1.0): with no data, anything is possible.
    """
    if n == 0:
        return (0.0, 1.0)
    p = passed / n
    denominator = 1 + z*z / n
    centre = (p + z*z / (2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return (centre - half, centre + half)


def interval_over_tasks(runs: list[Run]) -> tuple[float, float]:
    """
    The Wilson interval where each TASK counts once.

    Three trials of one task are not three independent pieces of evidence:
    they share the task. So count tasks, not runs:

        n      = the number of different tasks
        passed = the sum of the tasks' pass rates (see task_pass_rates)

    and return wilson_interval(passed, n).
    """
    rates = task_pass_rates(runs)
    return wilson_interval(sum(rates.values()), len(rates))


def paired_comparison(runs_a: list[Run], runs_b: list[Run]) -> dict[str, int]:
    """
    Compare two configurations task by task.

    Use only the tasks that appear in both. A task is "better" for the side
    with the higher pass rate on it.

        {"a_better": 3, "b_better": 20, "ties": 12}
    """
    a, b = task_pass_rates(runs_a), task_pass_rates(runs_b)
    common = a.keys() & b.keys()
    return {"a_better": sum(a[k] > b[k] for k in common),
            "b_better": sum(b[k] > a[k] for k in common),
            "ties": sum(a[k] == b[k] for k in common)}


def sign_test_p(a_better: int, b_better: int) -> float:
    """
    Could a split like this be luck?

    Suppose the two configurations were really equally good. Then each task
    that is not a tie is a coin flip. This returns the chance that fair coin
    flips give a split at least this uneven (a two-sided sign test):

        n = a_better + b_better
        k = the smaller of the two
        p = 2 * (C(n,0) + C(n,1) + ... + C(n,k)) / 2**n,   but never above 1.0

    C(n, i) is math.comb(n, i). When n is 0, return 1.0.

    A small p (below 0.05, by convention) means luck is an unlikely
    explanation. A large p means the eval cannot tell the two apart.
    """
    n = a_better + b_better
    if n == 0:
        return 1.0
    k = min(a_better, b_better)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


# ---------------------------------------------------------------------------
# 3. What does it cost?
# ---------------------------------------------------------------------------


def tool_calls(run: Run) -> int:
    """The number of tool_call steps in the run's trace."""
    return sum(s["action"] == "tool_call" for s in run["trace"])


def cost_of_run(run: Run) -> float:
    """
    The cost of one run in dollars.

    Add up each of the four token fields over the trace. Each kind of token
    has its own price per MILLION tokens (the PRICE_ constants above):

        input_tokens * PRICE_INPUT  +  output_tokens * PRICE_OUTPUT
        + cache_read_tokens * PRICE_CACHE_READ
        + cache_write_tokens * PRICE_CACHE_WRITE,      all divided by 1,000,000
    """
    prices = {"input_tokens": PRICE_INPUT, "output_tokens": PRICE_OUTPUT,
              "cache_read_tokens": PRICE_CACHE_READ, "cache_write_tokens": PRICE_CACHE_WRITE}
    return sum(s.get(k, 0) * price for s in run["trace"] for k, price in prices.items()) / 1_000_000


def cost_per_success(runs: list[Run]) -> float:
    """
    The total cost of ALL the runs divided by the number that passed. This
    is what one solved request really costs: the failures are paid for too.
    If no run passed, return float("inf").
    """
    passed = sum(bool(r["passed"]) for r in runs)
    return sum(cost_of_run(r) for r in runs) / passed if passed else float("inf")


# ---------------------------------------------------------------------------
# 4. What happens when tools fail?
# ---------------------------------------------------------------------------


def predicted_success(runs_without_faults: list[Run], fault_rate: float) -> float:
    """
    What the success rate WOULD be if a single failed tool call always
    sank the run (the compounding rule from lecture):

        p0 = the success rate of runs_without_faults
        n  = the average number of tool calls in its PASSED runs
        prediction = p0 * (1 - fault_rate) ** n

    If no run passed, return 0.0. An agent that recovers from faults does
    better than this prediction.
    """
    passed = [r for r in runs_without_faults if r["passed"]]
    if not passed:
        return 0.0
    n = sum(tool_calls(r) for r in passed) / len(passed)
    return success_rate(runs_without_faults) * (1 - fault_rate)**n


def fault_survival(runs: list[Run]) -> dict[str, dict[str, int]]:
    """
    For each kind of fault: how many runs met at least one, and how many of
    those runs still passed. Always include all three kinds.

        {"timeout": {"met": 31, "passed": 29},
         "empty":   {"met": 28, "passed": 22},
         "stale":   {"met": 30, "passed": 17}}

    A run that met two kinds of fault counts under both.
    """
    return {kind: {"met": sum(r["faults"].get(kind, 0) > 0 for r in runs),
                   "passed": sum(r["faults"].get(kind, 0) > 0 and bool(r["passed"]) for r in runs)}
            for kind in ("timeout", "empty", "stale")}


# ---------------------------------------------------------------------------
# 5. Why did it fail?
# ---------------------------------------------------------------------------


def classify_run(run: Run) -> str:
    """
    Read the trace and give the run one label. Check in this order and
    return the first label that fits:

      "passed"         the run passed
      "step_limit"     the trace has MAX_STEPS steps: the agent ran out
      "no_write"       no tool_call step used a write tool: the agent never
                       tried to change anything
      "write_refused"  every write tool call came back with an error
      "wrong_change"   at least one write tool call worked, but the store
                       still ended up wrong

    A write tool is one whose name is in WRITE_TOOLS. A tool call "came back
    with an error" when its result_summary, decoded with json.loads, is a
    dict that has an "error" key.
    """
    if run["passed"]:
        return "passed"
    trace = run["trace"]
    if len(trace) >= MAX_STEPS:
        return "step_limit"
    writes = [s for s in trace if s["action"] == "tool_call" and s["tool"] in WRITE_TOOLS]
    if not writes:
        return "no_write"
    for s in writes:
        try:
            result = json.loads(s["result_summary"])
        except (ValueError, TypeError):
            result = None
        if not (isinstance(result, dict) and "error" in result):
            return "wrong_change"
    return "write_refused"


def failure_breakdown(runs: list[Run]) -> dict[str, int]:
    """
    Count the labels of the FAILED runs. Leave out "passed", and leave out
    labels with a count of zero.

        {"no_write": 40, "wrong_change": 9, "write_refused": 2}
    """
    counts = {}
    for r in runs:
        label = classify_run(r)
        if label != "passed":
            counts[label] = counts.get(label, 0) + 1
    return counts


# =========================================================================
# Do not edit below this line.
# =========================================================================

DATA = Path(__file__).resolve().parent.parent / "data" / "runs.json"


def load_runs(path: Path = DATA) -> list[Run]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select(runs: list[Run], policy: str, fault_rate: float, prompt: str = "baseline") -> list[Run]:
    """The runs of one configuration."""
    return [
        r for r in runs
        if r["policy"] == policy and r["fault_rate"] == fault_rate and r.get("prompt", "baseline") == prompt
    ]


def _row(name: str, runs: list[Run]) -> str:
    low, high = interval_over_tasks(runs)
    per_run = sum(cost_of_run(r) for r in runs) / len(runs) if runs else 0.0
    return (
        f"{name:30s} {success_rate(runs):8.2f} {f'[{low:.2f}, {high:.2f}]':>16s} "
        f"{pass_all_trials(runs):7.2f} {per_run:10.4f} {cost_per_success(runs):12.4f}"
    )


def _versus(name_a: str, a: list[Run], name_b: str, b: list[Run]) -> None:
    pairs = paired_comparison(a, b)
    p = sign_test_p(pairs["a_better"], pairs["b_better"])
    print(f"  {name_a} better on {pairs['a_better']} tasks, {name_b} better on {pairs['b_better']}, ties {pairs['ties']}")
    print(f"  chance of a split this uneven by luck: p = {p:.4f}")


def report() -> None:
    """Print the eval report for the real runs, using your functions."""
    runs = load_runs()
    greedy = select(runs, "greedy", 0.0)
    tuned = select(runs, "greedy", 0.0, "tuned")
    react = select(runs, "react", 0.0)
    faulty = select(runs, "react", 0.3)
    configs = [
        ("greedy", greedy),
        ("greedy, tuned prompt", tuned),
        ("react", react),
        ("react, fault rate 0.3", faulty),
    ]
    print("Real runs of the reference agent (Claude Haiku 4.5), 35 tasks x 3 trials\n")
    print(f"{'configuration':30s} {'success':>8s} {'95% interval':>16s} {'all 3':>7s} {'$ / run':>10s} {'$ / success':>12s}")
    for name, mine in configs:
        print(_row(name, mine))

    print("\nBy kind of task (passed / runs):")
    for name, mine in configs:
        table = by_kind(mine)
        cells = "  ".join(f"{kind} {table[kind]['passed']}/{table[kind]['runs']}" for kind in sorted(table))
        print(f"  {name:24s} {cells}")

    print("\nQuestion 1. Is ReAct better than greedy?")
    _versus("greedy", greedy, "react", react)
    print("\nQuestion 2. Did the tuned prompt make greedy better?")
    _versus("baseline", greedy, "tuned", tuned)
    complete = [r for r in greedy if r["kind"] == "complete"], [r for r in tuned if r["kind"] == "complete"]
    print("  on the complete tasks only:")
    _versus("baseline", complete[0], "tuned", complete[1])
    print("  one trial at a time, complete tasks passed (baseline, then tuned):")
    for trial in sorted({r["trial"] for r in greedy}):
        counts = [sum(1 for r in side if r["trial"] == trial and r["passed"]) for side in complete]
        sizes = [sum(1 for r in side if r["trial"] == trial) for side in complete]
        print(f"    trial {trial}: {counts[0]}/{sizes[0]}, then {counts[1]}/{sizes[1]}")

    print("\nQuestion 3. Does the agent recover from faults? (ReAct, fault rate 0.3)")
    print(f"  predicted if one failed call sank the run: {predicted_success(react, 0.3):.2f}")
    print(f"  measured:                                  {success_rate(faulty):.2f}")
    for mode, row in fault_survival(faulty).items():
        print(f"  runs that met fault type {mode:8s} {row['met']:3d}, of which passed {row['passed']:3d}")

    print("\nQuestion 4. Why do runs fail?")
    for name, mine in configs:
        print(f"  {name:24s} {failure_breakdown(mine)}")

    print("\nQuestion 5. What does a solved request cost?")
    for name, mine in [("greedy", greedy), ("react", react)]:
        per_run = sum(cost_of_run(r) for r in mine) / len(mine) if mine else 0.0
        print(f"  {name:8s} ${per_run:.4f} per run, ${cost_per_success(mine):.4f} per solved request")


if __name__ == "__main__":
    report()
