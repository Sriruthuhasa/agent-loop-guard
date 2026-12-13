"""agent-loop-guard: stop LLM agents that are stuck in tool-call loops.

An agent loop (ReAct, LangGraph, Claude tool use, Bedrock agents) can get stuck:
it calls the same tool with the same arguments again and again, bounces between
two tools (A, B, A, B, ...), keeps retrying a tool that keeps failing, or simply
runs past its step budget. Each wasted step costs tokens, money and latency.

LoopGuard watches every tool call *before* it runs and returns a Verdict.
Pure Python 3.9+, no dependencies.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

__all__ = ["LoopGuard", "Verdict", "LoopDetected", "analyze_trace", "call_key"]
__version__ = "0.1.0"


def call_key(tool: str, args: Any = None) -> str:
    """Stable key for a tool call: same tool + same args (any key order) -> same key."""
    try:
        canon = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        canon = repr(args)
    digest = hashlib.sha1(canon.encode("utf-8")).hexdigest()[:12]
    return f"{tool}:{digest}"


@dataclass(frozen=True)
class Verdict:
    ok: bool
    rule: str = ""  # "", "step_budget", "repeat", "cycle", "error_streak"
    reason: str = ""
    step: int = 0

    def __bool__(self) -> bool:  # `if guard.check(...):` reads naturally
        return self.ok


class LoopDetected(RuntimeError):
    def __init__(self, verdict: Verdict):
        super().__init__(f"[{verdict.rule}] {verdict.reason}")
        self.verdict = verdict


@dataclass
class LoopGuard:
    """Checks each planned tool call against four simple rules.

    max_steps     total tool calls allowed in one run
    max_repeats   same tool + same args allowed this many times inside `window`
    window        how many recent calls the repeat rule looks at
    max_cycle     longest cycle length to look for (A,B,A,B is length 2)
    cycle_rounds  how many full rounds of a cycle count as a loop
    max_errors    same tool failing this many times in a row stops the run
    """

    max_steps: int = 25
    max_repeats: int = 3
    window: int = 8
    max_cycle: int = 3
    cycle_rounds: int = 3
    max_errors: int = 3
    steps: int = 0
    history: Deque[str] = field(default_factory=deque, repr=False)
    _errors: Dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if min(self.max_steps, self.max_repeats, self.window, self.cycle_rounds, self.max_errors) < 1:
            raise ValueError("all limits must be >= 1")
        if self.max_cycle < 2:
            raise ValueError("max_cycle must be >= 2")
        keep = max(self.window, self.max_cycle * self.cycle_rounds)
        self.history = deque(self.history, maxlen=keep)

    # -- main API ---------------------------------------------------------
    def check(self, tool: str, args: Any = None) -> Verdict:
        """Record a planned call and say whether the agent may run it."""
        step = self.steps + 1
        if step > self.max_steps:
            return Verdict(False, "step_budget", f"step budget of {self.max_steps} used up", step)
        if self._errors.get(tool, 0) >= self.max_errors:
            return Verdict(False, "error_streak",
                           f"{tool} failed {self._errors[tool]} times in a row", step)

        key = call_key(tool, args)
        recent = list(self.history)[-(self.window - 1):] if self.window > 1 else []
        seen = recent.count(key) + 1
        if seen > self.max_repeats:
            return Verdict(False, "repeat",
                           f"{tool} called {seen} times with the same args in the last {self.window} calls",
                           step)

        cycle = _find_cycle(list(self.history) + [key], self.max_cycle, self.cycle_rounds)
        if cycle:
            tools = " -> ".join(k.split(":", 1)[0] for k in cycle)
            return Verdict(False, "cycle", f"cycle {tools} repeated {self.cycle_rounds} times", step)

        self.steps = step
        self.history.append(key)
        return Verdict(True, step=step)

    def enforce(self, tool: str, args: Any = None) -> Verdict:
        """Like check(), but raises LoopDetected instead of returning a bad verdict."""
        verdict = self.check(tool, args)
        if not verdict.ok:
            raise LoopDetected(verdict)
        return verdict

    def record_result(self, tool: str, error: bool) -> None:
        """Tell the guard how the call went, so it can spot error streaks."""
        self._errors[tool] = self._errors.get(tool, 0) + 1 if error else 0

    def reset(self) -> None:
        self.steps = 0
        self.history.clear()
        self._errors.clear()


def _find_cycle(keys: List[str], max_len: int, rounds: int) -> Optional[Tuple[str, ...]]:
    """Return the repeating unit if the tail of `keys` is `rounds` copies of it.

    Units made of one key are left to the repeat rule; a unit must hold at
    least two different keys.
    """
    for size in range(2, max_len + 1):
        need = size * rounds
        if len(keys) < need:
            break
        tail = keys[-need:]
        unit = tuple(tail[:size])
        if len(set(unit)) < 2:
            continue
        if all(tuple(tail[i:i + size]) == unit for i in range(0, need, size)):
            return unit
    return None


def analyze_trace(calls: Iterable[Dict[str, Any]], **limits: Any) -> Dict[str, Any]:
    """Replay a finished agent trace and report where a guard would have stopped it.

    Each call is a dict like {"tool": "search", "args": {...}, "error": false}.
    """
    guard = LoopGuard(**limits)
    calls = list(calls)
    tool_counts = Counter(str(c.get("tool", "?")) for c in calls)
    for i, call in enumerate(calls):
        tool = str(call.get("tool", "?"))
        verdict = guard.check(tool, call.get("args"))
        if not verdict.ok:
            return {"stopped": True, "at_index": i, "rule": verdict.rule, "reason": verdict.reason,
                    "calls": len(calls), "wasted_calls": len(calls) - i,
                    "tool_counts": dict(tool_counts)}
        guard.record_result(tool, bool(call.get("error", False)))
    return {"stopped": False, "at_index": None, "rule": "", "reason": "",
            "calls": len(calls), "wasted_calls": 0, "tool_counts": dict(tool_counts)}
