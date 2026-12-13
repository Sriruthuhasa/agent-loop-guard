import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent_loop_guard import LoopDetected, LoopGuard, analyze_trace, call_key

ROOT = Path(__file__).resolve().parents[1]


def test_call_key_ignores_arg_order():
    assert call_key("search", {"q": "x", "k": 5}) == call_key("search", {"k": 5, "q": "x"})
    assert call_key("search", {"q": "x"}) != call_key("search", {"q": "y"})
    assert call_key("a", None) != call_key("b", None)


def test_normal_run_passes():
    g = LoopGuard()
    for i in range(10):
        assert g.check("search", {"q": f"query {i}"}).ok
    assert g.steps == 10


def test_repeat_rule():
    g = LoopGuard(max_repeats=3)
    for _ in range(3):
        assert g.check("search", {"q": "same"})
    v = g.check("search", {"q": "same"})
    assert not v.ok and v.rule == "repeat"
    assert g.steps == 3  # blocked call is not counted


def test_repeat_rule_respects_window():
    g = LoopGuard(max_repeats=2, window=3, cycle_rounds=5)
    assert g.check("a", 1) and g.check("a", 1)
    assert g.check("b", 1) and g.check("c", 1)  # pushes old calls out of the window
    assert g.check("a", 1).ok


def test_cycle_rule_ping_pong():
    g = LoopGuard(max_repeats=10, cycle_rounds=3)
    seq = ["read", "write"] * 3
    results = [g.check(t, {"f": "x"}) for t in seq]
    assert all(r.ok for r in results[:-1])
    assert results[-1].rule == "cycle"
    assert "read -> write" in results[-1].reason


def test_cycle_rule_length_three():
    g = LoopGuard(max_repeats=10, max_cycle=3, cycle_rounds=2)
    seq = ["plan", "search", "summarize"] * 2
    results = [g.check(t) for t in seq]
    assert results[-1].rule == "cycle"


def test_step_budget():
    g = LoopGuard(max_steps=2)
    assert g.check("a", 1) and g.check("b", 2)
    v = g.check("c", 3)
    assert v.rule == "step_budget" and v.step == 3


def test_error_streak_and_reset_on_success():
    g = LoopGuard(max_errors=2, max_repeats=10)
    g.check("api", {"n": 1}); g.record_result("api", error=True)
    g.check("api", {"n": 2}); g.record_result("api", error=False)  # success resets
    g.check("api", {"n": 3}); g.record_result("api", error=True)
    assert g.check("api", {"n": 4}).ok
    g.record_result("api", error=True)
    v = g.check("api", {"n": 5})
    assert v.rule == "error_streak"


def test_enforce_raises():
    g = LoopGuard(max_steps=1)
    g.enforce("a")
    with pytest.raises(LoopDetected) as e:
        g.enforce("b")
    assert e.value.verdict.rule == "step_budget"


def test_reset():
    g = LoopGuard(max_steps=1)
    g.check("a")
    g.reset()
    assert g.check("a").ok


def test_bad_limits():
    with pytest.raises(ValueError):
        LoopGuard(max_steps=0)
    with pytest.raises(ValueError):
        LoopGuard(max_cycle=1)


def test_analyze_trace_reports_waste():
    calls = [{"tool": "search", "args": {"q": "a"}}] + [{"tool": "fetch", "args": {"url": "u"}}] * 6
    r = analyze_trace(calls, max_repeats=3)
    assert r["stopped"] and r["rule"] == "repeat"
    assert r["at_index"] == 4 and r["wasted_calls"] == 3
    assert r["tool_counts"] == {"search": 1, "fetch": 6}


def test_cli_on_example(tmp_path):
    out = subprocess.run([sys.executable, "-m", "agent_loop_guard", str(ROOT / "examples" / "stuck_trace.jsonl")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1
    assert json.loads(out.stdout)["rule"] == "cycle"
