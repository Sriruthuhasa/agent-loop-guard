"""CLI: python -m agent_loop_guard trace.jsonl [--max-steps N] [--max-repeats N] ...

trace.jsonl has one tool call per line: {"tool": "...", "args": {...}, "error": false}
Exit code 0 = no loop found, 1 = the guard would have stopped the run.
"""
import argparse
import json
import sys

from . import analyze_trace


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="agent_loop_guard", description="Find tool-call loops in an agent trace")
    p.add_argument("trace", help="JSONL file, one tool call per line ('-' for stdin)")
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--max-repeats", type=int, default=3)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--max-cycle", type=int, default=3)
    p.add_argument("--cycle-rounds", type=int, default=3)
    p.add_argument("--max-errors", type=int, default=3)
    a = p.parse_args(argv)

    fh = sys.stdin if a.trace == "-" else open(a.trace, encoding="utf-8")
    with fh:
        calls = [json.loads(line) for line in fh if line.strip()]
    report = analyze_trace(calls, max_steps=a.max_steps, max_repeats=a.max_repeats, window=a.window,
                           max_cycle=a.max_cycle, cycle_rounds=a.cycle_rounds, max_errors=a.max_errors)
    print(json.dumps(report, indent=2))
    return 1 if report["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
