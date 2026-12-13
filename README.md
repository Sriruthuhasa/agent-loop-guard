# agent-loop-guard

Stop LLM agents that get stuck in tool-call loops, **before** the next wasted call runs.

Agent loops (ReAct, LangGraph, Claude tool use, Amazon Bedrock agents) sometimes get stuck.
The agent calls the same tool with the same arguments again and again, or bounces
between two tools (`search -> read -> search -> read ...`), or keeps retrying a tool
that keeps failing. Every one of those steps costs tokens, money and latency.

`LoopGuard` checks each planned tool call against four simple rules:

| Rule | Stops when |
|------|------------|
| `step_budget` | the run uses more than `max_steps` tool calls |
| `repeat` | the same tool + same args shows up more than `max_repeats` times in the last `window` calls |
| `cycle` | the last calls are the same 2..`max_cycle` call pattern repeated `cycle_rounds` times |
| `error_streak` | one tool fails `max_errors` times in a row |

Arguments are compared after canonical JSON (key order does not matter).

- Pure Python 3.9+, no dependencies
- Works with any agent framework: call it in your tool node or tool executor
- Replay finished traces to see where a run should have stopped

## Install

```bash
git clone https://github.com/Sriruthuhasa/agent-loop-guard
cd agent-loop-guard
pip install -e .
```

## Use inside an agent loop

```python
from agent_loop_guard import LoopGuard

guard = LoopGuard(max_steps=20, max_repeats=3, max_errors=3)

for tool_call in model_tool_calls():          # from your LLM response
    verdict = guard.check(tool_call.name, tool_call.input)
    if not verdict:
        # tell the model why, instead of running the tool again
        send_tool_result(tool_call.id, f"Stopped: {verdict.reason}. Try a different approach or answer now.")
        continue
    try:
        result = run_tool(tool_call.name, tool_call.input)
        guard.record_result(tool_call.name, error=False)
    except Exception as exc:
        guard.record_result(tool_call.name, error=True)
        result = f"error: {exc}"
    send_tool_result(tool_call.id, result)
```

Prefer exceptions? `guard.enforce(name, args)` raises `LoopDetected` with the verdict.

In LangGraph, keep one `LoopGuard` per thread and call it in your tool node; route to an
"answer now" node when the verdict is not ok.

## Replay a trace

One tool call per line (`{"tool": ..., "args": ..., "error": false}`):

```bash
python -m agent_loop_guard examples/stuck_trace.jsonl
```

```json
{
  "stopped": true,
  "at_index": 6,
  "rule": "cycle",
  "reason": "cycle read_page -> search_docs repeated 3 times",
  "calls": 9,
  "wasted_calls": 3
}
```

Exit code is `1` when the guard would have stopped the run, so it can fail a CI eval job.

## Tests

```bash
pip install pytest
python -m pytest -q
```

## License

MIT
