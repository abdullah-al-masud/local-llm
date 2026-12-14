<!-- .clinerules/context-budget.md -->
# Context Budget Protocol

Prevents large tasks from silently approaching the context window limit. Cline compacts (summarizes) the conversation near the limit, but compaction drops fine-grained tool output. If task state exists only in the conversation, progress is lost or duplicated. The model cannot read an exact token meter, so this protocol uses verifiable proxies: tool-call count, read volume, and output size.

## Budgets (per task)
- Checkpoint every 10 tool calls, or at each phase boundary, whichever comes first.
- Command output: keep raw output under ~50 lines. Pipe long output through `head`/`tail`/`grep`. If longer, redirect to `/tmp/<task>-*.log` and read only the needed range.
- File reads: search first, then read targeted ranges (`start_line`/`end_line`). Do not read whole files over ~400 lines unless necessary.
- Never re-read a file already read this session; rely on checkpoint notes instead.

## Checkpoint artifact (mandatory when a task needs >5 tool calls)
1. Before starting: create or append to `memory-bank/activeContext.md` (use `/tmp/PROGRESS-<topic>.md` for one-off investigations) with:
   - Goal and acceptance criteria
   - Plan (steps)
   - Key facts: file paths, commands, ports, PIDs, decisions
2. At each checkpoint: append a dated entry with Done / In Progress / Next / Key facts learned.
3. A checkpoint write must be one small append — never trigger large re-reads just to write a checkpoint.

## Degradation rules
- When the session is visibly heavy (many large reads, long transcript), stop new work and:
  1. Write a final checkpoint containing everything a fresh session would need.
  2. Tell the user the current state and suggest a fresh session that hands off via the checkpoint file.
- After compaction/summarization: re-read the checkpoint file before continuing, instead of relying on conversation memory.

## Terminal focus discipline
Each terminal call can pull the user's keyboard focus away from the chat into the terminal panel:
- Batch independent commands into a single call.
- For long-running or verbose commands, prefer `cmd > /tmp/x.log 2>&1` and read the file afterwards.
- Do not keep interactive foreground terminals open when a one-shot command suffices.