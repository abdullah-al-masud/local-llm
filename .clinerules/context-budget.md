# .clinerules/context-budget.md
# Keep sessions lean (slim version).

## Budgets
- Command output: keep under ~50 lines; pipe long output through head/tail/grep, or redirect to /tmp/<task>-*.log and read only the needed range.
- File reads: search first, then read targeted ranges. Avoid whole-file reads over ~400 lines unless necessary.
- Never re-read a file already read this session.

## Checkpoints
- For tasks needing >5 tool calls, keep a short progress note (memory-bank/activeContext.md or /tmp/PROGRESS-<topic>.md): goal, plan, key facts, done/next.
- Append one small entry at phase boundaries — no large re-reads just to checkpoint.
- After compaction or a heavy session: re-read the checkpoint file instead of relying on conversation memory.