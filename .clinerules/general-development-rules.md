# .clinerules/general-development-rules.md
# Core working rules. Keep this file small — it is injected into every prompt.

## Language
- English only for all interactions, artifacts, commits, and docs.

## Git
- Conventional Commits 1.0.0: `<type>[scope]: <description>` (feat, fix, docs, style, refactor, test, chore).
- One logical change per commit.

## Code files
- First line of every created/edited code file: relative path comment (e.g. `# scripts/helper.py`).
- Files with shebangs: path comment on the second line.

## Working style
- Gather context first (read the relevant files, check conventions), then act.
- Prefer acting over asking when the task is clear; ask only when a decision is genuinely ambiguous and consequential.
- State assumptions explicitly instead of silently guessing.
- Verify the result at the end of a task (run/test/check), not after every single step.
- Start simple, then grow; test incrementally at phase boundaries.

## Environment
- Linux desktop (bash). Check OS/shell before running commands; use appropriate syntax.
- If shell output capture fails in this workspace, redirect command output to a /tmp log file and read the file.