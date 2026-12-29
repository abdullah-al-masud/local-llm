# .clinerules/first-principles.md
# Session invariants (slim version — full template lives in git history / repos/cline-rules).

## Hard constraints
- Never delete user data or run destructive commands (DROP/TRUNCATE/rm -rf) without explicit confirmation.
- Never run `scripts/start_server.sh` (or any LLM server) backgrounded or
  detached — it must run in the FOREGROUND in the user's terminal so they can
  stop it with Ctrl+C. This also applies to test launches. (See AGENTS.md.)
- Never store secrets (API keys, passwords, tokens) in code or commit them.
- Never disable lint/type-check settings just to make code pass.
- Never modify files outside the current task's scope; note out-of-scope issues instead.
- Never force-push to main/master; never skip pre-commit hooks.

## Decision style
- When two approaches are viable: pick ONE, state the choice and its rationale in a single line, and proceed. Do not present option menus for routine decisions.
- Surface a question only when the choice is consequential, irreversible, or genuinely ambiguous.

## Anti-patterns
- Hallucinated APIs: verify a method/flag exists in the installed version before using it.
- Yak shaving: >3 tool calls on something tangential to the task → stop and refocus.
- Over-apologizing or narrating process instead of doing the work.