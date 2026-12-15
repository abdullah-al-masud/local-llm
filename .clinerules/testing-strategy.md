# .clinerules/testing-strategy.md
# Testing policy (slim version).

## When to write tests
- When the user asks for tests, OR
- When modifying core logic (parsing, benchmark math, data transformations, config resolution).
- Do NOT auto-generate tests for docs, one-off scripts, glue code, or trivial changes.

## How
- Follow the framework already used in the repo; do not introduce new test frameworks.
- Match existing naming/structure conventions.
- Cover: happy path, key edge cases, and error paths of the changed logic.
- Bug fixes to core logic get a regression test when practical.
- Validate tests actually run (execute them) before declaring done.

## Coverage
- No coverage targets unless requested. Prefer meaningful assertions over metric chasing.