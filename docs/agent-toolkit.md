# Agent Toolkit Reference

> Last reviewed: 2026-12-16. Evaluated against this repo (local-llm: Python/bash scripts,
> llama.cpp service management, docs, GitHub remote) and the Cline setup.
>
> Integration status legend:
> - ✅ **Enabled MCP** — running in `cline_mcp_settings.json` (13 of 155 servers enabled as of 2026-12-16, third pass)
> - ➕ **Added 2026-12-16** — newly integrated
> - 🚫 **Disabled MCP** — present in config but `disabled: true` (re-enable on demand)
> - 🖥️ **CLI tool** — not an MCP; use via terminal (desktop-commander)
> - ⏭️ **Skipped** — documented, not integrated (reason given)

## 1. Codebase understanding & navigation

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Serena](https://github.com/oraios/serena) | MCP | ✅ Enabled | Semantic symbol search/edit via LSP. Best fit for this repo's Python scripts. Already in the keep-list. |
| [Repomix](https://github.com/yamadashy/repomix) | MCP + CLI | ➕ Added | Packs the repo into LLM-friendly context. Added as MCP 2026-12-16 (`npx -y repomix --mcp`); also usable as `npx repomix` CLI. Useful for sharing repo state with local models. |
| [Graphify](https://github.com/graphify-labs/graphify) | MCP | 🚫 Disabled | Hosted MCP requires OAuth (endpoint returns 401 unauthenticated). **Replaced by CodeGraphContext** (below) — same code-knowledge-graph capability, free, local, no login. Serena also covers symbol navigation. Config preserved; re-enable if a free Graphify tier with OAuth becomes attractive. |
| [CodeGraphContext](https://github.com/CodeGraphContext/CodeGraphContext) | MCP | ➕ Added | `cgc mcp start` (stdio), installed via `uv tool install codegraphcontext`; uses a local embedded Kuzu graph DB — no external server needed. Index a repo with `cgc index <path>` before querying. |
| [Sourcegraph](https://sourcegraph.com/) | Service | ⏭️ Skipped | Cross-repository search matters at org scale; overkill here. Note: `searching-sourcegraph` skill exists in `.clinerules/skills/` but is unused without access. |

## 2. Documentation & knowledge retrieval

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Context7](https://github.com/upstash/context7) | MCP | ✅ Enabled | Up-to-date library docs on demand. Zero-cost when unused (tool-call based). |
| [Microsoft Learn MCP](https://github.com/MicrosoftDocs/mcp) | MCP | 🚫 Disabled | Azure/.NET focus; not relevant to a llama.cpp/Python repo. |
| [DeepWiki](https://deepwiki.com/) | MCP | ✅ Enabled | Remote MCP at `https://mcp.deepwiki.com/mcp` — **no login required**: `initialize` and `tools/list` verified working keyless (HTTP 200, serverInfo `DeepWiki 4.0.2`). AI-generated docs/Q&A for any public GitHub repo (`ask_question` tool). |
| [Firecrawl](https://github.com/firecrawl/firecrawl) | MCP | ✅ Enabled | Enabled 2026-12-16 — **requires `FIRECRAWL_API_KEY`** in its env (currently empty); scraping tools will fail until a key from firecrawl.dev is set. |
| [Exa](https://github.com/exa-labs/exa-mcp-server) | MCP | 🚫 Disabled | Needs an API key; semantic search only. Enable if research-heavy sessions become common. |

## 3. Reasoning & task planning

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Sequential Thinking](https://github.com/modelcontextprotocol/servers) | MCP | ➕ Added | Added 2026-12-16 at user request (`npx -y @modelcontextprotocol/server-sequential-thinking`). Note: adds per-thought tool-call overhead; the model's native reasoning usually suffices — disable if sessions feel slower. |
| [Task Master](https://github.com/eyaltoledano/claude-task-master) | MCP | ➕ Added | `npx -y task-master-ai` with `TASK_MASTER_TOOLS=core` (7 tools, ~5k tokens instead of ~21k). **Requires an LLM API key** (`ANTHROPIC_API_KEY` env is currently empty) for task generation/parsing. |
| [Spec Kit](https://github.com/github/spec-kit) | CLI | ⏭️ Skipped | Spec-driven workflow; heavyweight for a single-maintainer repo. |
| [BMAD Method](https://github.com/bmad-code-org/BMAD-METHOD) | Framework | ⏭️ Skipped | Multi-agent dev workflow; same rationale as Spec Kit. |
| [OpenHands](https://github.com/All-Hands-AI/OpenHands) | Agent | ⏭️ Skipped | A full autonomous agent, not a tool for Cline's pipeline. |

## 4. Browser automation & UI testing

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Playwright MCP](https://github.com/microsoft/playwright-mcp) | MCP | ✅ Enabled | E2E/browser automation. |
| [Chrome DevTools MCP](https://github.com/ChromeDevTools/chrome-devtools-mcp) | MCP | ✅ Enabled | Console/performance inspection; complements Playwright. |
| [Browser Use](https://github.com/browser-use/browser-use) | Library | ⏭️ Skipped | Python library for autonomous browsing; overlaps Playwright MCP. |
| [Stagehand](https://github.com/browserbase/stagehand) | Library | ⏭️ Skipped | Same overlap; needs Browserbase account. |
| [Selenium](https://github.com/SeleniumHQ/selenium) | Library | ⏭️ Skipped | Legacy relative to Playwright; not used here. |

## 5. Debugging, monitoring & code quality

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Semgrep](https://github.com/semgrep/semgrep) | MCP + CLI | ✅ Enabled | CLI **v1.148.0** installed via `uv tool install semgrep==1.148.0` (pinned: latest 1.189.0 wheels need glibc ≥ 2.34, this machine has 2.31 → sdist fallback ships no `semgrep-core` binary; pipx is broken here). MCP entry re-enabled with absolute path `/home/masud/.local/bin/semgrep mcp` — verified working. Also usable as `semgrep scan`. |
| [Sentry MCP](https://github.com/getsentry/mcp-server) | MCP | 🚫 Disabled | Requires a Sentry account + project; none exists for this local repo, so it can't do anything useful. **Alternative if this repo is ever deployed:** GlitchTip (open-source, self-hosted, Sentry-SDK-compatible) or plain log files. Re-enable only when a real Sentry project exists. |
| [SonarQube](https://github.com/SonarSource/sonarqube) | MCP | 🚫 Disabled | Needs a SonarQube server; not applicable. |
| [Ruff](https://github.com/astral-sh/ruff) | CLI | 🖥️ Installed | Installed 2026-12-16 via `uv tool install ruff` → `~/.local/bin/ruff`. Not an MCP (no official ruff MCP); run `ruff check` / `ruff format` via terminal. |
| [Pyright](https://github.com/microsoft/pyright) | CLI | 🖥️ Not installed | Python type checker. Recommended: `npm i -g pyright` or `uv tool install pyright`. |
| [Gitleaks](https://github.com/gitleaks/gitleaks) | CLI | 🖥️ Not installed | Secret scanning. Recommended: install binary and add a pre-commit hook (`gitleaks protect --staged`). |

## 6. Git & development workflows

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [GitHub MCP](https://github.com/github/github-mcp-server) | MCP | ✅ Enabled | Repo remote is `github.com/abdullah-al-masud/local-llm`; issues/PRs operations available. |
| [GitLab MCP](https://github.com/modelcontextprotocol/servers) | MCP | 🚫 Disabled | No GitLab remote. |
| [Git Worktree](https://git-scm.com/docs/git-worktree) | CLI (git) | 🖥️ Available | Built into git; useful for parallel agent tasks — no install needed. |
| [Conventional Commits](https://www.conventionalcommits.org/) | Convention | ✅ In use | Enforced by `.clinerules/general-development-rules.md`. |
| [Pre-commit](https://github.com/pre-commit/pre-commit) | CLI | 🖥️ Not installed | Recommended alongside ruff/gitleaks: `pipx install pre-commit` + `.pre-commit-config.yaml`. |

## Summary of the 2026-12-16 integration

**Enabled MCP servers (13):** desktop-commander, context7, serena, github, playwright,
chrome-devtools, repomix, **sequential-thinking, task-master-ai, deepwiki,
codegraph-context, semgrep, firecrawl** (second pass added 8; third pass disabled
graphify + sentry → 13).

**Login-required servers → resolved:**
- `deepwiki` — **no login needed after all** (verified keyless `initialize`/`tools/list`, HTTP 200). Kept enabled.
- `graphify` — OAuth mandatory (401 unauthenticated). **Alternative: CodeGraphContext** (enabled, local, free) + Serena. Disabled.
- `sentry` — needs account + project; nothing to monitor in a local repo. **Alternative if deploying: GlitchTip** (self-hosted, open source). Disabled.

**Needs action to be useful:**
- `firecrawl` — set `FIRECRAWL_API_KEY` in its env (currently empty)
- `task-master-ai` — set `ANTHROPIC_API_KEY` (or another provider key) in its env

Everything else in `cline_mcp_settings.json` (142 servers) is set `disabled: true` —
configs preserved, so re-enabling is a one-flag change in Cline's MCP settings UI or
`~/.cline/data/settings/cline_mcp_settings.json` (backups: `cline_mcp_settings.json.bak-20261216`,
`.bak2-20261216`, `.bak3-20261216`).

**CLIs installed 2026-12-16:** ruff 0.17.7, semgrep 1.148.0 (pinned, see above),
codegraphcontext 0.6.15 (`cgc`) — all via `uv tool install`. Still available to install:
pyright, gitleaks, pre-commit + a `.pre-commit-config.yaml` wiring.