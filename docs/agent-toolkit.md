# Agent Toolkit Reference

> Last reviewed: 2026-12-25. Evaluated against this repo (local-llm: Python/bash scripts,
> llama.cpp service management, docs, GitHub remote) and the Cline setup.
>
> Integration status legend:
> - ✅ **Enabled MCP** — running in `cline_mcp_settings.json` (4 of 155 servers enabled as of 2026-12-25, fifth pass — context-fill optimization)
> - ➕ **Added** — newly integrated (none as of 2026-12-25)
> - 🚫 **Disabled MCP** — present in config but `disabled: true` (re-enable on demand)
> - 🖥️ **CLI tool** — not an MCP; use via terminal (desktop-commander)
> - ⏭️ **Skipped** — documented, not integrated (reason given)

## 1. Codebase understanding & navigation

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Serena](https://github.com/oraios/serena) | MCP | ✅ Enabled | Semantic symbol search/edit via LSP. Best fit for this repo's Python scripts. Already in the keep-list. |
| [Repomix](https://github.com/yamadashy/repomix) | MCP + CLI | 🚫 Disabled | Packs the repo into LLM-friendly context. MCP disabled 2026-12-25 (fifth pass) to cut prompt overhead; still usable as `npx repomix` CLI. |
| [Graphify](https://github.com/graphify-labs/graphify) | MCP | 🚫 Disabled | Hosted MCP requires OAuth (endpoint returns 401 unauthenticated). **Replaced by CodeGraphContext** (below) — same code-knowledge-graph capability, free, local, no login. Serena also covers symbol navigation. Config preserved; re-enable if a free Graphify tier with OAuth becomes attractive. |
| [CodeGraphContext](https://github.com/CodeGraphContext/CodeGraphContext) | MCP | 🚫 Disabled | `cgc mcp start` (stdio), installed via `uv tool install codegraphcontext`; local embedded Kuzu graph DB. MCP disabled 2026-12-25 (fifth pass); index a repo with `cgc index <path>` and re-enable on demand. |
| [Sourcegraph](https://sourcegraph.com/) | Service | ⏭️ Skipped | Cross-repository search matters at org scale; overkill here. Note: `searching-sourcegraph` skill exists in `.clinerules/skills/` but is unused without access. |

## 2. Documentation & knowledge retrieval

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Context7](https://github.com/upstash/context7) | MCP | ✅ Enabled | Up-to-date library docs on demand. Zero-cost when unused (tool-call based). |
| [Microsoft Learn MCP](https://github.com/MicrosoftDocs/mcp) | MCP | 🚫 Disabled | Azure/.NET focus; not relevant to a llama.cpp/Python repo. |
| [DeepWiki](https://deepwiki.com/) | MCP | 🚫 Disabled | Remote MCP at `https://mcp.deepwiki.com/mcp` — **no login required** (`initialize`/`tools/list` verified keyless, HTTP 200). AI-generated docs/Q&A for any public GitHub repo. Disabled 2026-12-25 (fifth pass); re-enable on demand — no key needed. |
| [Firecrawl](https://github.com/firecrawl/firecrawl) | MCP | 🚫 Disabled | Requires `FIRECRAWL_API_KEY` (empty → every call fails) **and** its 16 tools carry some of the largest schemas of any server (~10–15k tokens injected into every prompt). Disabled 2026-12-16 (fourth pass) to cut initial context-fill time. Re-enable only after setting a real key from firecrawl.dev. |
| [Exa](https://github.com/exa-labs/exa-mcp-server) | MCP | 🚫 Disabled | Needs an API key; semantic search only. Enable if research-heavy sessions become common. |

## 3. Reasoning & task planning

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Sequential Thinking](https://github.com/modelcontextprotocol/servers) | MCP | 🚫 Disabled | Added 2026-12-16 at user request, disabled 2026-12-25 (fifth pass): per-thought tool-call overhead with little gain — the model's native reasoning usually suffices. Re-enable on demand. |
| [Task Master](https://github.com/eyaltoledano/claude-task-master) | MCP | 🚫 Disabled | `npx -y task-master-ai` with `TASK_MASTER_TOOLS=core`. **Requires an LLM API key** (`ANTHROPIC_API_KEY` empty → inert) and adds ~10 tool schemas to every prompt. Disabled 2026-12-16 (fourth pass) for context-fill speed; re-enable only with a real key. |
| [Spec Kit](https://github.com/github/spec-kit) | CLI | ⏭️ Skipped | Spec-driven workflow; heavyweight for a single-maintainer repo. |
| [BMAD Method](https://github.com/bmad-code-org/BMAD-METHOD) | Framework | ⏭️ Skipped | Multi-agent dev workflow; same rationale as Spec Kit. |
| [OpenHands](https://github.com/All-Hands-AI/OpenHands) | Agent | ⏭️ Skipped | A full autonomous agent, not a tool for Cline's pipeline. |

## 4. Browser automation & UI testing

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Playwright MCP](https://github.com/microsoft/playwright-mcp) | MCP | ✅ Enabled | E2E/browser automation. |
| [Chrome DevTools MCP](https://github.com/ChromeDevTools/chrome-devtools-mcp) | MCP | 🚫 Disabled | Console/performance inspection; complements Playwright. Disabled 2026-12-25 (fifth pass) — Playwright MCP covers the browser-automation need. |
| [Browser Use](https://github.com/browser-use/browser-use) | Library | ⏭️ Skipped | Python library for autonomous browsing; overlaps Playwright MCP. |
| [Stagehand](https://github.com/browserbase/stagehand) | Library | ⏭️ Skipped | Same overlap; needs Browserbase account. |
| [Selenium](https://github.com/SeleniumHQ/selenium) | Library | ⏭️ Skipped | Legacy relative to Playwright; not used here. |

## 5. Debugging, monitoring & code quality

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [Semgrep](https://github.com/semgrep/semgrep) | MCP + CLI | 🚫 Disabled | CLI **v1.148.0** installed via `uv tool install semgrep==1.148.0` (pinned: latest 1.189.0 wheels need glibc ≥ 2.34, this machine has 2.31 → sdist fallback ships no `semgrep-core` binary; pipx is broken here). MCP disabled 2026-12-25 (fifth pass); run `semgrep scan` from the terminal instead. |
| [Sentry MCP](https://github.com/getsentry/mcp-server) | MCP | 🚫 Disabled | Requires a Sentry account + project; none exists for this local repo, so it can't do anything useful. **Alternative if this repo is ever deployed:** GlitchTip (open-source, self-hosted, Sentry-SDK-compatible) or plain log files. Re-enable only when a real Sentry project exists. |
| [SonarQube](https://github.com/SonarSource/sonarqube) | MCP | 🚫 Disabled | Needs a SonarQube server; not applicable. |
| [Ruff](https://github.com/astral-sh/ruff) | CLI | 🖥️ Installed | Installed 2026-12-16 via `uv tool install ruff` → `~/.local/bin/ruff`. Not an MCP (no official ruff MCP); run `ruff check` / `ruff format` via terminal. |
| [Pyright](https://github.com/microsoft/pyright) | CLI | 🖥️ Not installed | Python type checker. Recommended: `npm i -g pyright` or `uv tool install pyright`. |
| [Gitleaks](https://github.com/gitleaks/gitleaks) | CLI | 🖥️ Not installed | Secret scanning. Recommended: install binary and add a pre-commit hook (`gitleaks protect --staged`). |

## 6. Git & development workflows

| Tool | Type | Status | Notes |
|------|------|--------|-------|
| [GitHub MCP](https://github.com/github/github-mcp-server) | MCP | 🚫 Disabled | `https://api.githubcopilot.com/mcp/` returns **401 without auth headers** (verified 2026-12-16) — permanently dead as configured, and it registered no tools. Disabled in the fourth pass. Re-enable only with a GitHub token in the transport headers. Repo remote operations still work via `git`/`gh` CLI. |
| [GitLab MCP](https://github.com/modelcontextprotocol/servers) | MCP | 🚫 Disabled | No GitLab remote. |
| [Git Worktree](https://git-scm.com/docs/git-worktree) | CLI (git) | 🖥️ Available | Built into git; useful for parallel agent tasks — no install needed. |
| [Conventional Commits](https://www.conventionalcommits.org/) | Convention | ✅ In use | Enforced by `.clinerules/general-development-rules.md`. |
| [Pre-commit](https://github.com/pre-commit/pre-commit) | CLI | 🖥️ Not installed | Recommended alongside ruff/gitleaks: `pipx install pre-commit` + `.pre-commit-config.yaml`. |

## Summary of the 2026-12-25 MCP trim (fifth pass)

**Enabled MCP servers (4):** serena, desktop-commander, playwright, context7.
History: second pass added 8 → 13; third pass disabled graphify + sentry;
fourth pass disabled github, firecrawl, task-master-ai → 10; **fifth pass
disabled repomix, deepwiki, sequential-thinking, semgrep, codegraph-context,
chrome-devtools → 4**. Every remaining server still injects tool schemas into
*every* prompt, lengthening the cold first-turn prefill that dominates TTFT on
this stack — so the six trimmed servers stay configured (`disabled: true`) for
one-flag re-enable. Config backup: `cline_mcp_settings.json.bak-20261225`.
Restart Cline/VS Code for the change to take effect.

## Summary of the 2026-12-16 integration

**Enabled MCP servers (10, historical):** desktop-commander, context7, serena,
playwright, chrome-devtools, repomix, sequential-thinking, deepwiki,
codegraph-context, semgrep.

**Fourth pass (2026-12-16, context-fill optimization) — why:**
- Measured: the first request of a fresh session prefilled **~148k tokens in ~16 min**
  (cold prefill ≈ 150 tok/s; warm cache hits run 1500–2500 tok/s). Cline's init makes
  several such requests → 40–50 min perceived "context fill".
- Dominant cost = MCP tool schemas injected into *every* prompt (~113 tools from 13
  servers). Three servers were dead or inert yet still paid rent:
  - `github` — 401 without auth (no tools ever registered)
  - `firecrawl` — empty `FIRECRAWL_API_KEY`, 16 huge schemas
  - `task-master-ai` — empty `ANTHROPIC_API_KEY`, ~10 schemas
- Also pinned all npx specs to locally cached versions (+`-y` where missing) so
  startup runs offline from cache instead of resolving `@latest`/unpinned packages
  (or hanging on an install prompt): chrome-devtools-mcp@1.2.0, @playwright/mcp@0.0.87,
  @wonderwhy-er/desktop-commander@0.3.6, repomix@1.14.0,
  @modelcontextprotocol/server-sequential-thinking@1.0.0.
- Not a regression: decode ≈ 30 tok/s matches the benchmark (median 29–40 tok/s);
  GPU healthy; `--cache-prompt` working.
- Config backup: `cline_mcp_settings.json.bak4-20261216`. Reload Cline's MCP settings
  for changes to take effect.

**Login-required servers → resolved:**
- `deepwiki` — **no login needed after all** (verified keyless `initialize`/`tools/list`, HTTP 200). Kept enabled until the 2026-12-25 fifth pass trimmed it (re-enable anytime; no key needed).
- `graphify` — OAuth mandatory (401 unauthenticated). **Alternative: CodeGraphContext** (enabled, local, free) + Serena. Disabled.
- `sentry` — needs account + project; nothing to monitor in a local repo. **Alternative if deploying: GlitchTip** (self-hosted, open source). Disabled.

**To re-enable a disabled server usefully:**
- `firecrawl` — set a real `FIRECRAWL_API_KEY` in its env, then flip `disabled: false`
- `task-master-ai` — set `ANTHROPIC_API_KEY` (or another provider key), then flip `disabled: false`
- `github` — add an auth token header to its transport, then flip `disabled: false`

Everything else in `cline_mcp_settings.json` (151 servers) is set `disabled: true` —
configs preserved, so re-enabling is a one-flag change in Cline's MCP settings UI or
`~/.cline/data/settings/cline_mcp_settings.json` (backups: `cline_mcp_settings.json.bak-20261216`,
`.bak2-20261216`, `.bak3-20261216`, `.bak4-20261216`, `.bak-20261225`).

**CLIs installed 2026-12-16:** ruff 0.17.7, semgrep 1.148.0 (pinned, see above),
codegraphcontext 0.6.15 (`cgc`) — all via `uv tool install`. Still available to install:
pyright, gitleaks, pre-commit + a `.pre-commit-config.yaml` wiring.