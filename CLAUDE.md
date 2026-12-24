@AGENTS.md

# Claude Code — Additional Workflow

`AGENTS.md`, imported above, governs. This file adds only what is specific to Claude Code.

- **Skills.** Use the Superpowers skills that fit the task:
  - `brainstorming` before a new spec;
  - `writing-plans` for a plan from an approved spec;
  - `executing-plans` or `subagent-driven-development` only after the gate in `AGENTS.md` §5;
  - `receiving-code-review` for review feedback;
  - `verification-before-completion` before claiming a result.

  Do not force a planning process on a trivial task.
- **Specs and plans.** Save new ones under `docs/superpowers/specs/` and `docs/superpowers/plans/`,
  as drafts. Only the human marks them approved.
- **Worktrees.** Feature work happens in a worktree under `.worktrees/`, which git ignores. Run
  commands from that worktree's root, not from the main checkout.
- **Parent instruction files.** Claude Code also loads `CLAUDE.md` files from parent directories.
  Inside `.worktrees/*`, a `CLAUDE.md` in the main checkout loads too. If any loaded instruction
  contradicts this file or `AGENTS.md`, do not pick one. Stop and report the contradiction
  (`AGENTS.md` §7).
- **Memory.** Auto-memory is context, not a source of truth. Verify any path, flag or state it
  names against the repository before acting on it.
- **Line endings.** Write files with LF line endings. Python text-mode writes on Windows produce
  CRLF.
