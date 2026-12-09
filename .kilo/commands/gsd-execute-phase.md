---
description: GSD execute phase - run a phase's plans with wave-based execution
---

Use the existing GSD installation in this repository. Do not reinstall GSD.

1. Read `@.agent/get-shit-done/workflows/execute-phase.md` and follow it as the source of
   truth. Do not restate or reimplement the workflow here. The workflow is large
   (~1800 lines); read it in sections as you need them.
2. Its `<required_reading>` lists these references - read them before starting:
   - `STATE.md` (if it exists; this repo currently has no GSD project state)
   - `@.agent/get-shit-done/references/agent-contracts.md`
   - `@.agent/get-shit-done/references/context-budget.md`
   - `@.agent/get-shit-done/references/gates.md`
3. Phase argument: $1 (all arguments: $ARGUMENTS)

**Subagents:** the workflow spawns `gsd-executor`, `gsd-verifier`, and related
`gsd-*` types. Those definitions live in `.agent/agents/`. If Kilo cannot load them by
type name, read the definition from `.agent/agents/gsd-<name>.md` and inline it into the
prompt. The workflow's own `<runtime_compatibility>` block requires sequential inline
execution when the agent-spawning tool is unavailable - follow that fallback.

**Git:** this repo's AGENTS.md forbids `git add .` and forbids committing unless the user
explicitly asks. The execute-phase workflow normally commits per plan. Do not commit
without explicit user instruction; surface the plan and ask.

**Known precondition for this repo:** `.planning/` contains only `codebase/`. There is no
`ROADMAP.md`, no phase directories, and no `STATE.md`, so this command has nothing to
execute. Report that plainly. Do NOT run `gsd-new-project`, do NOT create or modify
anything under `.planning/`, and do NOT hand-author phase plans to work around it.
