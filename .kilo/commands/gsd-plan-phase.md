---
description: GSD plan phase — produce PLAN.md files for a roadmap phase
---

Use the existing GSD installation in this repository. Do not reinstall GSD.

1. Read `@.agent/get-shit-done/workflows/plan-phase.md` and follow it as the source of
   truth. Do not restate or reimplement the workflow here.
2. Its `<required_reading>` lists these references — read them before starting:
   - `@.agent/get-shit-done/references/ui-brand.md`
   - `@.agent/get-shit-done/references/revision-loop.md`
   - `@.agent/get-shit-done/references/gate-prompts.md`
   - `@.agent/get-shit-done/references/agent-contracts.md`
   - `@.agent/get-shit-done/references/gates.md`
3. Phase argument: $1 (all arguments: $ARGUMENTS)

**Subagents:** the workflow spawns `gsd-phase-researcher`, `gsd-pattern-mapper`,
`gsd-planner`, and `gsd-plan-checker`. Those definitions live in `.agent/agents/`. If
Kilo cannot load them by type name, read the needed definition from
`.agent/agents/gsd-<name>.md` and inline it into the prompt, or execute the step
sequentially yourself.

**Known precondition for this repo:** `.planning/` contains only `codebase/`. The
workflow's `planning_exists` check will be false and it will error with "run
/gsd-new-project first". Report that plainly. Do NOT run `gsd-new-project` and do NOT
create or modify anything under `.planning/` unless the user explicitly asks.
