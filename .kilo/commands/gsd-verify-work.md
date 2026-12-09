---
description: GSD verify work - conversational UAT of a built phase
---

Use the existing GSD installation in this repository. Do not reinstall GSD.

1. Read `@.agent/get-shit-done/workflows/verify-work.md` and follow it as the source of
   truth. Do not restate or reimplement the workflow here.
2. Its template: `@.agent/get-shit-done/templates/UAT.md`.
3. Phase argument: $1 (all arguments: $ARGUMENTS, including any `--ws` workstream flag)

**Style:** this workflow is conversational. The agent presents what SHOULD happen; the
user confirms or reports the difference. One test at a time, plain text. No Pass/Fail
buttons, no severity questions.

**Output path:** this workflow writes `UAT.md` into the phase directory under
`.planning/`. In this repo no phase directories exist, so it cannot run as-is. Do NOT
create or modify anything under `.planning/`. Report the missing GSD project state and
ask the user how they want to proceed.

**Note:** if the user wants non-interactive, automated verification rather than
conversational UAT, the sibling workflow `.agent/get-shit-done/workflows/verify-phase.md`
is the right one. Confirm which they want before starting.
