---
description: GSD progress report and next-action routing
---

Use the existing GSD installation in this repository. Do not reinstall GSD.

1. Read `@.agent/get-shit-done/workflows/progress.md` and follow it as the source of truth.
   Do not restate or reimplement the workflow here.
2. The workflow shells out to `gsd-sdk query ...`. `gsd-sdk` is on PATH.
3. Its `<required_reading>` references come from `.agent/get-shit-done/references/`. Read
   the ones the workflow names.

Arguments: $ARGUMENTS

**Known precondition for this repo:** `.planning/` contains only `codebase/`. There is no
`PROJECT.md`, `ROADMAP.md`, `STATE.md`, or `config.json`, so the workflow's
`project_exists` check will be false and it will suggest `/gsd-new-project`. Report that
state plainly. Do NOT run `gsd-new-project` and do NOT create or modify anything under
`.planning/` — surface the finding and let the user decide.

If a GSD project is initialized later, re-running this command will work unchanged.
