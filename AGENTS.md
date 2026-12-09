# TerraLogic Advisor — Agent Instructions

## Project

TerraLogic Advisor is an existing Class 12 capstone project. It is a soil/crop
recommendation system with two ML paths:

- **Numeric analysis** — soil and crop tabular data (`data_soil/`, `data_soil_raw/`,
  `Crop_recommendation.csv`) feeding a crop recommendation model (`crop_model.pkl`,
  `train_model.py`).
- **RGB soil-image classification** — soil photographs feeding an image model
  (`soil_mobilenetv2.keras`, `soil_image_advisory.py`, `train_image_model.py`).

Application code lives in `advisory.py`, `app_logic.py`, `soil_image_advisory.py`.

## Current state

Work is complete through **Stage 4.4** (Stage 4.1 soil dataset cleanup, 4.2 soil image
model, 4.3 soil image advisory API, 4.4 application integration). Stages 1–3 covered the
numeric pipeline. There is no unfinished stage in flight.

## GSD (Get Shit Done)

A GSD v1.42.3 installation already exists in this repository. Do not reinstall it.

- `.agent/` — the GSD installation: `get-shit-done/` (workflows, references, templates,
  engine), `skills/` (60 `gsd-*` skills), `agents/` (31 `gsd-*` subagents), `hooks/`.
- `.planning/` — GSD planning state. It currently contains only `codebase/` (the
  architecture/stack/conventions map). There is no `PROJECT.md`, `ROADMAP.md`,
  `STATE.md`, or `config.json`, so GSD phase commands will report that no project exists.
  `.planning/` is gitignored local state.
- `.kilo/commands/` — thin Kilo wrappers (`gsd-progress`, `gsd-plan-phase`,
  `gsd-execute-phase`, `gsd-verify-work`) that delegate to the workflow files in
  `.agent/get-shit-done/workflows/`. They add no behavior of their own.

Use the GSD workflows as the source of truth. Read `.agent/get-shit-done/references/`
when a workflow points at one.

## Rules

- **Inspect before modifying.** Read the existing file and its callers first. This is
  finished, working code.
- **Do not retrain models or touch datasets** (`.pkl`, `.keras`, `data_soil/`,
  `data_soil_raw/`, `Crop_recommendation.csv`, `dataset_manifest.*`) unless explicitly
  instructed to do so.
- **Keep the two paths separate.** RGB image classification and numeric soil/crop
  analysis are distinct systems. Do not merge, cross-wire, or let one substitute for the
  other.
- **Never claim RGB images determine N, P, K, pH, moisture, temperature, or rainfall.**
  The image model predicts soil class only. Nutrient and physical values come from the
  numeric path, or from user input — never from the photograph.
- **Run the relevant regression tests** after changes (`test_advisory.py`,
  `test_app_logic.py`, `test_model.py`, `test_image_model.py`,
  `test_soil_image_advisory.py`). Do not weaken or delete a test to make a change pass.
- **No `git add .`.** Stage only the specific files the user asked for. Do not commit,
  push, or open PRs unless explicitly requested.
- **Edit in place.** Avoid emptying or recreating existing files; make targeted edits.
  Do not reformat or restructure files beyond what the task requires.
