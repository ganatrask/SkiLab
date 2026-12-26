---
name: skilab-evaluating-policies
description: Scores a SkiLab checkpoint on fixed downhill, command-tracking and slalom tests and writes a JSON report, and compares policies fairly. Use when a user asks whether a policy works, which of two checkpoints is better, or how a policy copes with ice, moguls or changing steepness.
audience: user
status: experimental
---

# Evaluating policies

## When To Use

Use this skill after training, to decide whether a policy works or to compare policies. `isaaclab play` is for
watching a policy; `scripts/evaluate.py` is for numbers.

## Workflow

1. Choose the test for the task's skill:

   | Task skill | Tests |
   |---|---|
   | straight | `downhill` |
   | steer | `downhill`, `commands`, `slalom` (by following the course guide) |
   | slalom | `slalom` |

2. Run it with the task and the presets the policy was trained with:

   ```bash
   python scripts/evaluate.py --task SkiLab-Steer-Microduck --checkpoint <run>/model_3999.pt --test commands --json commands.json presets=ice
   ```

   Slalom options: `--course standard|tight`, `--pace` (m/s), `--moguls`, and `--profile BASE MID END FIRST_M GAP_M`
   for a slope whose steepness changes. Each test uses a fixed seed (`--seed` to change it), so two checkpoints
   evaluated with the same arguments see the same runs.
3. Read the report:
   - `downhill`: `survived_pct` for smooth and bumpy halves and per slope band; distance quantiles.
   - `commands`: `tracking` (falls, mean heading and speed errors over the settled part of each command) and
     `stops`, per slope, speed and snow: how often the robot stopped within 5 m and stayed upright for 10 s.
   - `slalom`: `gates_passed_pct`, `clean_runs_pct`, `worst_course_pct`, falls and finishing time.
4. To test robustness, evaluate the same checkpoint again with other presets or options and compare with the
   baseline report. Report differences together with the number of runs; a few percent on 128 runs is noise.

## Validation

1. The JSON file exists and its `task`, `overrides` and `checkpoint` match what was intended.
2. The report has no `null` values in the headline fields; `null` means no run qualified, e.g. no stops counted.
3. Comparisons use the same test, seed, task and presets for both checkpoints.

`evaluate.py` refuses `downhill` and `commands` for slalom tasks (their policies observe gates) and `slalom` for
straight tasks.
