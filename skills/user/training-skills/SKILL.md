---
name: skilab-training-skills
description: Trains SkiLab skiing policies with Isaac Lab's isaaclab train, picking the task variant, presets and overrides, and monitoring the run. Use when a user asks to train, resume or fine-tune a skiing policy, or to train on other snow or terrain.
audience: user
status: experimental
---

# Training skiing skills

## When To Use

Use this skill to launch or monitor training. For scoring a finished checkpoint use `skilab-evaluating-policies`.

## Workflow

1. Pick the task, `SkiLab-<Variant>-<Robot>` (table in `README.md`). Privileged variants learn fastest; train them
   first on a new robot. Proprioceptive variants are the ones a real robot can run. `Slalom-Camera` needs a camera
   mount on the robot.
2. Pick presets for the conditions: `steepness` or `moguls` for terrain, `ice` or `powder` for snow, `rgb` for the
   camera task. With none, training uses gentle bumps on groomed snow.
3. Check `nvidia-smi` and free memory. 4,096 environments is the default; use `--num_envs` to fit the GPU.
4. Launch detached, with a log file, from the directory where logs should go:

   ```bash
   nohup isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck presets=ice > train.log 2>&1 &
   ```

   Other useful arguments: `--seed`, `--max_iterations`, `agent.experiment_name=...`, and any
   `env.<field>=<value>` override, e.g. `env.events.reset.params.slope_deg=[5.0,12.0]`.
5. Monitor `train.log`: `Mean reward`, `Episode_Termination/*` (falls versus `time_out`), `Metrics/ski/*` (heading
   error, speed, overspeed) and the per-term `Episode_Reward/*`. Checkpoints are saved every 250 iterations in
   `logs/rsl_rl/<experiment>/<run>/`, with the resolved configuration in `params/env.yaml` and `params/agent.yaml`.
6. To continue a run, pass `--checkpoint logs/rsl_rl/<experiment>/<run>/model_<n>.pt` with the same task and
   presets. Training continues from that iteration in a new run directory, and `--max_iterations` counts the
   additional iterations. A checkpoint only loads into a task with the same observation and action sizes: same
   robot, sensors and skill.

## Validation

1. The run's `params/env.yaml` shows the intended terrain, surface and robot.
2. The fall terminations decline over training and `time_out` rises.
3. The last checkpoint passes the matching test in `skilab-evaluating-policies`.

Rewards rising is not proof the skill works; judge it with the evaluation tests. Change one thing per experiment
and keep the seed, task and presets in the run name.
