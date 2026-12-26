---
name: skilab-setting-up
description: Installs SkiLab into an Isaac Lab 3.1 environment and verifies that the physics, the task registry and a short training run work. Use when setting up SkiLab on a new machine, after upgrading Isaac Lab, or when SkiLab tasks are missing from isaaclab train.
audience: user
status: experimental
---

# Setting up SkiLab

## When To Use

Use this skill to install SkiLab or to check that an existing install works. For training, use
`skilab-training-skills`.

## Workflow

1. Find Isaac Lab 3.1 with the Newton backend. Its environment is `<isaaclab>/.venv`. Check the versions:

   ```bash
   <isaaclab>/.venv/bin/python -c "import isaaclab, newton, warp; print(isaaclab.__version__, newton.__version__, warp.__version__)"
   ```

2. Install SkiLab into that environment, editable, from the repository root. With uv: `uv pip install --python
   <isaaclab>/.venv/bin/python -e ".[test]"`; otherwise `<isaaclab>/.venv/bin/python -m pip install -e ".[test]"`.
   Do not install it into another environment: the tasks must import Isaac Lab.
3. Confirm the tasks are registered through the `isaaclab.tasks` entry point:

   ```bash
   <isaaclab>/.venv/bin/python -c "from isaaclab.cli import load_external_tasks; load_external_tasks(); import gymnasium as gym; print(sorted(k for k in gym.registry if k.startswith('SkiLab')))"
   ```

4. Run the test suite from the repository root: `<isaaclab>/.venv/bin/python -m pytest`.
5. Check the GPU has room (`nvidia-smi`), then run the built-in robot check and a three-iteration training run from a
   scratch directory, so the logs do not land in the repository:

   ```bash
   <isaaclab>/.venv/bin/python <repo>/scripts/check_robot.py --robot microduck
   <isaaclab>/.venv/bin/isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck --num_envs 512 --max_iterations 3
   ```

## Validation

1. Step 3 lists seven `SkiLab-*-Microduck` tasks.
2. Every test passes.
3. `check_robot.py` prints `"passed": true`.
4. The training run prints three `Learning iteration` blocks and writes `logs/rsl_rl/skilab_steer_microduck/<run>/model_2.pt`.

If step 3 lists nothing, SkiLab is installed in a different environment or not in editable mode; reinstall it with
the Isaac Lab interpreter. If Warp fails at the first kernel launch, the CUDA toolkit or driver does not support
the GPU; fix the Isaac Lab install first.
