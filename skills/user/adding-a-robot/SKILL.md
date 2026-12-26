---
name: skilab-adding-a-robot
description: Puts a new legged robot on skis in SkiLab by writing a RobotModule over its existing Isaac Lab ArticulationCfg, checking it, and registering its skiing tasks. Use when a user wants to train skiing on a robot other than the Microduck.
audience: user
status: experimental
---

# Adding a robot

## When To Use

Use this skill when the robot already has an Isaac Lab `ArticulationCfg` that stands under its PD targets. Converting
a URDF or MJCF to USD is a separate step; do it first with Isaac Lab's tools.

Read `docs/adding_a_robot.md` and `skilab/robots/microduck/__init__.py` before starting: the first explains every
field, the second is a complete example.

## Workflow

1. Inspect the articulation: body names, joint names, the standing joint angles in `init_state.joint_pos`, and the
   root height when standing. Spawn it if needed and read `robot.data.body_names` and `robot.data.joint_names`.
2. Write the module (in the user's own package, not inside `skilab/`, unless they want it built in) defining
   `ROBOT = RobotModule(...)`:
   - `mounts`: one `SkiMount` per foot body, left first, at the centre of the sole in that body's frame, `x` to the
     toe and `z` up when standing. Quaternions are `(x, y, z, w)`.
   - `sole_height`: root body height above the soles in the standing pose.
   - `action_joints` and `mirror`: every joint in `mirror` maps to its counterpart with a sign. Pitch joints usually
     keep the sign; roll and yaw joints flip it.
   - `ski`: `SkiContactCfg` fields. Scale `length` to about the leg length, `sidecut_radius` with it.
   - `stance_width`: about 0.75-1.5 times the ski spacing in the standing pose.
3. Run the check and read its JSON:

   ```bash
   python scripts/check_robot.py --robot my_package.my_robot --json check.json
   ```

   Fix the module until every entry in `checks` is true. A wrong `root height` means a wrong mount pose or
   `sole_height`; a load far from 1 means a ski is not touching or the robot is resting on another body; a failing
   mirror check names the observation group.
4. Register the tasks in a module of the user's package and declare it as an entry point:

   ```python
   from skilab.tasks import register_skills

   register_skills("my_package.my_robot", "MyRobot")
   ```

   ```toml
   [project.entry-points."isaaclab.tasks"]
   my_robot = "my_package.tasks"
   ```

   Reinstall the package into Isaac Lab's environment.
5. Smoke-train the fastest task: `isaaclab train --rl_library rsl_rl --task SkiLab-Straight-Privileged-MyRobot
   --num_envs 512 --max_iterations 3`.

## Validation

1. `check.json` has `"passed": true`. Its `zero_action` block is information only: most robots tip over on skis
   without a policy.
2. The registry lists `SkiLab-*-MyRobot` tasks (the command in `skilab-setting-up`, step 3).
3. The smoke run completes three iterations.
4. A full `SkiLab-Straight-Privileged-MyRobot` run raises `Episode_Termination/time_out` well above the fall
   terminations (`tipped`, `body_in_snow`, `skis_crossed`) by the end of training. If falls still dominate, revisit
   the stance width, ski size and the robot's actuator gains before changing rewards.

Do not edit the robot's own `ArticulationCfg` or SkiLab's task code to make a robot pass. Use the module's fields,
and `configure_task` for robot-specific terms such as actuator or sensor models.
