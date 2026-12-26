# SkiLab

Ski-snow contact physics and skiing skills for legged robots in [Isaac Lab](https://github.com/isaac-sim/IsaacLab).

![The Microduck robot skiing down a groomed slope in simulation](docs/media/demo.gif)

## Built with

- NVIDIA Isaac Lab 3.1 and the Newton physics engine, stepped at 200 Hz
- A custom ski-snow contact model, running as a Warp kernel inside the simulation
- PPO reinforcement learning (RSL-RL) with 4,096 parallel environments

## Overview

SkiLab fits skis to a robot's feet and simulates the snow under them: support, glide, edge grip and carving from the
ski's sidecut, on slopes with bumps, changing steepness, and groomed, icy or powder snow. On top of the physics it
provides reinforcement-learning tasks for three skills, and a head-camera pipeline for slalom by vision.

| Skill | What the policy learns |
|---|---|
| `straight` | Ski down the fall line without falling. |
| `steer` | Follow a commanded heading and speed limit, and stop on command. |
| `slalom` | Pass gates, given their positions or spotting them with a head camera. |

Any robot with an Isaac Lab articulation can be added with a short Python module; Pollen Robotics' Microduck is
included.

## Results: training on different snow

Three `SkiLab-Steer-Microduck` policies, each trained on one snow surface, then tested with random heading and speed
commands. Each cell is the share of 1,024 runs of 20 s that ended in a fall:

| Trained on | Tested on groomed | Tested on ice | Tested on powder |
|---|---|---|---|
| Groomed (default) | 3.9 % | 28.5 % | 17.5 % |
| Ice | 20.3 % | **0.7 %** | not tested |
| Powder | 7.1 % | not tested | **1.8 %** |

Training on a surface makes the policy much more stable there, but it falls more on groomed snow than the default
policy does. These are simulation results from one training seed per policy, after 4,000 iterations.

To reproduce the ice column, train both policies and test each on ice (see [Installation](#installation) first):

```bash
isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck --seed 0 --run_name groomed
isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck --seed 0 --run_name ice presets=ice

# test each policy on ice, with <groomed_run> and <ice_run> set to their log directories
python scripts/evaluate.py --task SkiLab-Steer-Microduck --test commands \
    --checkpoint logs/rsl_rl/skilab_steer_microduck/<groomed_run>/model_3999.pt --json groomed_on_ice.json presets=ice
python scripts/evaluate.py --task SkiLab-Steer-Microduck --test commands \
    --checkpoint logs/rsl_rl/skilab_steer_microduck/<ice_run>/model_3999.pt --json ice_on_ice.json presets=ice
```

The fall rate is `tracking.fell_pct` in each JSON report. Repeating an evaluation can move it by about a point, since
GPU simulation is not bit-for-bit repeatable, and retraining can change it more. Trained checkpoints are not included in the repository.

## Requirements

- Isaac Lab 3.1 with the Newton physics backend (kit-less install is enough), Python 3.12.
- An NVIDIA GPU. Training uses 4,096 parallel environments by default; pass `--num_envs` for less memory.

## Installation

```bash
git clone https://github.com/ganatrask/SkiLab.git
cd SkiLab
uv pip install --python <isaaclab>/.venv/bin/python -e ".[test]"   # or: <isaaclab>/.venv/bin/python -m pip install -e ".[test]"
```

SkiLab is an Isaac Lab task package: it registers its tasks through the `isaaclab.tasks` entry point, so Isaac
Lab's own `isaaclab train` and `isaaclab play` find them. Run every command below with Isaac Lab's environment
(`<isaaclab>/.venv/bin/...`).

## Quick start

```bash
python scripts/check_robot.py --robot microduck                                  # robot fitted to skis correctly
isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck                  # train
isaaclab play --rl_library rsl_rl --task SkiLab-Steer-Microduck --num_envs 16     # watch the latest checkpoint
python scripts/evaluate.py --task SkiLab-Steer-Microduck --test commands \
    --checkpoint logs/rsl_rl/skilab_steer_microduck/<run>/model_3999.pt --json steer.json
```

The test suite checks the contact model against known answers, the task registry and the vision pipeline:

```bash
python -m pytest
```

## Tasks

Every robot gets one task per variant, named `SkiLab-<Variant>-<Robot>`:

| Variant | Skill | Policy input | Default iterations |
|---|---|---|---|
| `Straight` | straight | proprioceptive | 3000 |
| `Straight-Privileged` | straight | privileged | 1500 |
| `Steer` | steer | proprioceptive | 4000 |
| `Steer-Privileged` | steer | privileged | 1500 |
| `Slalom` | slalom, gates given | proprioceptive | 1500 |
| `Slalom-Privileged` | slalom, gates given | privileged | 1500 |
| `Slalom-Camera` | slalom, gates from the head camera | proprioceptive | 1500 |

*Proprioceptive* policies see the IMU, joint positions and velocities, last action and command, with 0.2 s of
history. *Privileged* policies also see the true linear velocity and ski loads. `Slalom-Camera` is registered only
for robots with a camera mount.

## Presets

Terrain, snow and camera images are [Isaac Lab presets](https://isaac-sim.github.io/IsaacLab/), selected on the
command line of `isaaclab train`, `isaaclab play` and `scripts/evaluate.py`:

| Preset | Changes |
|---|---|
| *(default)* | Planes of 3-8°, small bumps on half of the episodes, groomed snow. |
| `steepness` | Half of the runs change steepness twice along the slope. |
| `moguls` | Bumps of up to 3 cm. |
| `ice`, `powder` | Snow surface: friction and hardness ranges, drawn per episode. |
| `rgb` | `Slalom-Camera`: shaded colour images with randomised lighting and image degradations, read by a colour detector, instead of ideal labels. |

```bash
isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck presets=ice,moguls
isaaclab train --rl_library rsl_rl --task SkiLab-Steer-Microduck env.events.reset.params.slope_deg=[5.0,12.0]
```

Any field of the environment or agent configuration can be overridden the same way (`env.…`, `agent.…`).

## Evaluation

`scripts/evaluate.py --test` runs one of three tests on a fixed seed and writes a JSON report:

- `downhill`: 20 s runs down 3-8° slopes, half smooth and half bumpy; survival and distance.
- `commands`: heading and speed tracking, and stops from 1 and 2 m/s on 3-8° slopes.
- `slalom`: gates passed on 20 fixed courses that are never drawn in training. Works for steering policies too, by
  following the course guide's commands. `--profile` and `--moguls` change the slope.

Pass the same presets the policy was trained with, or different ones to test it on other snow.

## Adding a robot

A robot is a short Python module (`RobotModule`) on top of its existing Isaac Lab `ArticulationCfg`: where the skis
mount, which joints the policy drives and how the robot mirrors. One call registers every task for it:

```python
from skilab.tasks import register_skills

register_skills("my_package.my_robot", "MyRobot")  # SkiLab-Steer-MyRobot, ...
```

See [Adding a robot](docs/adding_a_robot.md).

## Agent skills

`skills/` holds instructions for coding agents to install SkiLab, add a robot, train, evaluate and tune the snow
physics, each with its own validation steps. Claude Code and other agents that read `.agents/skills/` pick them up
from the repository root. See [skills/README.md](skills/README.md).

## Documentation

- [Contact physics](docs/physics.md): the force model, its parameters and snow surfaces.
- [Adding a robot](docs/adding_a_robot.md): writing a robot module, checking it and registering its tasks.
- [Tasks](docs/tasks.md): observations, rewards, terminations and the camera pipeline.

## Layout

```
skilab/
  physics/    contact force (PyTorch reference and Warp kernel), terrain, snow surfaces
  sim/        snow force inside Newton, skis fitted at spawn
  robots/     robot module interface and built-in robots
  tasks/      environment, MDP terms, configuration, task registry, slalom
  vision/     ray-cast camera, RGB renderer, colour detector, gate spotter
  rl.py       PPO configuration
scripts/      evaluate, check_robot
skills/       agent skills
tests/        physics, kernel, registry, vision and module tests
```

## Acknowledgements

SkiLab builds on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton)
and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). The Microduck robot is by
[Pollen Robotics](https://github.com/pollen-robotics).

## Licence

SkiLab is released under the BSD 3-Clause licence. Robot models keep their own licences: the Microduck's 3D models
are CC BY-NC-SA 4.0 (Pollen Robotics) and may not be used commercially.
