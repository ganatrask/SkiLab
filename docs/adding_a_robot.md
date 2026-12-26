# Adding a robot

A robot is described by a `RobotModule` (`skilab/robots/base.py`): a small Python module that tells SkiLab where
the skis go, which joints the policy drives, and how the robot mirrors left to right. Everything else (actuators,
masses, meshes, joint limits and the standing pose) comes from the robot's own Isaac Lab `ArticulationCfg`, which
SkiLab never edits.

## 1. Write the module

Create a Python module that defines `ROBOT`:

```python
from skilab.robots import RobotModule, SkiMount


def articulation():
    from my_robot_assets import MY_ROBOT_CFG

    return MY_ROBOT_CFG


ROBOT = RobotModule(
    name="my_robot",
    articulation=articulation,
    root_body="pelvis",
    mounts=(
        SkiMount("left_foot", ((0.03, 0.0, -0.04), (0.0, 0.0, 0.0, 1.0))),
        SkiMount("right_foot", ((0.03, 0.0, -0.04), (0.0, 0.0, 0.0, 1.0))),
    ),
    sole_height=0.72,
    action_joints=("left_hip_pitch", "left_knee", "left_ankle", "right_hip_pitch", "right_knee", "right_ankle"),
    mirror={
        "left_hip_pitch": ("right_hip_pitch", 1.0),
        "right_hip_pitch": ("left_hip_pitch", 1.0),
        "left_knee": ("right_knee", 1.0),
        "right_knee": ("left_knee", 1.0),
        "left_ankle": ("right_ankle", 1.0),
        "right_ankle": ("left_ankle", 1.0),
    },
    ski={"length": 0.8, "width": 0.06, "sidecut_radius": 10.0},
    stance_width=(0.15, 0.35),
)
```

SkiLab loads it by its dotted path, `my_package.my_robot`. Built-in robots live in `skilab/robots/<name>/` and are
listed in `skilab/robots/__init__.py`, where they load by name.

## 2. Fields

| Field | How to choose it |
|---|---|
| `mounts` | One per ski, left first. The pose is the centre of the sole in the foot body's frame, as position and quaternion `(x, y, z, w)`, with `x` towards the toe and `z` up when the robot stands. The ski's running surface lies `ski_thickness` below it. |
| `sole_height` | Height of `root_body` above the soles in the standing pose. Episodes start with the skis on the snow from this. |
| `action_joints` | Joints the policy drives. Others stay on their PD targets. Standing angles come from the articulation's initial state. |
| `mirror` | Each action joint's left-right counterpart and sign. A pitch joint usually keeps its sign; roll and yaw joints usually flip it. Leave it empty to train without symmetry augmentation. |
| `ski` | `SkiContactCfg` fields. Scale the length to roughly the robot's leg length and the sidecut radius with it. |
| `stance_width` | Range of ski spacing the stance reward allows, about 0.75-1.5 times the spacing in the standing pose. |
| `stop_yaw`, `stop_drift` | How far a stop may turn from the fall line and drift sideways. Robots that stop by turning across the slope need larger values. |
| `ski_mass`, `ski_thickness` | Mass and thickness of one ski. The mass is merged into the foot. |
| `camera` | A `CameraMount` for vision-based slalom: the body, optical centre and camera axes (right, down, forward) in that body's frame, and joint angles to hold while the camera is used. |
| `configure_task` | A function that receives the finished environment configuration and may replace terms, for example with the robot's own actuator, encoder or IMU models. The Microduck module uses it this way. |

The robot's colliders on the ski-carrying feet are disabled when the skis are fitted, so only the skis touch the
snow. Any other body touching the snow ends the episode as a fall.

## 3. Check it

```bash
python scripts/check_robot.py --robot my_package.my_robot --json check.json
```

The robot is placed on flat snow holding its standing pose. The check reports, and requires:

- the skis carry the full weight while it settles;
- the root sits `sole_height` above the snow, which confirms the mount poses and sole height;
- the skis are spaced within `stance_width`;
- the mirror map is an involution over every observation term.

It also reports how long the robot stays upright without a policy. Most robots tip over within a second or two on
skis, which is expected.

## 4. Register its tasks

`register_skills` registers one gym task per variant (`SkiLab-Straight-MyRobot`, `SkiLab-Steer-MyRobot`, ...; see
the task table in the README):

```python
# my_package/tasks.py
from skilab.tasks import register_skills

register_skills("my_package.my_robot", "MyRobot")
```

Declare that module as an Isaac Lab task entry point in your package's `pyproject.toml`, and install the package
into Isaac Lab's environment. `isaaclab train` and `isaaclab play` import it at start-up:

```toml
[project.entry-points."isaaclab.tasks"]
my_robot = "my_package.tasks"
```

A robot added to SkiLab itself is registered in `skilab/tasks/__init__.py` instead.

The robot's own configuration can change any term after SkiLab builds the environment, through `configure_task`;
task-level choices that differ per run (terrain, snow, slope ranges) are better left to presets and command-line
overrides.

## 5. Train

Start with the straight skill and privileged sensors, which learn fastest, then move to steering and proprioceptive
sensors:

```bash
isaaclab train --rl_library rsl_rl --task SkiLab-Straight-Privileged-MyRobot
isaaclab train --rl_library rsl_rl --task SkiLab-Steer-MyRobot
python scripts/evaluate.py --task SkiLab-Steer-MyRobot --checkpoint logs/rsl_rl/skilab_steer_myrobot/<run>/model_3999.pt \
    --test commands --json steer.json
```

Train steering from scratch rather than from a straight-skiing checkpoint: a straight policy only ever sees one speed
command, and its observation normaliser does not transfer.
