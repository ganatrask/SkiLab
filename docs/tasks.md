# Tasks

`skilab.tasks.make_env_cfg` builds an Isaac Lab manager-based environment configuration from a robot module, a
skill, a sensor set and a gate source; `skilab.tasks.SkiEnv` runs it. `skilab.tasks.register_skills` registers one
gym task per combination (`skilab/tasks/registry.py`). Physics steps at 5 ms and the policy at 50 Hz. Episodes
last 20 s.

## Episodes

Each reset draws new snow for the environment: a base slope of 3-8° (4-8° for slalom), bumps on half of the
episodes, friction and hardness from the snow surface preset, and, with the `steepness` preset, a slope that changes
steepness twice along the run. The robot starts in its standing pose with the skis on the snow, gliding downhill at
up to 2 m/s (3 m/s for steering). The trunk is pushed at random every 4-8 s.

## Commands

The command is a heading relative to the fall line and a speed limit. A limit of zero means stop.

- `straight`: heading 0, limit 3 m/s.
- `steer`: headings up to ±0.6 rad and limits of 1-3 m/s, resampled every 4-8 s; a quarter of the commands are stops.
- `slalom`: a guide steers towards the next gate at the episode's pace (1-2 m/s) and commands a stop after the
  last gate. Training draws a new course every episode.

## Observations

| Group | Terms |
|---|---|
| Policy | IMU (angular velocity, projected gravity), joint positions and velocities, last action, command; with `privileged` sensors also the linear velocity and ski loads; for slalom the next two gates. |
| Critic | Linear and angular velocity, gravity, joints, last action, command, ski loads, edge angles and yaw, ski stance, the snow parameters under the robot, and for slalom the true gates. |

Proprioceptive policies see 0.2 s of observation history. Training uses mirrored data augmentation
(`skilab/tasks/mdp/symmetry.py`): every new observation term needs a mirror rule there.

## Rewards and terminations

Rewards pay for staying upright, holding the heading, progress up to and matching the speed limit, staying near the
standing pose, and standing still when told to stop. They penalise overspeed, non-parallel and disagreeing skis
while cruising, an unloaded ski, scissoring, a stance outside the robot's width, falls, trunk rotation, joint limits
and jerky actions. Slalom adds a reward for every gate passed and a penalty for every gate missed.

An episode ends as a fall when the trunk tilts past 60°, any body except the feet reaches the snow, the skis cross,
or the simulation produces non-finite states.

## Slalom by camera

In the `Slalom-Camera` task, the policy is shown what the robot's head camera sees instead of the true gates
(`skilab/vision`). Each frame is ray cast against the same snow surface the skis touch and against the poles. A
spotter finds where each pole meets the snow, ranges it on the snow plane under the camera, pairs poles into gates
and reports the next two. The guide's heading is then computed from the gates spotted.

The spotter works with the errors a real robot would have: a tilted estimate of the snow plane, yaw noise, missed
pole columns, lost frames, latency and, optionally, an unknown camera misalignment. With the `rgb` preset, frames are
shaded colour images read by a classical colour detector, and can be degraded with trees and shadows, glare,
exposure changes, motion blur, camera shake, lens distortion, pole colour changes and snow spray. Each episode draws its own strength for every degradation. Every camera setting is a field of `CameraCfg`
(`skilab/vision/camera.py`) and can be overridden from the command line under `env.commands.ski.camera`. The robot's camera mount can hold joints fixed, for example
to tilt the head down while the camera is used.

The camera policy is rewarded for keeping a gate in view.
