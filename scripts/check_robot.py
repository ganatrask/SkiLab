"""Check a robot module before training: skis fitted, weight on the skis, sole height, stance, mirror map.

The robot is placed on smooth, flat snow holding its standing pose (zero action). While it settles onto the skis,
the skis must carry its full weight, the root must sit ``sole_height`` above the snow and the skis must be spaced
within the module's stance width. The mirror map must be an involution over every observation term. Most robots
cannot balance on skis without a policy, so the time until the trunk tips over is reported but not checked.

    python scripts/check_robot.py --robot microduck --json check_microduck.json
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--robot", default="microduck", help="built-in robot or dotted module path")
parser.add_argument("--slope", type=float, default=0.0, help="snow slope [deg]")
parser.add_argument("--seconds", type=float, default=2.0)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--json", help="output file")
add_launcher_args(parser)
args = parser.parse_args()

import torch  # noqa: E402
from isaaclab_tasks.utils import resolve_presets  # noqa: E402

from skilab.robots import load_robot  # noqa: E402
from skilab.tasks import SkiEnv, make_env_cfg  # noqa: E402
from skilab.tasks.mdp.events import SMOOTH  # noqa: E402
from skilab.tasks.mdp.symmetry import reflection  # noqa: E402

robot = load_robot(args.robot)
cfg = resolve_presets(make_env_cfg(args.robot, "straight", "privileged", num_envs=args.num_envs))
cfg.events.push = None
cfg.events.reset.params |= {
    "slope_deg": (args.slope, args.slope),
    "terrain": SMOOTH,
    "start_speed": (0.0, 0.0),
    "yaw": 0.0,
    "joint_noise": 0.0,
    "surface": None,
}
cfg.episode_length_s = args.seconds + 1.0

with launch_simulation(cfg, args), torch.inference_mode():
    env = SkiEnv(cfg)
    env.reset()
    n, dev = env.num_envs, env.device
    zero = torch.zeros(n, env.action_manager.total_action_dim, device=dev)
    tipped_at = torch.full((n,), float("nan"), device=dev)
    settle = range(int(0.1 / env.step_dt), int(0.3 / env.step_dt))
    loads, spacing, heights = [], [], []
    for i in range(int(args.seconds / env.step_dt)):
        env.step(zero)
        new = env.reset_terminated & torch.isnan(tipped_at)
        tipped_at[new] = (i + 1) * env.step_dt
        if i in settle:
            s = env.state()
            loads.append(s["load"].sum(1))
            spacing.append(s["ski_left"][:, 0] - s["ski_left"][:, 1])
            heights.append(s["height"])
    load, width, height = (torch.stack(x).mean() for x in (loads, spacing, heights))
    stand_height = robot.sole_height + robot.ski_thickness

    mirror = {"defined": bool(robot.mirror)}
    if robot.mirror:
        for group in env.observation_manager.active_terms:
            perm, sign = reflection(env, group)
            twice = perm[perm]
            mirror[group] = bool(
                torch.equal(twice, torch.arange(len(perm), device=dev)) and (sign[perm] * sign == 1).all()
            )

    low, high = robot.stance_width
    upright = torch.isnan(tipped_at)
    result = {
        "robot": robot.name,
        "weight_n": round(env.weight, 3),
        "load_over_weight": round(float(load), 3),
        "root_height_m": round(float(height), 4),
        "expected_root_height_m": round(stand_height, 4),
        "ski_spacing_m": round(float(width), 4),
        "stance_width_m": [low, high],
        "mirror": mirror,
        "zero_action": {
            "seconds": args.seconds,
            "upright_pct": round(100 * float(upright.float().mean()), 1),
            "median_time_to_tip_s": round(float(tipped_at.nanmedian()), 2) if not upright.all() else None,
        },
    }
    result["checks"] = {
        "skis_carry_weight": abs(float(load) - 1) < 0.1,
        "sole_height_matches": abs(float(height) - stand_height) < 0.01,
        "stance_within_width": low <= float(width) <= high,
        "mirror_is_involution": all(v for k, v in mirror.items() if k != "defined"),
    }
    result["passed"] = all(result["checks"].values())
    text = json.dumps(result, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text)
    env.close()
