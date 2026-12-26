"""Evaluate a trained policy on a registered SkiLab task and write the result as JSON.

Tests:
    downhill  20 s runs down 3-8 deg slopes, half smooth and half with bumps; pushes off.
    commands  Heading and speed tracking with a new command every 5 s, and stops from 1 and 2 m/s.
    slalom    Gates passed on 20 fixed courses never used in training; works for steer and slalom policies.

    python scripts/evaluate.py --task SkiLab-Steer-Microduck --checkpoint logs/rsl_rl/.../model_3999.pt \\
        --test commands --json steer.json

Further arguments are Isaac Lab overrides, as for ``isaaclab train``, e.g. ``presets=ice`` or
``env.events.reset.params.slope_deg=[5.0,8.0]``. Pass the presets the policy was trained with.
"""

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True, help="registered task, e.g. SkiLab-Steer-Microduck")
parser.add_argument("--checkpoint", required=True, help="RSL-RL checkpoint")
parser.add_argument("--test", required=True, choices=("downhill", "commands", "slalom"))
parser.add_argument("--json", required=True, help="output file")
parser.add_argument("--seed", type=int, default=None, help="default: 1000, 2000 or 3000 by test")
parser.add_argument("--runs", type=int, default=None, help="downhill: per half (1024); slalom: per course (48)")
parser.add_argument("--moguls", action="store_true", help="downhill and slalom: bumps of 1.5-3 cm on every bumpy run")
parser.add_argument("--course", default="standard", choices=("standard", "tight"), help="slalom")
parser.add_argument("--pace", type=float, default=1.5, help="slalom speed limit [m/s]")
parser.add_argument(
    "--profile",
    type=float,
    nargs=5,
    metavar=("BASE", "MID", "END", "FIRST_M", "GAP_M"),
    help="slalom on a slope of BASE deg that changes to MID deg FIRST_M downhill and to END deg GAP_M further",
)
add_launcher_args(parser)
args, overrides = parser.parse_known_args()

import torch  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from skilab.tasks import SkiEnv, steer_command  # noqa: E402
from skilab.tasks import slalom as slalom_task  # noqa: E402
from skilab.tasks.mdp.commands import SkiCommandCfg  # noqa: E402
from skilab.tasks.mdp.events import MOGUL_FIELD, SMOOTH, SteepnessCfg, TerrainCfg, reset_on_snow  # noqa: E402

load_external_tasks()
cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", overrides=overrides)
if args.test == "slalom" and cfg.skill == "straight":
    raise SystemExit("the slalom test needs a steer or slalom policy")
if args.test != "slalom" and cfg.skill == "slalom":
    raise SystemExit("slalom policies observe gates; use --test slalom")

DT = 0.02


def rounded(x) -> float | None:
    x = float(x)
    return round(x, 2) if math.isfinite(x) else None


def percent(mask) -> float | None:
    return rounded(100 * mask.float().mean()) if mask.numel() else None


def configure_downhill(cfg):
    runs = args.runs or 1024
    cfg.commands.ski = SkiCommandCfg()
    cfg.events.reset.params["start_speed"] = (0.0, 2.0)
    cfg.events.reset.params["smooth_first"] = runs
    if args.moguls:
        cfg.events.reset.params["terrain"] = MOGUL_FIELD
    return 2 * runs


def run_downhill(raw, env, act):
    n, dev = raw.num_envs, raw.device
    half = n // 2
    live = torch.ones(n, dtype=torch.bool, device=dev)
    slope = torch.rad2deg(raw.slope).clone()
    terms = ("tipped", "body_in_snow", "skis_crossed", "not_finite")
    ended = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in terms}
    distance = torch.zeros(n, device=dev)
    speed_sum = torch.zeros(n, device=dev)
    steps = torch.zeros(n, device=dev)
    obs = env.get_observations()
    for _ in range(raw.max_episode_length - 1):
        s = raw.state()
        speed_sum += torch.nan_to_num(s["lin_vel"][:, :2].norm(dim=1)) * live
        steps += live
        distance = torch.where(live, s["travel"][:, 0], distance)
        obs, _, dones, _ = env.step(act(obs))
        fell = live & raw.reset_terminated
        for k in terms:
            ended[k] |= fell & raw.termination_manager.get_term(k)
        live &= ~dones.bool()
    survived = ~torch.stack(list(ended.values())).any(0)

    def report(m):
        q = torch.quantile(distance[m], torch.tensor([0.1, 0.5, 0.9], device=dev))
        return {
            "runs": int(m.sum()),
            "survived_pct": percent(survived[m]),
            "ended_by": {k: int(v[m].sum()) for k, v in ended.items()},
            "distance_m_p10_50_90": [rounded(x) for x in q],
            "mean_speed_ms": rounded((speed_sum[m] / steps[m].clamp(min=1)).mean()),
        }

    ids = torch.arange(n, device=dev)
    by_slope = {
        f"{a}-{a + 1} deg": {
            "smooth": percent(survived[(ids < half) & (slope >= a) & (slope < a + 1)]),
            "bumps": percent(survived[(ids >= half) & (slope >= a) & (slope < a + 1)]),
        }
        for a in range(3, 8)
    }
    return {"smooth": report(ids < half), "bumps": report(ids >= half), "by_slope": by_slope}


TRACKING_RUNS = 1024
STOP_RUNS = 128
STOP_CASES = [(slope, speed, varied) for varied in (False, True) for slope in (3.0, 5.0, 8.0) for speed in (1.0, 2.0)]
STOP_AT = 25
STOP_WINDOW = 100


def configure_commands(cfg):
    cfg.commands.ski = steer_command()
    cfg.commands.ski.resampling_time_range = (5.0, 5.0)
    cfg.events.reset.params["start_speed"] = (0.0, 3.0)
    cfg.episode_length_s = 20.1
    return TRACKING_RUNS + STOP_RUNS * len(STOP_CASES)


def run_commands(raw, env, act):
    n, dev, a = raw.num_envs, raw.device, TRACKING_RUNS
    robot = raw.robot_module
    yaw_ok = max(math.radians(30), robot.stop_yaw)
    command = raw.command_manager.get_term("ski").command
    stop_ids = torch.arange(a, n, device=dev)
    start_speed = torch.zeros(n, device=dev)
    for k, (slope, speed, varied) in enumerate(STOP_CASES):
        ids = torch.arange(a + k * STOP_RUNS, a + (k + 1) * STOP_RUNS, device=dev)
        surface = raw.cfg.events.reset.params["surface"] if varied else None
        reset_on_snow(raw, ids.int(), (slope, slope), (speed, speed), 0.0, 0.02, terrain=SMOOTH, surface=surface)
        start_speed[ids] = speed
    raw.sim.forward()
    raw.invalidate_state()

    live = torch.ones(n, dtype=torch.bool, device=dev)
    path = torch.zeros(n, device=dev)
    stop_distance = torch.full((n,), float("nan"), device=dev)
    window = torch.zeros(STOP_WINDOW + 1, n, 2, device=dev)
    heading_err, speed_err, tracked, under_reachable = [], [], [], []
    segment_speed = torch.zeros(n, device=dev)
    obs = env.get_observations()
    for i in range(1000):
        command[stop_ids, 0] = 0.0
        command[stop_ids, 1] = start_speed[stop_ids] if i < STOP_AT else 0.0
        raw.invalidate_state()
        s = raw.state()
        speed = s["lin_vel"][:, :2].norm(dim=1)
        limit = command[:, 1].clone()
        if i >= STOP_AT:
            j = i - STOP_AT
            path += speed * DT
            window[j % (STOP_WINDOW + 1)] = s["travel"][:, :2]
            if j == 200:
                settled_from = s["travel"][:, :2].clone()
            if j >= STOP_WINDOW:
                moved = (window[j % (STOP_WINDOW + 1)] - window[(j - STOP_WINDOW) % (STOP_WINDOW + 1)]).norm(dim=1)
                held = live & (s["yaw"].abs() < yaw_ok) & (s["travel"][:, 1].abs() < robot.stop_drift)
                first = (moved < 0.2) & torch.isnan(stop_distance) & held
                stop_distance[first] = path[first]
        if i % 250 == 0:
            segment_speed = speed.clone()
        t = (i % 250) * DT
        drive = torch.sin(raw.slope) * torch.cos(command[:, 0]) - raw.snow.grip[:, 0, 0] * torch.cos(raw.slope)
        reachable = segment_speed + 9.81 * drive * t
        if i % 250 >= 150:
            heading_err.append(torch.rad2deg(raw.heading_error())[:a])
            speed_err.append((speed - limit)[:a])
            tracked.append((live & (limit > 0))[:a])
            under_reachable.append((torch.minimum(limit, reachable) - speed)[:a])
        obs, _, _, _ = env.step(act(env.get_observations() if i in (0, STOP_AT) else obs))
        live &= ~raw.reset_terminated
        if i == 498:
            upright = live.clone()
            creep = (s["travel"][:, :2] - settled_from).norm(dim=1) / ((498 - STOP_AT - 200) * DT)

    h, v, c, u = (torch.stack(x) for x in (heading_err, speed_err, tracked, under_reachable))
    out = {
        "stop_rule": {
            "stopped": "trunk moved less than 0.2 m over 2 s, upright, within the yaw and drift limits",
            "yaw_deg": rounded(math.degrees(yaw_ok)),
            "drift_m": robot.stop_drift,
            "creep_ms": "median net speed 4-10 s after the stop command",
        },
        "tracking": {
            "runs": a,
            "fell_pct": percent(~live[:a]),
            "heading_error_deg": rounded(h[c].abs().mean()),
            "speed_error_ms": rounded(v[c].abs().mean()),
            "over_limit_ms": rounded(v[c].clamp(min=0).mean()),
            "under_reachable_ms": rounded(u[c].clamp(min=0).mean()),
        },
        "stops": [],
    }
    for k, (slope, speed, varied) in enumerate(STOP_CASES):
        b = slice(a + k * STOP_RUNS, a + (k + 1) * STOP_RUNS)
        ok = upright[b] & (stop_distance[b] < 5.0)
        out["stops"].append(
            {
                "slope_deg": slope,
                "speed_ms": speed,
                "varied_snow": varied,
                "stopped_pct": percent(ok),
                "upright_10s_pct": percent(upright[b]),
                "median_stop_m": rounded(stop_distance[b][ok].median()) if ok.any() else None,
                "creep_ms": rounded(creep[b][upright[b]].median()) if upright[b].any() else None,
            }
        )
    return out


SLALOM_SECONDS = 30.0


def configure_slalom(cfg):
    runs = args.runs or 48
    cfg.episode_length_s = SLALOM_SECONDS + 0.1
    reset = cfg.events.reset.params
    reset |= {"slope_deg": (5.0, 8.0), "start_speed": (1.0, 1.0), "yaw": 0.05}
    terrain = MOGUL_FIELD if args.moguls else reset["terrain"]
    if args.profile:
        base, mid, end, first, gap = args.profile
        reset["slope_deg"] = (base, base)
        steepness = SteepnessCfg(1.0, (mid, mid), (end, end), (first, first), (gap, gap))
        terrain = TerrainCfg(terrain.bump_height, terrain.wavelength, terrain.smooth_fraction, steepness)
    reset["terrain"] = terrain
    camera = getattr(cfg.commands.ski, "camera", None)
    cfg.commands.ski = slalom_task.SlalomCommandCfg(
        course=slalom_task.COURSES[args.course], course_seed=5000, pace=(args.pace, args.pace), camera=camera
    )
    return 20 * runs


def run_slalom(raw, env, act):
    n, dev = raw.num_envs, raw.device
    c = raw.command_manager.get_term("ski")
    live = torch.ones(n, dtype=torch.bool, device=dev)
    passed = torch.zeros_like(c.passed)
    finish = torch.full((n,), float("nan"), device=dev)
    speeds = []
    bumpy = raw.snow.bumps[:, 0, 0] > 0
    obs = env.get_observations()
    for i in range(int(SLALOM_SECONDS / DT)):
        obs, _, _, _ = env.step(act(obs))
        live &= ~raw.reset_terminated
        passed[live] = c.passed[live]
        new = live & c.finished & torch.isnan(finish)
        finish[new] = i * DT
        moving = live & torch.isnan(finish)
        speeds.append(torch.where(moving, raw.state()["lin_vel"][:, :2].norm(dim=1), torch.nan))
    per_course = torch.stack([passed[c.course_id == k].float().mean() for k in range(int(c.course_id.max()) + 1)])
    out = {
        "course": args.course,
        "pace_ms": args.pace,
        "runs": n,
        "gates_passed_pct": percent(passed),
        "smooth_pct": percent(passed[~bumpy]),
        "bumpy_pct": percent(passed[bumpy]),
        "worst_course_pct": rounded(100 * per_course.min()),
        "clean_runs_pct": percent(passed.all(1)),
        "fell_pct": percent(~live),
        "finished_pct": percent(~torch.isnan(finish)),
        "median_time_s": rounded(finish.nanmedian()),
        "mean_speed_ms": rounded(torch.stack(speeds).nanmean()),
    }
    if args.profile:
        _, _, _, first, gap = args.profile
        x = c.course[..., 0]
        parts = {"first": x < first, "second": (x >= first) & (x < first + gap), "third": x >= first + gap}
        out["part_gates_pct"] = {k: percent(passed[m]) for k, m in parts.items()}
    return out


TESTS = {
    "downhill": (configure_downhill, run_downhill, 1000),
    "commands": (configure_commands, run_commands, 2000),
    "slalom": (configure_slalom, run_slalom, 3000),
}
configure, run, default_seed = TESTS[args.test]
cfg.scene.num_envs = configure(cfg)
cfg.seed = args.seed if args.seed is not None else default_seed
cfg.events.push = None

with launch_simulation(cfg, args), torch.inference_mode():
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

    raw = SkiEnv(cfg)
    env = wrap_rsl_rl_env(raw, agent)
    runner = create_rsl_rl_runner(env, agent, inference=True)
    runner.load(args.checkpoint)
    result = {"test": args.test, "task": args.task, "overrides": overrides, "checkpoint": args.checkpoint}
    result |= {"seed": cfg.seed} | run(raw, env, runner.get_inference_policy(device=raw.device))
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
    env.close()
