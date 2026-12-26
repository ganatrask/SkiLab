"""Slalom: gates down the slope, alternating left and right of the fall line.

A guide turns the gates into the heading and speed commands of :class:`SkiCommand`, so a policy that can steer and
stop can be trained on to pass gates. Course positions are in slope axes relative to the start: ``x`` downhill,
``y`` to the left.
"""

from __future__ import annotations

import torch
from isaaclab.utils.configclass import configclass

from skilab.vision.camera import CameraCfg

from .mdp.commands import SkiCommand, SkiCommandCfg
from .mdp.observations import command

STANDARD = {"gates": 10, "spacing": (2.0, 3.0), "offset": (0.3, 0.5), "width": 0.6}
"""Test courses. Every gate's inner pole is off the fall line, so skiing straight down passes none."""

TIGHT = {"gates": 10, "spacing": (1.2, 2.0), "offset": (0.3, 0.5), "width": 0.6}
"""Test courses with closer gates."""

TRAIN = {"gates": 10, "spacing": (1.2, 3.0), "offset": (0.2, 0.6), "width": 0.6}
"""Training courses, a new one every episode."""

COURSES = {"standard": STANDARD, "tight": TIGHT}


def courses(n: int, gates: int, spacing, offset, width: float, seed: int | None, device="cpu") -> torch.Tensor:
    """Gate centres ``(n, gates, 2)``. Gates alternate sides; the first side is random. ``width`` is unused here."""
    g = None if seed is None else torch.Generator().manual_seed(seed)

    def uniform(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=g)

    first = torch.where(torch.rand(n, 1, generator=g) < 0.5, -1.0, 1.0)
    side = first * (1 - 2.0 * (torch.arange(gates) % 2))
    return torch.stack([uniform(*spacing, n, gates).cumsum(1), side * uniform(*offset, n, gates)], -1).to(device)


def aim(p: torch.Tensor, course: torch.Tensor, k: torch.Tensor, min_ahead=0.5, blend=0.6) -> torch.Tensor:
    """Heading [rad, positive left] from positions ``(n, 2)`` towards gate ``k``, blending to the next gate within
    ``blend`` metres of it."""
    n, g = course.shape[:2]
    rows = torch.arange(n, device=p.device)

    def gate(j):
        return course[rows, j.clamp(max=g - 1)]

    def heading(j):
        d = gate(j) - p
        return torch.where(j < g, torch.atan2(d[:, 1], d[:, 0].clamp(min=min_ahead)), 0.0)

    w = ((blend - (gate(k) - p)[:, 0]) / blend).clamp(0, 1) * 0.5
    return (1 - w) * heading(k) + w * heading(k + 1)


def crossed(x0, x1, trunk_y, ski_y, course, k, width: float, half_ski=0.01):
    """Whether gate ``k``'s line was crossed this step, and whether the trunk and both skis went between its poles."""
    n, g = course.shape[:2]
    gate = course[torch.arange(n, device=x0.device), k.clamp(max=g - 1)]
    over = (k < g) & (x0 < gate[:, 0]) & (x1 >= gate[:, 0])
    y = torch.cat([trunk_y[:, None], ski_y], 1)
    return over, over & ((y - gate[:, 1:]).abs() < width / 2 - half_ski).all(1)


class SlalomCommand(SkiCommand):
    """Steers for the next gate at the episode's pace; after the last gate, commands a stop."""

    cfg: SlalomCommandCfg

    def __init__(self, cfg: SlalomCommandCfg, env):
        super().__init__(cfg, env)
        n, dev, gates = self.num_envs, self.device, cfg.course["gates"]
        self.gate = torch.zeros(n, dtype=torch.long, device=dev)
        self.passed = torch.zeros(n, gates, dtype=torch.bool, device=dev)
        self.event = torch.zeros(n, device=dev)
        self._x = torch.zeros(n, device=dev)
        self._pace = torch.zeros(n, device=dev)
        fixed = cfg.course_seed is not None
        drawn = courses(cfg.num_courses if fixed else n, **cfg.course, seed=cfg.course_seed, device=dev)
        self.course_id = torch.arange(n, device=dev) % len(drawn)
        self.course = drawn[self.course_id]
        self.camera = None
        if cfg.camera is not None:
            from skilab.vision.head_camera import HeadCamera

            self.camera = HeadCamera(cfg.camera, env, 2 * gates)

    @property
    def finished(self) -> torch.Tensor:
        return self.gate >= self.passed.shape[1]

    def _resample_command(self, env_ids):
        k = len(self._x[env_ids])
        self.gate[env_ids] = 0
        self.passed[env_ids] = False
        self._x[env_ids] = 0.0
        self.event[env_ids] = 0.0
        self._command[env_ids, 0] = 0.0
        self._pace[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.pace)
        self._command[env_ids, 1] = self._pace[env_ids]
        if self.cfg.course_seed is None:
            self.course[env_ids] = courses(k, **self.cfg.course, seed=None, device=self.device)
        if self.camera is not None:
            self.camera.reset(env_ids)

    def _update_command(self):
        s, cfg = self._env.state(), self.cfg
        p = s["travel"][:, :2]
        rows = torch.arange(self.num_envs, device=self.device)
        ski_y = p[:, 1:] + torch.sin(s["yaw"])[:, None] * s["ski_ahead"] + torch.cos(s["yaw"])[:, None] * s["ski_left"]
        over, through = crossed(self._x, p[:, 0], p[:, 1], ski_y, self.course, self.gate, cfg.course["width"])
        self.passed[rows, self.gate.clamp(max=self.passed.shape[1] - 1)] |= through
        self.gate += over
        self.event = through.float() - (over & ~through).float()
        self._x = p[:, 0].clone()
        finished = self.finished
        heading = aim(p, self.course, self.gate).clamp(-cfg.max_heading, cfg.max_heading)
        self._command[:, 0] = torch.where(finished, 0.0, heading)
        self._command[:, 1] = torch.where(finished, 0.0, self._pace)
        if self.camera is not None:
            self.camera.step(self.course, cfg.course["width"], finished, cfg.max_heading)


@configclass
class SlalomCommandCfg(SkiCommandCfg):
    class_type: type = SlalomCommand
    course: dict = TRAIN
    """Course layout: number of gates, spacing and offset ranges, and gate width [m]."""
    course_seed: int | None = None
    """Seed of a fixed set of courses, or ``None`` for a new course every episode."""
    num_courses: int = 20
    """Number of fixed courses, cycled over the environments."""
    pace: tuple[float, float] = (1.0, 2.0)
    """Range of speed limits, drawn per episode [m/s]."""
    max_heading: float = 0.6
    """Largest heading the guide commands [rad]."""
    camera: CameraCfg | None = None
    """Spot the gates with the robot's head camera instead of being given them."""


def gates(env) -> torch.Tensor:
    """The next two gates from the trunk, turned with its heading: (ahead, left) each [m], ``(n, 4)``."""
    c, s = env.command_manager.get_term("ski"), env.state()
    n, g = c.course.shape[:2]
    rows = torch.arange(n, device=c.device)
    co, si = torch.cos(s["yaw"]), torch.sin(s["yaw"])
    out = []
    for k in (c.gate, c.gate + 1):
        d = c.course[rows, k.clamp(max=g - 1)] - s["travel"][:, :2]
        left = (k < g).float()
        out += [left * (co * d[:, 0] + si * d[:, 1]), left * (co * d[:, 1] - si * d[:, 0])]
    return torch.stack(out, -1).clamp(-4, 4)


def gates_policy(env) -> torch.Tensor:
    """The gates as the policy sees them: given, or spotted by the head camera (zeros for a gate not seen)."""
    c = env.command_manager.get_term("ski")
    if c.camera is None:
        return gates(env)
    return (c.camera.gates * c.camera.seen[..., None]).flatten(1).clamp(-4, 4)


def command_policy(env) -> torch.Tensor:
    """The command as the policy sees it; with the camera, the heading error comes from the gates spotted."""
    c = env.command_manager.get_term("ski")
    if c.camera is None:
        return command(env)
    e = c.camera.heading_error
    return torch.stack([torch.sin(e), torch.cos(e), c.command[:, 1]], -1)


def gate_event(env) -> torch.Tensor:
    """+1 on the step a gate is passed, -1 on the step one is missed."""
    return env.command_manager.get_term("ski").event


def gate_in_view(env) -> torch.Tensor:
    """1 while the head camera reports a gate and gates remain."""
    c = env.command_manager.get_term("ski")
    return (c.camera.seen[:, 0] & ~c.finished).float()
