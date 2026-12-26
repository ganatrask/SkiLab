"""Termination terms. Each stands for something a ground would have stopped."""

from __future__ import annotations

import math

import torch


def skis_overlap(ahead, left, yaw, length: float, width: float) -> torch.Tensor:
    """Separating-axis test for two skis seen from above; centres and headings ``(n, 2)``."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    u, v = torch.stack([c, s], -1), torch.stack([-s, c], -1)
    d = torch.stack([ahead[:, 0] - ahead[:, 1], left[:, 0] - left[:, 1]], -1)
    hit = torch.ones(len(ahead), dtype=torch.bool, device=ahead.device)
    for axis in (u[:, 0], u[:, 1], v[:, 0], v[:, 1]):
        reach = sum(
            length / 2 * (u[:, i] * axis).sum(-1).abs() + width / 2 * (v[:, i] * axis).sum(-1).abs() for i in (0, 1)
        )
        hit &= (d * axis).sum(-1).abs() < reach
    return hit


def tipped(env, max_tilt_deg: float) -> torch.Tensor:
    """The trunk tilted beyond ``max_tilt_deg`` from the slope normal."""
    return env.state()["rot"][:, 2, 2] < math.cos(math.radians(max_tilt_deg))


def body_in_snow(env) -> torch.Tensor:
    """A body other than the feet reached the snow."""
    return env.state()["lowest"] < 0.0


def skis_crossed(env) -> torch.Tensor:
    """The skis overlap, or the left ski is right of the right one."""
    s, c = env.state(), env.cfg.contact
    overlap = skis_overlap(s["ski_ahead"], s["ski_left"], s["ski_yaw"], c.length, c.width)
    return overlap | (s["ski_left"][:, 0] < s["ski_left"][:, 1])


def state_not_finite(env) -> torch.Tensor:
    """The simulation produced non-finite joint or root states."""
    data = env.robot.data
    values = (data.joint_pos.torch, data.joint_vel.torch, data.root_link_pose_w.torch, data.root_link_vel_w.torch)
    return ~torch.stack([torch.isfinite(v).all(dim=1) for v in values], 1).all(dim=1)
