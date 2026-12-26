"""Observation terms."""

from __future__ import annotations

from collections.abc import Callable

import torch
from isaaclab.envs import mdp
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import NoiseCfg


def imu(env) -> torch.Tensor:
    """Angular velocity and projected gravity in the root frame ``(n, 6)``."""
    return torch.cat([mdp.base_ang_vel(env), mdp.projected_gravity(env)], -1)


def imu_noise(data: torch.Tensor, cfg: ImuNoiseCfg) -> torch.Tensor:
    bound = torch.tensor([cfg.ang_vel] * 3 + [cfg.gravity] * 3, device=data.device)
    return data + (2 * torch.rand_like(data) - 1) * bound


@configclass
class ImuNoiseCfg(NoiseCfg):
    """Additive uniform noise on :func:`imu`, with one bound per reading."""

    func: Callable[[torch.Tensor, ImuNoiseCfg], torch.Tensor] = imu_noise
    ang_vel: float = 0.03
    gravity: float = 0.01


def command(env) -> torch.Tensor:
    """Sine and cosine of the heading error, and the speed limit ``(n, 3)``."""
    e = env.heading_error()
    return torch.stack([torch.sin(e), torch.cos(e), env.command_manager.get_command("ski")[:, 1]], -1)


def ski_load(env) -> torch.Tensor:
    """Normal load on each ski as a fraction of the robot's weight."""
    return env.state()["load"].clamp(max=4.0)


def ski_edge(env) -> torch.Tensor:
    """Edge angle of each ski [rad]."""
    return env.state()["edge"]


def ski_yaw(env) -> torch.Tensor:
    """Yaw of each ski relative to the trunk [rad]."""
    return env.state()["ski_yaw"]


def ski_stance(env) -> torch.Tensor:
    """Position of each ski relative to the trunk, left then ahead [dm]."""
    s = env.state()
    return 10 * torch.cat([s["ski_left"], s["ski_ahead"]], -1)


def snow(env) -> torch.Tensor:
    """The snow under the robot: local slope, friction, hardness, bump height and wavenumber, and trunk height."""
    slope = env.snow.local_slope(env.robot.data.root_link_pose_w.torch[:, :3])
    return torch.cat(
        [
            5 * slope[:, None],
            env.snow.grip[:, 0, :3],
            env.snow.hardness[:, :1],
            100 * env.snow.bumps[:, 0, :1],
            0.1 * env.snow.bumps[:, 0, 1:2],
            5 * env.state()["height"][:, None],
        ],
        -1,
    )
