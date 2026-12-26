"""Reward terms."""

from __future__ import annotations

import torch


def _command(env) -> torch.Tensor:
    return env.command_manager.get_command("ski")


def stopping(env) -> torch.Tensor:
    """Environments commanded to stop."""
    return _command(env)[:, 1] == 0


def upright(env, width: float = 0.05) -> torch.Tensor:
    """1 with the trunk upright, falling off with the cosine of its tilt."""
    return torch.exp(-(1 - env.state()["rot"][:, 2, 2]) / width)


def heading(env, std: float = 0.25) -> torch.Tensor:
    """Heading tracking. While stopping, errors up to the robot's ``stop_yaw`` are free."""
    e = env.heading_error().abs()
    e = torch.where(stopping(env), (e - env.robot_module.stop_yaw).clamp(min=0), e)
    return torch.exp(-((e / std) ** 2))


def stopped(env, std: float = 0.3) -> torch.Tensor:
    """While stopping: 1 at rest, falling off with speed."""
    return torch.exp(-env.state()["lin_vel"][:, :2].norm(dim=1) / std) * stopping(env)


def progress(env) -> torch.Tensor:
    """Speed along the commanded heading relative to the limit, clipped to ``[-1, 1]``; 0 while stopping."""
    h, limit = _command(env).unbind(-1)
    v = env.state()["lin_vel"]
    along = v[:, 0] * torch.cos(h) + v[:, 1] * torch.sin(h)
    return (along / limit.clamp(min=0.5)).clamp(-1, 1) * (limit > 0)


def excess_speed(env) -> torch.Tensor:
    return env.state()["lin_vel"][:, :2].norm(dim=1) - _command(env)[:, 1]


def overspeed(env) -> torch.Tensor:
    """Speed above the limit [m/s]."""
    return excess_speed(env).clamp(0, 10)


def cruising(env) -> torch.Tensor:
    """1 well below the speed limit, 0 from the limit up; 0 while stopping."""
    return (-2 * excess_speed(env)).clamp(0, 1) * ~stopping(env)


def speed_match(env, std: float) -> torch.Tensor:
    """1 at the speed limit, falling off on both sides; 0 while stopping."""
    return torch.exp(-((excess_speed(env) / std) ** 2)) * ~stopping(env)


def skis_not_parallel(env) -> torch.Tensor:
    """Angle between the skis [rad] while cruising, so that a snowplough to brake costs nothing."""
    y = env.state()["ski_yaw"]
    return (y[:, 0] - y[:, 1]).abs().clamp(max=1.0) * cruising(env)


def ski_unloaded(env) -> torch.Tensor:
    """1 while a ski carries less than a tenth of the weight."""
    return (env.state()["load"].amin(1) < 0.1).float()


def edges_disagree(env) -> torch.Tensor:
    """Difference of the edge angles [rad] while cruising."""
    e = env.state()["edge"]
    return (e[:, 0] - e[:, 1]).abs().clamp(max=1.0) * cruising(env)


def scissor(env) -> torch.Tensor:
    """Fore-aft offset of the skis beyond a tenth of a ski length, in ski lengths."""
    x = env.state()["ski_ahead"]
    return ((x[:, 0] - x[:, 1]).abs() / env.cfg.contact.length - 0.1).clamp(0, 0.75)


def stance(env, low: float, high: float) -> torch.Tensor:
    """Ski spacing outside ``[low, high]`` [m]; crossed skis count as negative spacing."""
    y = env.state()["ski_left"]
    width = y.amax(1) - y.amin(1)
    width = torch.where(y[:, 0] > y[:, 1], width, -width)
    return (low - width).clamp(0, 0.1) + (width - high).clamp(0, 0.1)


def pose(env, std: float) -> torch.Tensor:
    """1 in the standing pose, falling off with the mean squared joint offset."""
    data = env.robot.data
    e = (data.joint_pos.torch - data.default_joint_pos.torch)[:, env.joint_ids]
    return torch.exp(-(e**2).mean(1) / std**2)
