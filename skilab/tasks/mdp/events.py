"""Episode resets: new snow for every environment and a standing start on it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

from skilab.physics import GROOMED, SurfaceCfg
from skilab.physics.kernels import grip_vector


@dataclass
class SteepnessCfg:
    """A slope whose steepness changes twice along the run. Angles [deg] and distances [m] are drawn uniformly."""

    fraction: float = 0.5
    """Fraction of episodes with a steepness profile."""
    mid_deg: tuple[float, float] = (3.0, 12.0)
    """Steepness after the first change."""
    end_deg: tuple[float, float] = (3.0, 10.0)
    """Steepness after the second change."""
    first_m: tuple[float, float] = (3.0, 12.0)
    """Distance from the start to the first change."""
    gap_m: tuple[float, float] = (5.0, 12.0)
    """Distance between the changes."""


@dataclass
class TerrainCfg:
    """Bumps and steepness changes drawn per episode."""

    bump_height: tuple[float, float] = (0.001, 0.006)
    """Range of peak bump heights [m] for episodes with bumps."""
    wavelength: tuple[float, float] = (0.5, 1.0)
    """Range of bump wavelengths [m]."""
    smooth_fraction: float = 0.5
    """Fraction of episodes without bumps."""
    steepness: SteepnessCfg | None = None
    """Steepness changes along the run; ``None`` keeps a plane."""


PLANE = TerrainCfg()
"""Planes with small bumps on half of the episodes."""

STEEPNESS = TerrainCfg(steepness=SteepnessCfg())
"""As :data:`PLANE`, with the steepness changing twice along the run in half of the episodes."""

MOGULS = TerrainCfg(bump_height=(0.001, 0.03))
"""Bumps of up to 3 cm."""

SMOOTH = TerrainCfg(bump_height=(0.0, 0.0), smooth_fraction=1.0)
"""Smooth planes, for testing."""

MOGUL_FIELD = TerrainCfg(bump_height=(0.015, 0.03), wavelength=(0.6, 1.0), smooth_fraction=0.0)
"""Every episode on bumps of 1.5-3 cm, for testing."""


def reset_on_snow(
    env,
    env_ids,
    slope_deg: tuple[float, float],
    start_speed: tuple[float, float],
    yaw: float,
    joint_noise: float,
    terrain: TerrainCfg = PLANE,
    surface: SurfaceCfg | None = GROOMED,
    smooth_first: int | None = None,
):
    """Give each environment new snow and place the robot on it, gliding downhill.

    Args:
        slope_deg: Range of base slopes [deg].
        start_speed: Range of initial speeds along the initial heading [m/s].
        yaw: Initial heading drawn from ``[-yaw, yaw]`` [rad].
        joint_noise: Joint angles drawn from ``[-joint_noise, joint_noise]`` around the standing pose [rad].
        terrain: Bumps and steepness changes.
        surface: Ranges of friction and hardness; ``None`` uses the contact configuration's own values.
        smooth_first: Make environments below this index smooth and all others bumpy, for evaluation.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)[env_ids]
    k, dev, ids = len(env_ids), env.device, env_ids.long()

    def uniform(lo, hi):
        return torch.empty(k, device=dev).uniform_(lo, hi)

    slope = torch.deg2rad(uniform(*slope_deg))
    c, s, one, zero = torch.cos(slope), torch.sin(slope), torch.ones_like(slope), torch.zeros_like(slope)
    env.slope[ids] = slope
    env.axes[ids] = torch.stack([c, zero, s, zero, one, zero, -s, zero, c], -1).view(-1, 3, 3)
    smooth = uniform(0, 1) < terrain.smooth_fraction if smooth_first is None else ids < smooth_first
    height = torch.where(smooth, zero, uniform(*terrain.bump_height))
    wave = uniform(*terrain.wavelength)
    bumps = torch.stack([height, 2 * math.pi / wave, uniform(0, 2 * math.pi), uniform(0, 2 * math.pi)], -1)
    origin = env.scene.env_origins[ids]
    env.origin[ids] = origin
    own = grip_vector(env.cfg.contact)
    if surface is None:
        grip = torch.tensor([own], device=dev).repeat(k, 1)
        hardness = one
    else:
        grip = torch.stack(
            [uniform(*surface.glide), uniform(*surface.grip_flat), uniform(*surface.grip_edge), own[3] * one], -1
        )
        hardness = torch.exp(uniform(*(math.log(h) for h in surface.hardness)))
    steepness = None
    if terrain.steepness is not None:
        st = terrain.steepness
        t1 = torch.tan(torch.deg2rad(uniform(*st.mid_deg)) - slope)
        t2 = torch.tan(torch.deg2rad(uniform(*st.end_deg)) - slope) - t1
        x1 = uniform(*st.first_m)
        on = (uniform(0, 1) < st.fraction).float()
        steepness = torch.stack([t1 * on, x1, t2 * on, x1 + uniform(*st.gap_m)], -1)
    env.snow.set_snow(ids, slope=slope, origin=origin, bumps=bumps, grip=grip, hardness=hardness, profile=steepness)

    robot = env.robot_module
    normal = env.axes[ids][:, :, 2]
    everywhere = torch.zeros(env.num_envs, 3, device=dev)
    everywhere[ids] = origin
    lift = robot.sole_height + robot.ski_thickness - env.snow.height(everywhere)[ids] + 0.4 * height + 0.0003
    heading = uniform(-yaw, yaw)
    speed = uniform(*start_speed)
    quat = quat_mul(quat_from_euler_xyz(zero, slope, zero), quat_from_euler_xyz(zero, zero, heading))
    direction = (env.axes[ids] @ torch.stack([torch.cos(heading), torch.sin(heading), zero], -1)[..., None])[..., 0]
    env.robot.write_root_pose_to_sim_index(
        root_pose=torch.cat([origin + normal * lift[:, None], quat], 1), env_ids=env_ids
    )
    velocity = torch.cat([direction * speed[:, None], torch.zeros(k, 3, device=dev)], 1)
    env.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    joints = env.robot.data.default_joint_pos.torch[ids]
    joints = joints + torch.empty_like(joints).uniform_(-joint_noise, joint_noise)
    env.robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)
    env.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints), env_ids=env_ids)
    env.snow.load[ids] = env.weight / env.snow.shape[1]
    env.snow.edge[ids] = 0.0
