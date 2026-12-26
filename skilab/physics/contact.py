"""Ski-snow contact force, batched over any number of skis.

Each ski is sampled at stations along both edges. Every sample point contributes

* **support**: a spring-damper along the snow normal that never pulls,
* **glide**: Coulomb friction along the point's running direction,
* **grip**: Coulomb friction across it, rising from ``grip_flat`` to ``grip_edge`` as the ski is tilted onto its edge.

The running direction of each point is rotated by its position along the ski over the sidecut radius, so an edged ski
carves an arc from its geometry alone. Both friction terms oppose the point's velocity and can only remove energy.

The force must be evaluated on every physics step; holding it across a control step destabilises the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .terrain import Surface, flat


@dataclass
class SkiContactCfg:
    """Ski geometry and snow contact parameters."""

    length: float = 0.20
    """Running length [m]."""
    width: float = 0.020
    """Width at the waist [m]."""
    sidecut_radius: float = 1.8
    """Radius of the arc an edged ski carves [m]."""
    glide_friction: float = 0.04
    """Friction coefficient along the ski."""
    grip_flat: float = 0.25
    """Friction coefficient across a flat ski."""
    grip_edge: float = 1.2
    """Friction coefficient across a fully edged ski."""
    edge_on: float = math.radians(3)
    """Edge angle where grip starts to rise [rad]."""
    edge_full: float = math.radians(15)
    """Edge angle of full grip [rad]."""
    stations: int = 9
    """Sample stations along the ski, each with one point per edge."""
    stiffness: float = 4000.0
    """Snow stiffness per ski [N/m]."""
    damping: float | None = None
    """Snow damping per ski [N s/m]. ``None`` gives 0.7 of critical damping for ``damping_mass``."""
    damping_mass: float = 0.05
    """Mass used to derive the default damping [kg]."""
    slip_speed: float = 0.05
    """Width of the smoothed friction law [m/s]. Below it friction fades, so a stopped ski may creep slowly."""

    def point_stiffness(self) -> float:
        """Stiffness of one sample point [N/m]."""
        return self.stiffness / (2 * self.stations)

    def point_damping(self) -> float:
        """Damping of one sample point [N s/m]."""
        c = 2 * 0.7 * math.sqrt(self.stiffness * self.damping_mass) if self.damping is None else self.damping
        return c / (2 * self.stations)


class SkiContact:
    """Reference implementation of the contact force in PyTorch.

    The simulator uses the Warp kernel in :mod:`skilab.physics.kernels`; this class is the readable reference it is
    tested against.
    """

    def __init__(self, cfg: SkiContactCfg, device: str = "cpu", dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        x = torch.linspace(-0.48, 0.48, cfg.stations, device=device, dtype=dtype) * cfg.length
        edges = [torch.stack([x, torch.full_like(x, s * cfg.width / 2), torch.zeros_like(x)], -1) for s in (-1, 1)]
        self.points = torch.stack(edges, 1).reshape(-1, 3)
        self.k = cfg.point_stiffness()
        self.c = cfg.point_damping()

    def __call__(
        self,
        pos: torch.Tensor,
        rot: torch.Tensor,
        lin_vel: torch.Tensor,
        ang_vel: torch.Tensor,
        ref: torch.Tensor,
        surface: Surface | None = None,
        detail: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """World-frame wrench on each ski.

        Args:
            pos: Centre of the running surface ``(..., 3)``.
            rot: Ski orientation ``(..., 3, 3)``; columns are forward, left and up.
            lin_vel: Linear velocity of the body at ``ref`` ``(..., 3)``.
            ang_vel: Angular velocity of the body ``(..., 3)``.
            ref: Point the torque is taken about, usually the body's centre of mass ``(..., 3)``.
            surface: Snow surface, flat by default.
            detail: Also return friction power and stored spring energy.

        Returns:
            Force ``(..., 3)``, torque ``(..., 3)`` and diagnostics: total normal load and mean edge angle, plus
            friction power and spring energy when ``detail`` is set.
        """
        c = self.cfg
        surface = surface or flat()
        p = pos.unsqueeze(-2) + self.points @ rot.transpose(-1, -2)
        r = p - ref.unsqueeze(-2)
        v = lin_vel.unsqueeze(-2) + torch.linalg.cross(ang_vel.unsqueeze(-2).expand_as(r), r)
        depth, n = surface(p)
        vn = (v * n).sum(-1)
        fn = torch.where(depth > 0, (self.k * depth - self.c * vn).clamp(min=0), torch.zeros_like(depth))

        fwd, up = rot[..., :, 0].unsqueeze(-2), rot[..., :, 2].unsqueeze(-2)
        t0 = fwd - (fwd * n).sum(-1, keepdim=True) * n
        t0 = t0 / t0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        l0 = torch.linalg.cross(n, t0)
        edge = torch.atan2((up * l0).sum(-1), (up * n).sum(-1))
        q = ((edge.abs() - c.edge_on) / (c.edge_full - c.edge_on)).clamp(0, 1)
        q = q * q * (3 - 2 * q)
        turn = torch.sign(edge) * q * self.points[:, 0] / (c.sidecut_radius * torch.cos(edge).clamp(min=0.2))
        ca, sa = torch.cos(turn).unsqueeze(-1), torch.sin(turn).unsqueeze(-1)
        t, lat = ca * t0 + sa * l0, -sa * t0 + ca * l0
        vt, vl = (v * t).sum(-1), (v * lat).sum(-1)
        ft = -c.glide_friction * fn * torch.tanh(vt / c.slip_speed)
        fl = -(c.grip_flat + (c.grip_edge - c.grip_flat) * q) * fn * torch.tanh(vl / c.slip_speed)
        f = fn.unsqueeze(-1) * n + ft.unsqueeze(-1) * t + fl.unsqueeze(-1) * lat

        force, torque = f.sum(-2), torch.linalg.cross(r, f).sum(-2)
        info = {"load": fn.sum(-1), "edge": edge.mean(-1)}
        if detail:
            info["friction_power"] = (ft * vt + fl * vl).sum(-1)
            info["spring_energy"] = 0.5 * self.k * (depth.clamp(min=0) ** 2).sum(-1)
        return force, torque, info
