"""Applies the ski-snow force inside Newton's solver loop.

The force is registered as a Newton state-force callback, which runs before every solver step, including when the
steps replay from a captured CUDA graph. An Isaac Lab action term would only update once per control step.
"""

from __future__ import annotations

import math

import torch
import warp as wp

from skilab.physics.contact import SkiContactCfg
from skilab.physics.kernels import grip_vector, make_params, ski_forces
from skilab.physics.terrain import profile_height


class SnowForce:
    """Snow under every ski of every environment.

    Per-ski snow parameters are exposed as writable PyTorch views shaped ``(num_envs, num_skis, ...)``: ``normal``,
    ``offset``, ``bumps``, ``grip``, ``hardness`` and ``profile``. Outputs of the last physics step are ``wrench``
    (force and torque about the foot's centre of mass), ``load``, ``edge`` and the evaluation counter ``calls``.
    """

    def __init__(self, sim, robot, contact: SkiContactCfg, slope: float = 0.0):
        """Create after the simulation is initialised.

        Args:
            sim: Isaac Lab simulation context backed by Newton.
            robot: :class:`skilab.robots.RobotModule` whose feet carry the skis.
            contact: Ski and snow parameters.
            slope: Initial snow plane through the world origin, falling towards ``+x`` [rad].
        """
        self.manager = sim.backend_manager
        model = self.manager.backend.model
        self.model = model
        self.device = str(model.device)
        world = model.body_world.numpy()

        ids, mounts, order = [], [], []
        for k, mount in enumerate(robot.mounts):
            (x, y, z), quat = mount.pose
            q = wp.quat(*quat)
            surface = wp.vec3(x, y, z) + wp.quat_rotate(q, wp.vec3(0.0, 0.0, -robot.ski_thickness))
            for b, label in enumerate(model.body_label):
                if label.rsplit("/", 1)[-1] == mount.foot_body:
                    ids.append(b)
                    mounts.append(wp.transform(surface, q))
                    order.append((int(world[b]), k))
        n_skis = len(robot.mounts)
        if len(ids) != n_skis * model.world_count or len(set(order)) != len(ids):
            raise RuntimeError(f"expected {n_skis} ski bodies in each of {model.world_count} worlds, found {len(ids)}")
        perm = sorted(range(len(ids)), key=order.__getitem__)
        self.shape = (model.world_count, n_skis)
        count = len(ids)

        def zeros(dtype):
            return wp.zeros(count, dtype=dtype, device=self.device)

        def full(value, dtype):
            return wp.full(count, value, dtype=dtype, device=self.device)

        self.params = make_params(contact)
        self._body = wp.array([ids[i] for i in perm], dtype=int, device=self.device)
        self._mount = wp.array([mounts[i] for i in perm], dtype=wp.transform, device=self.device)
        self._outputs = (zeros(wp.spatial_vector), zeros(float), zeros(float), zeros(int))
        self._snow = (
            full(wp.vec3(math.sin(slope), 0.0, math.cos(slope)), wp.vec3),
            zeros(float),
            full(wp.vec4(0.0, 1.0, 0.0, 0.0), wp.vec4),
            full(wp.vec4(*grip_vector(contact)), wp.vec4),
            full(1.0, float),
            zeros(wp.vec4),
        )

        wrench, load, edge, calls = (wp.to_torch(a) for a in self._outputs)
        self.wrench = wrench.view(*self.shape, 6)
        self.load = load.view(self.shape)
        self.edge = edge.view(self.shape)
        self.calls = calls.view(self.shape)
        normal, offset, bumps, grip, hardness, profile = (wp.to_torch(a) for a in self._snow)
        self.normal = normal.view(*self.shape, 3)
        self.offset = offset.view(self.shape)
        self.bumps = bumps.view(*self.shape, 4)
        self.grip = grip.view(*self.shape, 4)
        self.hardness = hardness.view(self.shape)
        self.profile = profile.view(*self.shape, 4)
        self.body_ids = wp.to_torch(self._body).view(self.shape).long()
        self.manager.register_state_force_callback(self._apply)

    def set_snow(self, ids, slope=None, origin=None, bumps=None, grip=None, hardness=None, profile=None):
        """Give environments ``ids`` their own snow.

        Args:
            ids: Environment indices ``(k,)``.
            slope: Base slope ``(k,)`` [rad], together with ``origin``.
            origin: A point on the base plane ``(k, 3)``.
            bumps: ``(k, 4)``: height [m], wavenumber [1/m] and two phases [rad].
            grip: ``(k, 4)``: glide friction, flat grip, edged grip and 1 / sidecut radius.
            hardness: ``(k,)`` stiffness scale.
            profile: ``(k, 4)`` steepness profile ``(t1, x1, t2, x2)`` with ``x1`` and ``x2`` measured downhill from
                ``origin``. Requires ``slope``. A new slope without a profile removes the profile.
        """
        if slope is not None:
            n = torch.stack([torch.sin(slope), torch.zeros_like(slope), torch.cos(slope)], -1)
            self.normal[ids] = n[:, None]
            self.offset[ids] = (n * origin).sum(-1, keepdim=True)
            pr = torch.zeros(len(n), 4, device=n.device) if profile is None else profile.clone()
            x0 = origin[:, 0] * n[:, 2] - origin[:, 2] * n[:, 0]
            pr[:, 1] += x0
            pr[:, 3] += x0
            self.profile[ids] = pr[:, None]
        elif profile is not None:
            raise ValueError("a profile needs the slope and origin it is measured from")
        if bumps is not None:
            self.bumps[ids] = bumps[:, None]
        if grip is not None:
            self.grip[ids] = grip[:, None]
        if hardness is not None:
            self.hardness[ids] = hardness[:, None]

    def _downhill(self, p: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return p[..., 0] * n[..., 2] - p[..., 2] * n[..., 0]

    def height(self, p: torch.Tensor) -> torch.Tensor:
        """Height of world points ``(n, 3)`` or ``(n, k, 3)`` above each environment's snow, along its slope normal."""
        n, b, o, pr = self.normal[:, 0], self.bumps[:, 0], self.offset[:, 0], self.profile[:, 0]
        if p.dim() == 3:
            n, b, o, pr = n[:, None], b[:, None], o[:, None], pr[:, None]
        x, y, k = self._downhill(p, n), p[..., 1], b[..., 1]
        waves = (
            torch.sin(k * x + b[..., 2])
            + torch.sin(k * (0.6 * x + 0.8 * y) + b[..., 3])
            + torch.sin(k * (0.6 * x - 0.8 * y) + b[..., 2] + b[..., 3])
        )
        return (p * n).sum(-1) - o - b[..., 0] / 3 * waves - profile_height(x, pr.unbind(-1))[0]

    def local_slope(self, p: torch.Tensor) -> torch.Tensor:
        """Downhill steepness [rad] of each environment's snow under world points ``(n, 3)``, ignoring bumps."""
        n, pr = self.normal[:, 0], self.profile[:, 0]
        return torch.atan2(n[..., 0], n[..., 2]) + torch.atan(-profile_height(self._downhill(p, n), pr.unbind(-1))[1])

    def on_profile(self, p: torch.Tensor) -> torch.Tensor:
        """Move world points ``(n, k, 3)`` from each environment's base plane onto its steepness profile."""
        n, pr = self.normal[:, None, 0], self.profile[:, None, 0]
        return p + profile_height(self._downhill(p, n), pr.unbind(-1))[0][..., None] * n

    def tangent_plane(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The snow plane under world points ``(n, 3)``, ignoring bumps.

        Returns:
            Unit normal ``(n, 3)`` and offset ``(n,)``: points ``q`` on the plane satisfy ``q . normal = offset``.
        """
        n, o, pr = self.normal[:, 0], self.offset[:, 0], self.profile[:, 0]
        u = torch.stack([n[:, 2], torch.zeros_like(n[:, 0]), -n[:, 0]], -1)
        h, g = profile_height((p * u).sum(-1), pr.unbind(-1))
        m = torch.nn.functional.normalize(n - g[:, None] * u, dim=-1)
        q = p - ((p * n).sum(-1) - o - h)[:, None] * n
        return m, (q * m).sum(-1)

    def _apply(self, state) -> None:
        wp.launch(
            ski_forces,
            dim=self._body.shape[0],
            device=self.device,
            inputs=[
                state.body_q,
                state.body_qd,
                self.model.body_com,
                self._body,
                self._mount,
                self.params,
                *self._snow,
                state.body_f,
                *self._outputs,
            ],
        )

    def close(self) -> None:
        """Stop applying the force."""
        self.manager.unregister_state_force_callback(self._apply)
