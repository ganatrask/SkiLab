"""The head camera running inside a slalom task: frame timing, latency, frame loss and per-episode conditions."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import matrix_from_quat

from .camera import CameraCfg, aim_seen, pole_bases, render_labels, spot
from .rgb import pole_albedo, render_rgb, rotation_matrix, segment, sun_direction

CONDITIONS = ("distortion", "glare", "spray", "exposure", "blur", "shake", "colours", "trees", "misalignment")
"""Per-episode strength columns used when ``CameraCfg.vary`` is set."""


class HeadCamera:
    """Takes frames from a robot's head camera and spots the next two gates in them.

    After each :meth:`step`, ``gates`` ``(n, 2, 2)``, ``seen`` ``(n, 2)`` and ``heading_error`` ``(n,)`` hold what the
    policy is shown: the latest frame that has arrived, ``cfg.delay`` control steps after it was taken.
    """

    def __init__(self, cfg: CameraCfg, env, num_poles: int):
        mount = env.robot_module.camera
        if mount is None:
            raise ValueError(f"{env.robot_module.name} has no camera mount")
        n, dev = env.num_envs, env.device
        self.cfg, self.env, self.num_envs, self.device = cfg, env, n, dev
        self.body = env.robot.find_bodies(mount.body)[0][0]
        self.offset = torch.tensor(mount.position, device=dev)
        self.axes = torch.tensor(mount.axes, device=dev)
        self.gates = torch.zeros(n, 2, 2, device=dev)
        self.seen = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.heading_error = torch.zeros(n, device=dev)
        self.queue: list[tuple] = []
        self.frames = 0
        self.tilt = torch.zeros(n, 3, device=dev)
        self.misalignment = torch.eye(3, device=dev).repeat(n, 1, 1)
        self.sun = torch.zeros(n, 3, device=dev)
        self.light = torch.tensor(cfg.light, device=dev).repeat(n, 1)
        self.albedo = pole_albedo(n, num_poles, device=dev)
        self.trees = torch.zeros(n, cfg.trees, 4, device=dev)
        self.strength = torch.ones(n, len(CONDITIONS), device=dev)
        self.previous_pose = None
        self.labels = None
        self.rgb = None

    def reset(self, ids) -> None:
        """Clear what environments ``ids`` have seen and draw their conditions for the new episode."""
        cfg, dev, k = self.cfg, self.device, len(self.heading_error[ids])
        self.gates[ids] = 0.0
        self.seen[ids] = False
        self.heading_error[ids] = 0.0
        for _, gates, seen, error in self.queue:
            gates[ids], seen[ids], error[ids] = 0.0, False, 0.0
        self.tilt[ids] = torch.randn(k, 3, device=dev) * cfg.tilt_error
        elevation = torch.empty(k, device=dev).uniform_(*cfg.sun_elevation_deg)
        self.sun[ids] = sun_direction(elevation, torch.rand(k, device=dev) * 360)
        if cfg.vary:
            self.strength[ids] = torch.rand(k, len(CONDITIONS), device=dev)
        strength = self.strength[ids]
        if cfg.pole_colour_jitter:
            self.albedo[ids] = pole_albedo(k, self.albedo.shape[1], cfg.pole_colour_jitter * strength[:, 6], dev)
        if cfg.trees:
            shape = (k, cfg.trees)

            def uniform(lo, hi):
                return lo + (hi - lo) * torch.rand(shape, device=dev)

            side = torch.where(torch.rand(shape, device=dev) < 0.5, -1.0, 1.0)
            present = torch.rand(shape, device=dev) < strength[:, 7:8]
            self.trees[ids] = torch.stack(
                [
                    uniform(-3.0, 35.0),
                    side * uniform(2.0, 6.0),
                    torch.full(shape, -0.3, device=dev),
                    uniform(0.3, 0.7) * present,
                ],
                -1,
            )
        if cfg.misalign_deg:
            axis = torch.nn.functional.normalize(torch.randn(k, 3, device=dev), dim=-1)
            self.misalignment[ids] = rotation_matrix(axis * math.radians(cfg.misalign_deg) * strength[:, 8:9])

    def pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Camera positions ``(n, 3)`` and axes ``(n, 3, 3)`` in world, as mounted."""
        body = self.env.robot.data.body_link_pose_w.torch[:, self.body]
        r = matrix_from_quat(body[:, 3:7])
        return body[:, :3] + r @ self.offset, r @ self.axes

    def step(self, course: torch.Tensor, width: float, finished: torch.Tensor, max_heading: float) -> None:
        """Advance one control step: deliver frames that have arrived, then take a new frame every ``cfg.period``."""
        cfg, env, n = self.cfg, self.env, self.num_envs
        self.frames += 1
        if cfg.shutter_ms:
            blur_from, self.previous_pose = self.previous_pose, self.pose()
        while self.queue and self.queue[0][0] <= self.frames:
            _, gates, seen, error = self.queue.pop(0)
            lost = torch.rand(n, device=self.device) < cfg.frame_loss
            self.gates[~lost], self.seen[~lost], self.heading_error[~lost] = gates[~lost], seen[~lost], error[~lost]
        if self.frames % cfg.period:
            return

        cam_p, cam_r = self.previous_pose if cfg.shutter_ms else self.pose()
        true_r = cam_r @ self.misalignment
        if cfg.shake_deg:
            shake = torch.randn(n, 3, device=self.device) * math.radians(cfg.shake_deg) / math.sqrt(3)
            true_r = true_r @ rotation_matrix(shake * self.strength[:, 5:6])
        snow = env.snow
        profile = snow.profile[:, 0]
        poles = snow.on_profile(pole_bases(course, width, env.origin, env.axes))
        scene = (cfg, cam_p, true_r, snow.normal[:, 0], snow.offset[:, 0], snow.bumps[:, 0], poles)
        if cfg.image == "rgb":
            self.rgb = render_rgb(
                *scene,
                self.sun,
                self.light,
                cfg.noise,
                albedo=self.albedo,
                trees=self._world_trees(),
                motion=self._motion(blur_from, cam_p, true_r, cam_r) if cfg.shutter_ms else None,
                strength=self.strength[:, :4],
                profile=profile,
            )
            self.labels = segment(self.rgb)
        else:
            self.labels = render_labels(*scene, profile=profile)

        normal, offset = snow.tangent_plane(cam_p)
        assumed = torch.nn.functional.normalize(normal + self.tilt, dim=-1)
        foot = cam_p - ((cam_p * normal).sum(-1) - offset)[:, None] * normal
        yaw = env.state()["yaw"] + torch.randn(n, device=self.device) * cfg.yaw_noise
        trunk = env.robot.data.root_link_pose_w.torch[:, :3]
        gates, seen = spot(
            cfg, self.labels, cam_p, cam_r, assumed, (assumed * foot).sum(-1), trunk, env.axes, yaw, width
        )
        heading = (yaw + aim_seen(gates, seen, yaw)).clamp(-max_heading, max_heading)
        heading = torch.where(finished, 0.0, heading)
        self.queue.append((self.frames + cfg.delay, gates, seen, yaw - heading))

    def _world_trees(self):
        if not self.cfg.trees:
            return None
        env, t = self.env, self.trees
        return torch.cat([env.origin[:, None] + (env.axes[:, None] @ t[..., :3, None])[..., 0], t[..., 3:]], -1)

    def _motion(self, previous, cam_p, true_r, cam_r):
        if previous is None:
            return None
        jumped = ((previous[0] - cam_p).norm(dim=-1) > 0.1)[:, None]
        prev_r = torch.where(jumped[..., None], true_r, previous[1] @ cam_r.transpose(1, 2) @ true_r)
        frac = (self.cfg.shutter_ms / 1000 / self.env.step_dt * self.strength[:, 4]).clamp(max=1.0)
        return torch.where(jumped, cam_p, previous[0]), prev_r, frac
