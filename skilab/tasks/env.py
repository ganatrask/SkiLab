"""The skiing environment: an Isaac Lab manager-based environment with snow under every ski.

There is no ground geometry. Skis touch the snow only through :class:`skilab.sim.SnowForce`, so anything a ground
would stop ends the episode instead: the trunk tipping over, any body except the feet reaching the snow, or one ski
passing through the other.
"""

from __future__ import annotations

import functools

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_mul

from skilab.robots import load_robot
from skilab.sim import SnowForce

SHAPE_SPHERE, SHAPE_CAPSULE, SHAPE_CYLINDER, SHAPE_BOX = 3, 4, 6, 7


def body_outline(model, feet: set[str]) -> tuple[list[str], np.ndarray]:
    """Extreme points of every body except the feet, from its collision shapes in the first world.

    Returns:
        The body name of each point and the points ``(k, 3)`` in their body frames.
    """
    import warp as wp

    directions = np.array(
        [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], dtype=float
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    body = model.shape_body.numpy()
    transform = model.shape_transform.numpy()
    scale = model.shape_scale.numpy()
    world = model.body_world.numpy()
    kind = model.shape_type.numpy()
    vertices: dict[int, list[np.ndarray]] = {}
    for i, source in enumerate(model.shape_source):
        b = int(body[i])
        if b < 0 or world[b] != 0 or model.body_label[b].rsplit("/", 1)[-1] in feet:
            continue
        rot = np.array(wp.quat_to_matrix(wp.quat(*map(float, transform[i][3:])))).reshape(3, 3)
        radius, half_height = float(scale[i][0]), float(scale[i][1])
        cap = np.c_[np.zeros_like(directions[:, :2]), half_height * np.sign(directions[:, 2])]
        if source is not None:
            v = np.asarray(source.vertices) * scale[i]
        elif kind[i] == SHAPE_SPHERE:
            v = radius * directions
        elif kind[i] == SHAPE_CAPSULE:
            v = radius * directions + cap
        elif kind[i] == SHAPE_CYLINDER:
            side = directions[:, :2] / np.maximum(np.linalg.norm(directions[:, :2], axis=1, keepdims=True), 1e-9)
            v = np.c_[radius * side, cap[:, 2]]
        elif kind[i] == SHAPE_BOX:
            v = np.sign(directions) * scale[i]
        else:
            continue
        vertices.setdefault(b, []).append(v @ rot.T + transform[i][:3])
    names, points = [], []
    for b, parts in vertices.items():
        v = np.concatenate(parts)
        extreme = np.unique(v[(v @ directions.T).argmax(0)], axis=0)
        names += [model.body_label[b].rsplit("/", 1)[-1]] * len(extreme)
        points.append(extreme)
    return names, np.concatenate(points)


class SkiEnv(ManagerBasedRLEnv):
    """Manager-based RL environment for a robot on skis.

    Attributes set before the managers load: ``robot_module``, ``robot``, ``snow``, the per-environment ``slope``
    [rad], slope ``axes`` ``(n, 3, 3)`` (downhill, left, normal as columns) and course ``origin`` ``(n, 3)``.
    """

    def load_managers(self):
        robot = self.robot_module = load_robot(self.cfg.robot)
        self.robot = self.scene["robot"]
        n, dev = self.num_envs, self.device
        self.snow = SnowForce(self.sim, robot, self.cfg.contact)
        self.slope = torch.zeros(n, device=dev)
        self.axes = torch.eye(3, device=dev).repeat(n, 1, 1)
        self.origin = torch.zeros(n, 3, device=dev)
        self.feet = [self.robot.find_bodies(m.foot_body)[0][0] for m in robot.mounts]
        self.mount_pos = torch.tensor([m.pose[0] for m in robot.mounts], device=dev)
        self.mount_quat = torch.tensor([m.pose[1] for m in robot.mounts], device=dev)
        self.joint_ids = self.robot.find_joints(list(robot.action_joints), preserve_order=True)[0]
        names, points = body_outline(self.sim.backend_manager.backend.model, {m.foot_body for m in robot.mounts})
        self.outline_body = torch.tensor([self.robot.body_names.index(b) for b in names], device=dev)
        self.outline = torch.tensor(points, dtype=torch.float32, device=dev)
        self._held = None
        if self.cfg.held_joints:
            joints = list(robot.action_joints)
            scale = self.cfg.actions.joint_pos.scale
            self._held = (
                torch.tensor([joints.index(j) for j in self.cfg.held_joints], device=dev),
                torch.tensor([a / scale for a in self.cfg.held_joints.values()], device=dev),
            )
        self._state = None
        super().load_managers()

    def step(self, action):
        self._state = None
        if self._held is not None:
            action = action.clone()
            action[:, self._held[0]] = self._held[1]
        return super().step(action)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._state = None

    def invalidate_state(self) -> None:
        """Recompute :meth:`state` on its next call, e.g. after writing the robot state directly."""
        self._state = None

    def state(self) -> dict[str, torch.Tensor]:
        """Trunk and skis in slope axes, computed once per step.

        Keys: ``rot`` trunk orientation ``(n, 3, 3)``; ``yaw`` trunk heading from the fall line; ``lin_vel`` and
        ``ang_vel`` ``(n, 3)``; ``height`` of the trunk above the snow; ``travel`` ``(n, 3)`` from the course origin;
        ``lowest`` height of the body outline above the snow; per ski ``(n, k)``: ``ski_yaw`` relative to the trunk,
        ``ski_ahead`` and ``ski_left`` position relative to the trunk in its heading frame, ``load`` as a fraction of
        the robot's weight and ``edge`` angle [rad].
        """
        if self._state is not None:
            return self._state
        data, to_slope = self.robot.data, self.axes.transpose(1, 2)
        pose, vel = data.root_link_pose_w.torch, data.root_link_vel_w.torch
        rot = to_slope @ matrix_from_quat(pose[:, 3:7])
        feet = data.body_link_pose_w.torch[:, self.feet]
        n, k = feet.shape[:2]
        foot_quat = feet[..., 3:7].reshape(-1, 4)
        ski_rot = to_slope[:, None] @ matrix_from_quat(quat_mul(foot_quat, self.mount_quat.repeat(n, 1))).view(
            n, k, 3, 3
        )
        ski_pos = feet[..., :3] + quat_apply(foot_quat, self.mount_pos.repeat(n, 1)).view(n, k, 3)
        rel = (ski_pos - pose[:, None, :3]) @ self.axes
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        ski_yaw = torch.atan2(ski_rot[..., 1, 0], ski_rot[..., 0, 0]) - yaw[:, None]
        bodies = data.body_link_pose_w.torch
        outline = (matrix_from_quat(bodies[..., 3:7])[:, self.outline_body] @ self.outline[..., None])[..., 0]
        self._state = {
            "rot": rot,
            "yaw": yaw,
            "lin_vel": (vel[:, None, :3] @ self.axes)[:, 0],
            "ang_vel": (vel[:, None, 3:] @ self.axes)[:, 0],
            "height": self.snow.height(pose[:, :3]),
            "travel": ((pose[:, None, :3] - self.origin[:, None]) @ self.axes)[:, 0],
            "lowest": self.snow.height(outline + bodies[:, self.outline_body, :3]).amin(1),
            "ski_yaw": torch.atan2(torch.sin(ski_yaw), torch.cos(ski_yaw)),
            "ski_ahead": c * rel[..., 0] + s * rel[..., 1],
            "ski_left": -s * rel[..., 0] + c * rel[..., 1],
            "load": self.snow.load / self.weight,
            "edge": self.snow.edge,
        }
        return self._state

    @functools.cached_property
    def weight(self) -> float:
        """Weight of one robot with its skis [N]."""
        import warp as wp

        mass = wp.to_torch(self.sim.backend_manager.backend.model.body_mass).sum()
        return float(mass) / self.num_envs * 9.81

    def heading_error(self) -> torch.Tensor:
        """Trunk heading minus commanded heading, wrapped to ``(-pi, pi]``."""
        e = self.state()["yaw"] - self.command_manager.get_command("ski")[:, 0]
        return torch.atan2(torch.sin(e), torch.cos(e))
