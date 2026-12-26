"""Left-right mirror symmetry of observations and actions, for symmetric data augmentation in PPO."""

from __future__ import annotations

import torch

JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
"""Terms with one value per action joint, mirrored with the robot's mirror map."""

MIRROR = {
    "imu": (-1, 1, -1, 1, -1, 1),
    "ang_vel": (-1, 1, -1),
    "gravity": (1, -1, 1),
    "lin_vel": (1, -1, 1),
    "command": (-1, 1, 1),
    "ski_load": ("swap", 1),
    "ski_edge": ("swap", -1),
    "ski_yaw": ("swap", -1),
    "ski_stance": ("swap", -1, 1),
    "snow": (1,) * 8,
    "gates": (1, -1, 1, -1),
}
"""Sign of each entry under a left-right reflection. ``"swap"`` terms hold one value per ski: the skis trade places
and each block of values is multiplied by the signs that follow."""


def reflection(env, group: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Permutation and signs that mirror an observation group, history included."""
    joints, mirror = env.robot_module.action_joints, env.robot_module.mirror
    manager = env.observation_manager
    perm, sign = [], []
    terms = zip(
        manager.active_terms[group],
        manager.group_obs_term_dim[group],
        manager._group_obs_term_cfgs[group],
        strict=True,
    )
    for name, (size,), term_cfg in terms:
        history = term_cfg.history_length or 1
        size //= history
        if name in JOINT_TERMS:
            p, s = [joints.index(mirror[j][0]) for j in joints], [mirror[j][1] for j in joints]
        elif name not in MIRROR:
            raise KeyError(f"no mirror rule for observation term {name!r}; add one to skilab.tasks.mdp.symmetry.MIRROR")
        elif MIRROR[name][0] == "swap":
            p = [2 * i + 1 - j for i in range(size // 2) for j in (0, 1)]
            s = [x for x in MIRROR[name][1:] for _ in (0, 1)]
        else:
            p, s = list(range(size)), list(MIRROR[name])
        if not len(p) == len(s) == size:
            raise ValueError(f"mirror rule for {name!r} does not match its size {size}")
        for _ in range(history):
            perm += [len(sign) + i for i in p]
            sign += s
    return torch.tensor(perm, device=env.device), torch.tensor(sign, device=env.device, dtype=torch.float32)


@torch.no_grad()
def mirrored(env=None, obs=None, actions=None):
    """RSL-RL data augmentation: append the mirror image of every observation and action."""
    base = env.unwrapped
    if not hasattr(base, "_mirror"):
        base._mirror = {g: reflection(base, g) for g in base.observation_manager.active_terms}
    if obs is not None:
        n = obs.batch_size[0]
        obs = obs.repeat(2)
        for group, (perm, sign) in base._mirror.items():
            if group in obs.keys():  # noqa: SIM118
                obs[group][n:] = obs[group][n:][:, perm] * sign
    if actions is not None:
        joints, mirror = base.robot_module.action_joints, base.robot_module.mirror
        perm = [joints.index(mirror[j][0]) for j in joints]
        sign = torch.tensor([mirror[j][1] for j in joints], device=actions.device)
        actions = torch.cat([actions, actions[:, perm] * sign])
    return obs, actions
