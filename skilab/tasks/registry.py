"""Gym registration of the skiing tasks for a robot.

Each robot gets one task per skill variant, named ``SkiLab-<Variant>-<Robot>``, for example
``SkiLab-Steer-Microduck``. Isaac Lab's ``isaaclab train`` and ``isaaclab play`` find them through the
``isaaclab.tasks`` entry point of the installed package.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym


@dataclass(frozen=True)
class Variant:
    skill: str
    sensors: str
    gates: str
    iterations: int
    """Default PPO iterations."""


VARIANTS = {
    "Straight": Variant("straight", "proprioceptive", "given", 3000),
    "Straight-Privileged": Variant("straight", "privileged", "given", 1500),
    "Steer": Variant("steer", "proprioceptive", "given", 4000),
    "Steer-Privileged": Variant("steer", "privileged", "given", 1500),
    "Slalom": Variant("slalom", "proprioceptive", "given", 1500),
    "Slalom-Privileged": Variant("slalom", "privileged", "given", 1500),
    "Slalom-Camera": Variant("slalom", "proprioceptive", "camera", 1500),
}
"""Task variants. ``Privileged`` policies also observe the true velocity and ski loads; ``Camera`` policies spot
the gates with the robot's head camera."""


def task_id(variant: str, name: str) -> str:
    return f"SkiLab-{variant}-{name}"


def register_skills(robot: str, name: str | None = None) -> list[str]:
    """Register every skiing task for a robot module.

    Args:
        robot: Robot module, a built-in name or a dotted module path.
        name: Robot name used in the task IDs; defaults to the module's ``name``, capitalised.

    Returns:
        The registered task IDs. ``Slalom-Camera`` is registered only for robots with a camera mount.
    """
    from skilab.robots import load_robot

    module = load_robot(robot)
    name = name or module.name.capitalize()
    ids = []
    for label, variant in VARIANTS.items():
        if variant.gates == "camera" and module.camera is None:
            continue
        tid = task_id(label, name)
        gym.register(
            id=tid,
            entry_point="skilab.tasks.env:SkiEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _env_entry(robot, variant),
                "rsl_rl_cfg_entry_point": _agent_entry(tid, variant, bool(module.mirror)),
            },
        )
        ids.append(tid)
    return ids


def _env_entry(robot: str, variant: Variant):
    def env_cfg():
        from .config import make_env_cfg

        return make_env_cfg(robot, variant.skill, variant.sensors, variant.gates)

    return env_cfg


def _agent_entry(tid: str, variant: Variant, symmetry: bool):
    def agent_cfg():
        from skilab.rl import ppo_cfg

        return ppo_cfg(tid.lower().replace("-", "_"), iterations=variant.iterations, symmetry=symmetry)

    return agent_cfg
