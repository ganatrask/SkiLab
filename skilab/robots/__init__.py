"""Robot modules.

A robot module is a Python module exposing ``ROBOT``, a :class:`RobotModule`. Built-in robots are sub-packages here;
any other importable module can be loaded by its dotted path, e.g. ``load_robot("my_package.my_robot")``.
"""

import importlib

from .base import CameraMount, Pose, RobotModule, SkiMount

BUILT_IN = ("microduck",)


def load_robot(name: str) -> RobotModule:
    """Import a robot module by built-in name or dotted path and validate it."""
    module = importlib.import_module(name if "." in name else f"{__name__}.{name}")
    robot = getattr(module, "ROBOT", None)
    if not isinstance(robot, RobotModule):
        raise TypeError(f"{name}.ROBOT must be a RobotModule, got {type(robot).__name__}")
    robot.validate()
    return robot


__all__ = ["BUILT_IN", "CameraMount", "Pose", "RobotModule", "SkiMount", "load_robot"]
