"""The skiing tasks: environment, configuration, registration and slalom.

Importing this package registers the tasks of the built-in robots.
"""

from .config import GATES, SENSORS, SKILLS, SkiEnvCfg, make_env_cfg, steer_command
from .env import SkiEnv
from .registry import VARIANTS, register_skills, task_id

register_skills("microduck", "Microduck")

__all__ = [
    "GATES",
    "SENSORS",
    "SKILLS",
    "VARIANTS",
    "SkiEnv",
    "SkiEnvCfg",
    "make_env_cfg",
    "steer_command",
    "register_skills",
    "task_id",
]
