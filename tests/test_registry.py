import gymnasium as gym
import pytest
from isaaclab_tasks.utils import PresetCfg, load_cfg_from_registry, resolve_task_config

from skilab.physics import ICE, POWDER
from skilab.tasks import VARIANTS, register_skills, task_id
from skilab.tasks.mdp.events import MOGULS, STEEPNESS
from skilab.tasks.mdp.symmetry import JOINT_TERMS, MIRROR
from skilab.tasks.slalom import SlalomCommandCfg

TASKS = [task_id(variant, "Microduck") for variant in VARIANTS]


def presets(cfg, path="cfg"):
    """Paths of every unresolved preset in a configuration tree."""
    if isinstance(cfg, PresetCfg):
        return [path]
    if isinstance(cfg, dict):
        items = cfg.items()
    elif hasattr(cfg, "__dataclass_fields__"):
        items = ((k, getattr(cfg, k)) for k in cfg.__dataclass_fields__)
    else:
        return []
    return [p for k, v in items for p in presets(v, f"{path}.{k}")]


def test_built_in_tasks_are_registered():
    assert set(TASKS) <= set(gym.registry)


@pytest.mark.parametrize("task", TASKS)
def test_task_configs_load(task):
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    variant = VARIANTS[task.removeprefix("SkiLab-").removesuffix("-Microduck")]
    assert env_cfg.robot == "microduck" and env_cfg.skill == variant.skill
    assert agent.max_iterations == variant.iterations
    assert agent.algorithm.symmetry_cfg is not None
    assert isinstance(env_cfg.commands.ski, SlalomCommandCfg) == (variant.skill == "slalom")


@pytest.mark.parametrize("task", TASKS)
def test_presets_resolve(task):
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    assert presets(env_cfg) == []


@pytest.mark.parametrize(
    ("selected", "terrain", "surface"), [("ice,moguls", MOGULS, ICE), ("powder,steepness", STEEPNESS, POWDER)]
)
def test_presets_select_terrain_and_surface(selected, terrain, surface):
    env_cfg, _ = resolve_task_config(
        "SkiLab-Steer-Microduck", "rsl_rl_cfg_entry_point", overrides=[f"presets={selected}"]
    )
    reset = env_cfg.events.reset.params
    assert reset["terrain"] == terrain and reset["surface"] == surface


def test_rgb_preset_switches_the_camera_image():
    task = "SkiLab-Slalom-Camera-Microduck"
    plain, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    rgb, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["presets=rgb"])
    assert plain.commands.ski.camera.image == "labels" and rgb.commands.ski.camera.image == "rgb"


def test_camera_settings_override_from_the_command_line():
    overrides = ["env.commands.ski.camera.latency=4", "env.commands.ski.camera.size=[80,60]"]
    cfg, _ = resolve_task_config("SkiLab-Slalom-Camera-Microduck", "rsl_rl_cfg_entry_point", overrides=overrides)
    camera = cfg.commands.ski.camera
    assert camera.delay == 4 and tuple(camera.size) == (80, 60)


@pytest.mark.parametrize("task", TASKS)
def test_every_observation_term_has_a_mirror_rule(task):
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    for group in (env_cfg.observations.policy, env_cfg.observations.critic):
        terms = [k for k, v in vars(group).items() if hasattr(v, "func") and v is not None]
        assert terms
        assert all(t in MIRROR or t in JOINT_TERMS for t in terms)


def test_register_skills_for_another_name():
    ids = register_skills("microduck", "DuckCopy")
    assert ids == [task_id(v, "DuckCopy") for v in VARIANTS]
    assert all(i in gym.registry for i in ids)
