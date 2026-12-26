"""Environment configuration for any robot module, skill, sensor set, terrain and snow surface."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import EventTermCfg as Event
from isaaclab.managers import ObservationGroupCfg, SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as Obs
from isaaclab.managers import RewardTermCfg as Rew
from isaaclab.managers import TerminationTermCfg as Done
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_tasks.utils import preset

from skilab.physics import GROOMED, ICE, POWDER, SkiContactCfg
from skilab.robots import load_robot
from skilab.sim import on_skis
from skilab.vision.camera import RANDOMISED_RGB, CameraCfg

from . import slalom
from .mdp import observations as obs
from .mdp import rewards as rew
from .mdp import terminations as done
from .mdp.commands import SkiCommandCfg
from .mdp.events import MOGULS, PLANE, STEEPNESS, reset_on_snow

SKILLS = ("straight", "steer", "slalom")
SENSORS = ("privileged", "proprioceptive")
GATES = ("given", "camera")

HISTORY = 10
"""Control steps of observation history given to a proprioceptive policy."""


@configclass
class CommandsCfg:
    ski: SkiCommandCfg = SkiCommandCfg()


@configclass
class ActionsCfg:
    joint_pos: isaac_mdp.JointPositionActionCfg = None


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        imu = Obs(func=obs.imu, noise=obs.ImuNoiseCfg())
        joint_pos: Obs = None
        joint_vel: Obs = None
        actions = Obs(func=isaac_mdp.last_action)
        command = Obs(func=obs.command)
        lin_vel = Obs(func=isaac_mdp.base_lin_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        ski_load = Obs(func=obs.ski_load)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObservationGroupCfg):
        lin_vel = Obs(func=isaac_mdp.base_lin_vel)
        ang_vel = Obs(func=isaac_mdp.base_ang_vel)
        gravity = Obs(func=isaac_mdp.projected_gravity)
        joint_pos: Obs = None
        joint_vel: Obs = None
        actions = Obs(func=isaac_mdp.last_action)
        command = Obs(func=obs.command)
        ski_load = Obs(func=obs.ski_load)
        ski_edge = Obs(func=obs.ski_edge)
        ski_yaw = Obs(func=obs.ski_yaw)
        ski_stance = Obs(func=obs.ski_stance)
        snow = Obs(func=obs.snow)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    alive = Rew(func=isaac_mdp.is_alive, weight=1.0)
    upright = Rew(func=rew.upright, weight=1.0)
    heading = Rew(func=rew.heading, weight=2.0)
    progress = Rew(func=rew.progress, weight=1.0)
    speed_match = Rew(func=rew.speed_match, weight=1.5, params={"std": 0.4})
    pose = Rew(func=rew.pose, weight=1.0, params={"std": 0.4})
    stopped = Rew(func=rew.stopped, weight=3.0)
    overspeed = Rew(func=rew.overspeed, weight=-0.5)
    parallel = Rew(func=rew.skis_not_parallel, weight=-1.0)
    unloaded = Rew(func=rew.ski_unloaded, weight=-0.5)
    edges = Rew(func=rew.edges_disagree, weight=-1.0)
    scissor = Rew(func=rew.scissor, weight=-1.0)
    stance = Rew(func=rew.stance, weight=-20.0, params={"low": 0.06, "high": 0.12})
    fall = Rew(func=isaac_mdp.is_terminated, weight=-100.0)
    ang_vel = Rew(func=isaac_mdp.ang_vel_xy_l2, weight=-0.05)
    limits = Rew(func=isaac_mdp.joint_pos_limits, weight=-1.0)
    action_rate = Rew(func=isaac_mdp.action_rate_l2, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out = Done(func=isaac_mdp.time_out, time_out=True)
    tipped = Done(func=done.tipped, params={"max_tilt_deg": 60.0})
    body_in_snow = Done(func=done.body_in_snow)
    skis_crossed = Done(func=done.skis_crossed)
    not_finite = Done(func=done.state_not_finite)


@configclass
class EventsCfg:
    mass: Event = None
    com: Event = None
    reset = Event(
        func=reset_on_snow,
        mode="reset",
        params={
            "slope_deg": (3.0, 8.0),
            "start_speed": (0.0, 2.0),
            "yaw": 0.2,
            "joint_noise": 0.05,
            "terrain": preset(default=PLANE, steepness=STEEPNESS, moguls=MOGULS),
            "surface": preset(default=GROOMED, ice=ICE, powder=POWDER),
        },
    )
    push = Event(
        func=isaac_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )


@configclass
class SkiEnvCfg(ManagerBasedRLEnvCfg):
    robot: str = "microduck"
    """Robot module: a built-in name or a dotted module path, see :func:`skilab.robots.load_robot`."""
    skill: str = "straight"
    """One of :data:`SKILLS`."""
    contact: SkiContactCfg = None
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=0.01)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    held_joints: dict[str, float] | None = None
    """Joints held at fixed angles [rad, from the standing pose] whatever the policy outputs."""


def _simulation() -> SimulationCfg:
    solver = MJWarpSolverCfg(
        njmax=120,
        nconmax=24,
        iterations=100,
        ls_iterations=50,
        cone="pyramidal",
        impratio=1.0,
        integrator="implicitfast",
        use_mujoco_contacts=False,
    )
    physics = NewtonCfg(
        solver_cfg=solver,
        collision_cfg=NewtonCollisionPipelineCfg(),
        default_shape_cfg=NewtonShapeCfg(margin=0.0),
        num_substeps=1,
    )
    return SimulationCfg(dt=0.005, render_interval=4, use_newton_actuators=True, physics=physics)


def steer_command() -> SkiCommandCfg:
    """Heading and speed commands, a quarter of them stops, resampled every 4-8 s."""
    return SkiCommandCfg(resampling_time_range=(4.0, 8.0), heading=(-0.6, 0.6), speed=(1.0, 3.0), stop_fraction=0.25)


def _choose(name: str, value: str, options) -> None:
    if value not in options:
        raise ValueError(f"{name} must be one of {tuple(options)}, got {value!r}")


def make_env_cfg(
    robot: str,
    skill: str = "straight",
    sensors: str = "proprioceptive",
    gates: str = "given",
    num_envs: int = 4096,
) -> SkiEnvCfg:
    """Configuration of a skiing environment.

    Terrain, snow surface and camera images are Isaac Lab presets, chosen on the command line with
    ``presets=NAME[,NAME]``: ``steepness`` or ``moguls``; ``ice`` or ``powder``; ``rgb``. Code that builds an
    environment without Isaac Lab's command line resolves them with :func:`isaaclab_tasks.utils.resolve_presets`.

    Args:
        robot: Robot module, a built-in name or a dotted module path.
        skill: ``"straight"``: ski down the fall line without falling. ``"steer"``: follow heading and speed
            commands, including stops. ``"slalom"``: pass gates.
        sensors: ``"proprioceptive"`` gives the policy the IMU, joints, last action and command, with history.
            ``"privileged"`` adds the true linear velocity and ski loads.
        gates: Slalom only. ``"given"`` passes the true gate positions; ``"camera"`` spots them with the robot's
            head camera.
        num_envs: Number of parallel environments.
    """
    _choose("skill", skill, SKILLS)
    _choose("sensors", sensors, SENSORS)
    _choose("gates", gates, GATES)
    module = load_robot(robot)
    if gates == "camera" and skill != "slalom":
        raise ValueError("gates='camera' needs skill='slalom'")
    if gates == "camera" and module.camera is None:
        raise ValueError(f"{module.name} has no camera mount")

    contact = SkiContactCfg(**module.ski)
    cfg = SkiEnvCfg(robot=robot, skill=skill, contact=contact)
    cfg.scene.num_envs = num_envs
    cfg.scene.robot = on_skis(robot, contact)
    cfg.decimation = 4
    cfg.episode_length_s = 20.0
    cfg.sim = _simulation()

    joint_names = list(module.action_joints)

    def joints():
        return SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True)

    def trunk():
        return SceneEntityCfg("robot", body_names=[module.root_body])

    cfg.actions.joint_pos = isaac_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=joint_names, preserve_order=True, scale=0.5, use_default_offset=True
    )
    policy, critic = cfg.observations.policy, cfg.observations.critic
    policy.joint_pos = Obs(
        func=isaac_mdp.joint_pos_rel, params={"asset_cfg": joints()}, noise=Unoise(n_min=-0.001, n_max=0.001)
    )
    policy.joint_vel = Obs(
        func=isaac_mdp.joint_vel_rel, params={"asset_cfg": joints()}, noise=Unoise(n_min=-0.25, n_max=0.25), scale=0.2
    )
    critic.joint_pos = Obs(func=isaac_mdp.joint_pos_rel, params={"asset_cfg": joints()})
    critic.joint_vel = Obs(func=isaac_mdp.joint_vel_rel, params={"asset_cfg": joints()}, scale=0.2)
    if sensors == "proprioceptive":
        policy.lin_vel = None
        policy.ski_load = None
        policy.history_length = HISTORY

    cfg.rewards.stance.params = {"low": module.stance_width[0], "high": module.stance_width[1]}
    cfg.events.mass = Event(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": trunk(),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    cfg.events.com = Event(
        func=isaac_mdp.randomize_rigid_body_com,
        mode="startup",
        params={"asset_cfg": trunk(), "com_range": {a: (-0.005, 0.005) for a in "xyz"}},
    )
    reset = cfg.events.reset.params
    if skill == "steer":
        cfg.commands.ski = steer_command()
        reset["start_speed"] = (0.0, 3.0)
    elif skill == "slalom":
        camera = preset(default=CameraCfg(), rgb=RANDOMISED_RGB) if gates == "camera" else None
        cfg.commands.ski = slalom.SlalomCommandCfg(camera=camera)
        reset["slope_deg"] = (4.0, 8.0)
        policy.gates = Obs(func=slalom.gates_policy)
        critic.gates = Obs(func=slalom.gates)
        policy.command.func = slalom.command_policy
        cfg.rewards.heading.weight = 1.0
        cfg.rewards.heading.params = {"std": 0.5}
        cfg.rewards.upright.params = {"width": 0.15}
        cfg.rewards.gate = Rew(func=slalom.gate_event, weight=150.0)
        if gates == "camera":
            cfg.rewards.view = Rew(func=slalom.gate_in_view, weight=1.0)
            cfg.held_joints = dict(module.camera.hold) or None

    if module.configure_task is not None:
        module.configure_task(cfg)
    return cfg
