"""Pollen Robotics' Microduck, using the articulation shipped with Isaac Lab.

Isaac Lab's Microduck configuration includes a servo model with battery sag and command delay. The task hook below
also substitutes its encoder-bias, servo-friction and IMU models, which live in Isaac Lab's Microduck task.
"""

from ..base import CameraMount, RobotModule, SkiMount

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def _articulation():
    from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_CFG

    return MICRODUCK_ALLCOLLISIONS_CFG


def _servo_models(cfg) -> None:
    from isaaclab.managers import EventTermCfg, ObservationTermCfg
    from isaaclab.utils.noise import UniformNoiseCfg
    from isaaclab_tasks.contrib.microduck import mdp as duck

    joints = cfg.actions.joint_pos.joint_names
    cfg.actions.joint_pos = duck.BiasedJointPositionActionCfg(
        asset_name="robot", joint_names=joints, preserve_order=True, scale=0.5, use_default_offset=True
    )
    asset = cfg.observations.policy.joint_pos.params["asset_cfg"]
    cfg.observations.policy.imu = ObservationTermCfg(
        func=duck.misaligned_imu,
        params={"max_angle_deg": 2.0, "min_lag": 0, "max_lag": 1, "update_period": 64},
        noise=duck.ImuNoiseCfg(ang_vel=0.03, gravity=0.01),
    )
    cfg.observations.policy.joint_pos = ObservationTermCfg(
        func=duck.joint_pos_rel_biased,
        params={"asset_cfg": asset, "biased": True},
        noise=UniformNoiseCfg(n_min=-0.001, n_max=0.001),
    )
    cfg.observations.critic.joint_pos = ObservationTermCfg(
        func=duck.joint_pos_rel_biased, params={"asset_cfg": asset, "biased": False}
    )
    cfg.events.encoder_bias = EventTermCfg(
        func=duck.randomize_encoder_bias, mode="startup", params={"bias_range": (-0.015, 0.015)}
    )
    cfg.events.servo_friction = EventTermCfg(
        func=duck.randomize_bam_friction, mode="reset", params={"scale_range": (0.9, 1.1)}
    )


ROBOT = RobotModule(
    name="microduck",
    articulation=_articulation,
    root_body="trunk_base",
    mounts=(
        SkiMount("ankle_left", ((-0.00683, -0.02397, -0.01523), (0.0, 0.737289, 0.675578, 0.0))),
        SkiMount("ankle_right", ((0.00683, -0.02397, -0.01523), (-0.737289, 0.0, 0.0, 0.675578))),
    ),
    sole_height=0.11718,
    action_joints=(*(f"left_{j}" for j in LEG), *HEAD, *(f"right_{j}" for j in LEG)),
    mirror={
        **{f"{a}_{j}": (f"{b}_{j}", -1.0) for a, b in (("left", "right"), ("right", "left")) for j in LEG},
        "neck_pitch": ("neck_pitch", 1.0),
        "head_pitch": ("head_pitch", 1.0),
        "head_yaw": ("head_yaw", -1.0),
        "head_roll": ("head_roll", -1.0),
    },
    ski={"length": 0.20, "width": 0.020, "sidecut_radius": 1.8},
    camera=CameraMount(
        body="jaw_soft",
        position=(0.0155, -9.13778e-05, -0.0733),
        axes=((0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        hold={"neck_pitch": 0.0, "head_pitch": 0.25, "head_yaw": 0.0, "head_roll": 0.0},
    ),
    configure_task=_servo_models,
    source="Isaac Lab v3.1.0 isaaclab_assets/robots/microduck.py, from pollen-robotics/microduck_rl",
    licence="3D models CC BY-NC-SA 4.0 (Pollen Robotics): non-commercial use, with attribution",
)
