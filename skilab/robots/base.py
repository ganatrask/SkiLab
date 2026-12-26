"""What SkiLab needs to know about a robot.

Everything else (actuators, masses, meshes, joint limits, the standing pose) stays in the robot's own Isaac Lab
articulation configuration, which SkiLab never edits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]
"""Position [m] and unit quaternion ``(x, y, z, w)``."""


@dataclass(frozen=True)
class SkiMount:
    """Where a ski is fixed to a foot."""

    foot_body: str
    """Name of the rigid body the ski is fixed to."""
    pose: Pose
    """Centre of the sole in the foot-body frame, with ``x`` towards the toe and ``z`` up in the standing pose."""


@dataclass(frozen=True)
class CameraMount:
    """Where a forward-looking camera is fixed to the robot."""

    body: str
    """Name of the rigid body carrying the camera."""
    position: tuple[float, float, float]
    """Optical centre in the body frame [m]."""
    axes: tuple[tuple[float, float, float], ...]
    """Rotation from camera to body frame: rows are body axes, columns the camera's right, down and forward axes."""
    hold: dict[str, float] = field(default_factory=dict)
    """Joint angles [rad, from the standing pose] held fixed while the camera is used, e.g. to tilt the head down."""


@dataclass(frozen=True)
class RobotModule:
    """A robot SkiLab can put on skis.

    ``articulation`` returns the robot's Isaac Lab ``ArticulationCfg``. It is a function so that importing a robot
    module does not start Isaac Lab.
    """

    name: str
    articulation: Callable[[], object]
    root_body: str
    """The body whose pose and velocity the task observes."""
    mounts: tuple[SkiMount, ...]
    """One mount per ski, left ski first."""
    sole_height: float
    """Height of the root body above the soles in the standing pose [m]."""
    action_joints: tuple[str, ...]
    """Joints the policy drives. Their standing angles come from the articulation's initial state."""
    mirror: dict[str, tuple[str, float]] = field(default_factory=dict)
    """Joint to ``(its left-right counterpart, sign)``. Enables mirrored data augmentation; empty disables it."""
    ski: dict = field(default_factory=dict)
    """:class:`skilab.physics.SkiContactCfg` fields that suit the robot's size, e.g. ski length."""
    stance_width: tuple[float, float] = (0.06, 0.12)
    """Range of ski spacing the stance reward allows [m]."""
    stop_yaw: float = 0.5
    """Heading freedom while stopping [rad]. The stop reward and the stop test ignore this much yaw."""
    stop_drift: float = 1.0
    """Sideways travel the stop test allows [m]."""
    ski_mass: float = 0.012
    """Mass of one ski [kg]."""
    ski_thickness: float = 0.004
    """Thickness of one ski [m]."""
    camera: CameraMount | None = None
    """Head camera for vision-based slalom; ``None`` if the robot has none."""
    configure_task: Callable[[object], None] | None = None
    """Called with the finished task configuration to substitute robot-specific models, e.g. servo or IMU models."""
    source: str = ""
    """Where the robot model comes from."""
    licence: str = ""
    """Licence of the robot model."""

    def validate(self) -> None:
        """Raise ``ValueError`` if the module is inconsistent."""
        joints = set(self.action_joints)
        if not self.mounts:
            raise ValueError(f"{self.name}: no ski mounts")
        if len(joints) != len(self.action_joints):
            raise ValueError(f"{self.name}: duplicate action joints")
        for mount in self.mounts:
            if abs(sum(c * c for c in mount.pose[1]) - 1) > 1e-4:
                raise ValueError(f"{self.name}: mount quaternion of {mount.foot_body} is not unit length")
        if self.mirror:
            if set(self.mirror) != joints:
                raise ValueError(f"{self.name}: the mirror map must cover exactly the action joints")
            for joint, (other, sign) in self.mirror.items():
                back, back_sign = self.mirror[other]
                if back != joint or sign * back_sign != 1 or abs(sign) != 1:
                    raise ValueError(f"{self.name}: mirror map is not an involution at {joint}")
        if self.stance_width[0] >= self.stance_width[1]:
            raise ValueError(f"{self.name}: stance_width must be (low, high)")
        if self.camera is not None and not set(self.camera.hold) <= joints:
            raise ValueError(f"{self.name}: camera hold joints must be action joints")
