"""Fit skis to a robot as it spawns.

The robot's USD file is never edited. The ski mesh, the merged mass and the disabled foot colliders are authored on the
live stage after the robot's own spawner has run.
"""

from __future__ import annotations

import numpy as np
from isaaclab.sim.spawners.from_files import UsdFileCfg, spawn_from_usd
from isaaclab.utils.configclass import configclass
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

SKI_COLOR = (0.85, 0.10, 0.12)


def rotation_matrix(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion ``(x, y, z, w)``."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def ski_mesh(length: float, width: float, thickness: float, sidecut_radius: float, segments: int = 40):
    """Visual ski: a plank with the sidecut, a tapered thickness and upturned tip and tail.

    The base lies in the plane ``z = 0`` and the tip points towards ``+x``. The upturn is visual only; the contact model
    treats the ski as flat.

    Returns:
        Vertices ``(4 * (segments + 1), 3)`` and quad faces as index lists.
    """
    n = segments + 1
    x = np.linspace(-0.5, 0.56, n) * length
    s = x / length
    half = width / 2 + np.clip(x, -length / 2, length / 2) ** 2 / (2 * sidecut_radius)
    half *= np.sqrt(np.clip(1 - np.clip((s - 0.44) / 0.121, 0, 1) ** 2, 0.02, 1))
    rise = 4.8125 * np.clip(s - 0.40, 0, None) ** 2 * length + 0.15 * np.clip(-s - 0.46, 0, None) * length
    t = thickness * (1 - 0.35 * np.clip(np.abs(s) * 2, 0, 1))
    corners = ((-1, 0), (1, 0), (1, 1), (-1, 1))
    points = np.stack([np.stack([x, side * half, rise + top * t], 1) for side, top in corners], 1).reshape(-1, 3)
    faces = [
        [4 * i + a, 4 * i + b, 4 * i + 4 + b, 4 * i + 4 + a]
        for i in range(n - 1)
        for a, b in ((1, 0), (2, 1), (3, 2), (0, 3))
    ]
    faces += [[0, 1, 2, 3], [4 * n - 1, 4 * n - 2, 4 * n - 3, 4 * n - 4]]
    return points, faces


def merge_box_mass(body, mass: float, centre: np.ndarray, rotation: np.ndarray, size) -> None:
    """Add a solid box to a rigid body's mass, centre of mass and inertia, all in the body frame."""
    api = UsdPhysics.MassAPI(body)
    m1 = api.GetMassAttr().Get()
    c1 = np.array(api.GetCenterOfMassAttr().Get())
    q = api.GetPrincipalAxesAttr().Get()
    r1 = rotation_matrix([*q.GetImaginary(), q.GetReal()])
    inertia1 = r1 @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ r1.T
    a, b, c = size
    inertia2 = rotation @ np.diag([b * b + c * c, a * a + c * c, a * a + b * b]) @ rotation.T * mass / 12

    total = m1 + mass
    com = (m1 * c1 + mass * centre) / total

    def shifted(m, d):
        return m * (d @ d * np.eye(3) - np.outer(d, d))

    inertia = inertia1 + shifted(m1, c1 - com) + inertia2 + shifted(mass, centre - com)
    diagonal, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    principal = Gf.Matrix3d(*axes.T.ravel().tolist()).ExtractRotation().GetQuat()
    api.GetMassAttr().Set(float(total))
    api.GetCenterOfMassAttr().Set(Gf.Vec3f(*com.tolist()))
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*diagonal.tolist()))
    api.GetPrincipalAxesAttr().Set(Gf.Quatf(principal))


def _disable_colliders(foot) -> None:
    """Turn off the foot's own colliders so that only the ski touches the snow."""
    for child in list(foot.GetChildren()):
        if child.IsInstanceable() and any(
            p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
        ):
            child.SetInstanceable(False)
    prims = iter(Usd.PrimRange(foot))
    for p in prims:
        if p != foot and p.HasAPI(UsdPhysics.RigidBodyAPI):
            prims.PruneChildren()
            continue
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)


def _find_foot(base, name: str, robot_name: str):
    found = [p for p in Usd.PrimRange(base) if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(found) != 1:
        raise RuntimeError(f"{robot_name}: {len(found)} rigid bodies named {name!r} under {base.GetPath()}")
    return found[0]


def spawn_on_skis(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the robot with its own spawner, then fit a ski under every mount."""
    from isaaclab.sim.utils import find_matching_prims

    from skilab.robots import load_robot

    root = (cfg.inner or spawn_from_usd)(prim_path, cfg, translation, orientation, **kwargs)
    robot, contact = load_robot(cfg.robot), cfg.contact
    thickness = robot.ski_thickness
    points, faces = ski_mesh(contact.length, contact.width, thickness, contact.sidecut_radius)
    points = Vt.Vec3fArray.FromNumpy((points - [0, 0, thickness]).astype(np.float32))
    for base in find_matching_prims(prim_path):
        for mount in robot.mounts:
            foot = _find_foot(base, mount.foot_body, robot.name)
            _disable_colliders(foot)
            position, quat = np.array(mount.pose[0]), mount.pose[1]
            mesh = UsdGeom.Mesh.Define(base.GetStage(), foot.GetPath().AppendChild("ski"))
            mesh.CreatePointsAttr(points)
            mesh.CreateFaceVertexCountsAttr([4] * len(faces))
            mesh.CreateFaceVertexIndicesAttr(np.ravel(faces).tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*cfg.ski_color)])
            mesh.AddTranslateOp().Set(Gf.Vec3d(*position.tolist()))
            mesh.AddOrientOp().Set(Gf.Quatf(quat[3], *quat[:3]))
            r = rotation_matrix(quat)
            merge_box_mass(
                foot, robot.ski_mass, position - r[:, 2] * thickness / 2, r, (contact.length, contact.width, thickness)
            )
    return root


@configclass
class RobotOnSkisCfg(UsdFileCfg):
    """Spawn configuration of a robot wearing skis."""

    func = spawn_on_skis
    robot: str = ""
    """Robot module name, see :func:`skilab.robots.load_robot`."""
    contact: object = None
    """The :class:`skilab.physics.SkiContactCfg` that sizes the skis."""
    ski_color: tuple = SKI_COLOR
    inner: object = None
    """The robot's own spawn function when it is not ``spawn_from_usd``."""


def on_skis(robot: str, contact, prim_path: str = "{ENV_REGEX_NS}/Robot"):
    """The robot's articulation configuration with skis fitted at spawn.

    Args:
        robot: Robot module name, see :func:`skilab.robots.load_robot`.
        contact: The :class:`skilab.physics.SkiContactCfg` that sizes the skis.
        prim_path: Prim path of the robot in each environment.

    A spawn configuration of a subclass of ``UsdFileCfg`` keeps its own fields and spawn function.
    """
    from isaaclab.utils import clone

    from skilab.robots import load_robot

    cfg = clone(load_robot(robot).articulation())
    upstream = cfg.spawn
    kind = RobotOnSkisCfg
    if type(upstream) is not UsdFileCfg:

        @configclass
        class kind(type(upstream)):  # noqa: N801
            func = spawn_on_skis
            robot: str = ""
            contact: object = None
            ski_color: tuple = SKI_COLOR
            inner: object = None

    fields = {k: getattr(upstream, k) for k in upstream.__dataclass_fields__ if k != "func"}
    inner = None if type(upstream) is UsdFileCfg else upstream.func
    cfg.spawn = kind(**fields, robot=robot, contact=contact, inner=inner)
    cfg.prim_path = prim_path
    return cfg
