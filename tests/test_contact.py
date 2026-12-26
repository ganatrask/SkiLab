"""Known answers, energy and symmetry of the ski-snow force at the simulator's 5 ms step.

These check the code against its own equations, not against real snow.
"""

import math

import numpy as np
import pytest
import torch
from reference import wrench

from skilab.physics import SURFACES, SkiContact, SkiContactCfg, bumpy, flat, plane

G, MASS, INERTIA = 9.81, 0.737, 0.004
D = torch.float64


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=D)


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=D)


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=D)


def expmap(w):
    a = float(w.norm())
    if a < 1e-12:
        return torch.eye(3, dtype=D)
    x, y, z = (w / a).tolist()
    k = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=D)
    return torch.eye(3, dtype=D) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def sled(v0, duration, edge=0.0, yaw=0.0, slope=0.0, dt=0.005, hold_tilt=True, lift=0.0, w0=(0.0, 0.0, 0.0), bump=0.0):
    """One ski carrying a small robot's mass, integrated with semi-implicit Euler.

    ``hold_tilt`` keeps the ski's roll and pitch fixed to the snow, a workless constraint that isolates the planar
    force law. Returns time series; ``E`` is the total mechanical energy including the snow spring.
    """
    ski = SkiContact(SkiContactCfg(), dtype=D)
    surface = bumpy(slope, bump, 0.5) if bump else plane(slope) if slope else flat()
    axes = roty(slope)
    rot = axes @ rotz(yaw) @ rotx(edge)
    up = axes[:, 2]
    points_down = len(ski.points) if edge == 0 else len(ski.points) / 2
    sink = MASS * G * math.cos(slope) / (ski.k * points_down)
    p = up * (math.sin(abs(edge)) * ski.cfg.width / 2 - sink + lift)
    v = axes @ torch.tensor(v0, dtype=D)
    w = torch.tensor(w0, dtype=D)
    rows = []
    for _ in range(round(duration / dt)):
        f, tq, info = ski(p, rot, v, w, p, surface, detail=True)
        energy = 0.5 * MASS * v @ v + 0.5 * INERTIA * w @ w + MASS * G * p[2] + info["spring_energy"]
        rows.append(torch.cat([p, v, w, f, torch.stack([energy, info["friction_power"], info["load"]])]))
        v = v + dt * (f / MASS + torch.tensor([0, 0, -G], dtype=D))
        w = w + dt * tq / INERTIA
        if hold_tilt:
            w = (w @ up) * up
        p = p + dt * v
        rot = expmap(dt * w) @ rot
    x = torch.stack(rows)
    return {"p": x[:, :3], "v": x[:, 3:6], "w": x[:, 6:9], "f": x[:, 9:12], "E": x[:, 12], "P": x[:, 13]}


def random_states(n, seed=0):
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        rot = (rotz(g.uniform(-3, 3)) @ rotx(g.uniform(-0.7, 0.7)) @ roty(g.uniform(-0.1, 0.1))).numpy()
        pos = np.r_[g.uniform(-1, 1, 2), g.uniform(-0.006, 0.004)]
        out.append((pos, rot, g.uniform(-3, 3, 3) * [1, 1, 0.1], g.uniform(-3, 3, 3), pos + g.uniform(-0.05, 0.05, 3)))
    return out


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-3)])
def test_batched_matches_reference(dtype, tol):
    states = random_states(500)
    ski = SkiContact(SkiContactCfg(), dtype=dtype)
    f, t, _ = ski(*[torch.tensor(np.stack(a), dtype=dtype) for a in zip(*states, strict=True)])
    ref = [wrench(ski.cfg, ski.k, ski.c, *s) for s in states]
    force, torque = np.stack([r[0] for r in ref]), np.stack([r[1] for r in ref])
    assert (np.linalg.norm(force, axis=1) > 1).mean() > 0.5
    assert np.abs(f.numpy() - force).max() <= tol * np.abs(force).max()
    assert np.abs(t.numpy() - torque).max() <= tol * np.abs(torque).max()


def test_friction_never_adds_energy():
    states = [torch.tensor(np.stack(x), dtype=D) for x in zip(*random_states(20000, 1), strict=True)]
    for surface in (flat(), plane(0.2)):
        power = SkiContact(SkiContactCfg(), dtype=D)(*states, surface, detail=True)[2]["friction_power"]
        assert power.max() <= 0


def test_airborne_ski_has_no_force():
    ski = SkiContact(SkiContactCfg(), dtype=D)
    f, t, info = ski(
        torch.tensor([0, 0, 0.01], dtype=D),
        rotz(0.3),
        torch.ones(3, dtype=D),
        torch.ones(3, dtype=D),
        torch.zeros(3, dtype=D),
    )
    assert f.abs().max() == 0 and t.abs().max() == 0 and info["load"] == 0


def test_glide_speed():
    slope = math.radians(10)
    x = sled([0.0, 0, 0], 3.0, slope=slope)
    expected = G * (math.sin(slope) - 0.04 * math.cos(slope)) * 3
    assert float(x["v"][-1].norm()) == pytest.approx(expected, rel=0.01)


def test_skid_stop():
    x = sled([0.0, 2, 0], 2.0)
    t = float((x["v"][:, 1] < 0.05).double().argmax()) * 0.005
    assert t == pytest.approx(2 / (0.25 * G), rel=0.03)


@pytest.mark.parametrize("edge", [20, 35])
def test_carve_radius(edge):
    xy = sled([2.0, 0, 0], 1.2, edge=math.radians(edge))["p"][40:, :2].numpy()
    a = np.c_[2 * xy, np.ones(len(xy))]
    cx, cy, c = np.linalg.lstsq(a, (xy**2).sum(1), rcond=None)[0]
    assert math.sqrt(c + cx * cx + cy * cy) == pytest.approx(1.8 * math.cos(math.radians(edge)), rel=0.01)
    assert xy[-1, 1] < -0.1


def test_mirrored_turn():
    a, b = (sled([2.0, 0.1 * s, 0], 1.0, edge=s * math.radians(20))["p"][-1] for s in (1, -1))
    assert abs(float(a[1])) > 0.1
    assert torch.allclose(a, b * torch.tensor([1.0, -1, 1], dtype=D), atol=1e-9)


def test_flat_sled_stops_and_stays():
    assert float(sled([0.3, 0, 0], 3.0, hold_tilt=False)["v"][-1].norm()) < 0.01
    assert float(sled([0.0, 0, 0], 2.0, hold_tilt=False)["p"][-1, :2].norm()) < 1e-6


def test_uphill_loses_kinetic_energy():
    x = sled([-2.0, 0, 0], 0.8, slope=math.radians(8))
    ke = (x["v"] ** 2).sum(1)
    assert (ke[1:] - ke[:-1]).max() <= 1e-6 and ke[-1] < ke[0]


CASES = {
    "glide": {"v0": [1.0, 0, 0], "slope": 0.15},
    "carve": {"v0": [3.0, 0, 0], "edge": 0.35},
    "carve_downhill": {"v0": [2.0, 0, 0], "edge": 0.35, "slope": 0.15},
    "skid": {"v0": [1.0, 2, 0], "edge": 0.15, "yaw": 0.4},
    "free": {"v0": [1.5, 0.5, 0], "hold_tilt": False, "w0": (0.0, 0, 2.0)},
    "free_downhill": {"v0": [1.5, 0.3, 0], "hold_tilt": False, "slope": 0.1},
    "drop": {"v0": [1.0, 0, 0], "hold_tilt": False, "lift": 0.01},
    "bumps": {"v0": [1.0, 0.2, 0], "hold_tilt": False, "slope": 0.08, "bump": 0.006, "lift": 0.006},
}


@pytest.mark.parametrize("name", CASES)
def test_energy_never_grows(name):
    """Allowance: 0.2 % of the energy exchanged, for the 5 ms integrator."""
    e = sled(duration=2.5, **CASES[name])["E"]
    moved = float(e.max() - e.min())
    gain = float((e - torch.cummin(e, 0).values).max())
    assert moved > 0.05
    assert gain <= 0.002 * moved, f"gained {gain:.2e} J of {moved:.2f} J"


@pytest.mark.parametrize("name", ["carve_downhill", "skid", "free_downhill"])
def test_timestep_convergence(name):
    ends = [sled(duration=1.0, dt=dt, **CASES[name])["p"][-1] for dt in (0.005, 0.0025, 0.00125, 0.0003125)]
    err = [float((x - ends[-1]).norm()) for x in ends[:-1]]
    assert err[0] > err[1] > err[2] and err[0] < 0.02, err


@pytest.mark.parametrize("profile", [(0.0, 0.0, 0.0, 0.0), (0.1, 0.6, -0.08, 1.4)])
def test_surface_normal_is_the_depth_gradient(profile):
    """Otherwise bumps and steepness changes would push skis along for free."""
    surface = bumpy(0.1, 0.008, 0.5, (0.3, 1.1), profile)
    u = torch.tensor([math.cos(0.1), 0, -math.sin(0.1)], dtype=D)
    n = torch.tensor([math.sin(0.1), 0, math.cos(0.1)], dtype=D)
    p = torch.rand(200, 2, dtype=D) * 2
    p = p[:, :1] * u + p[:, 1:2] * torch.tensor([0.0, 1, 0], dtype=D)
    for _ in range(4):
        depth, _ = surface(p)
        p = p + depth[:, None] * n
    p.requires_grad_()
    depth, normal = surface(p)
    (grad,) = torch.autograd.grad(depth.sum(), p)
    assert depth.abs().max() < 2e-4 and (grad + normal).norm(dim=1).max() < 5e-3


@pytest.mark.parametrize("name", SURFACES)
def test_surface_presets_are_ranges(name):
    s = SURFACES[name]
    for lo, hi in (s.glide, s.grip_flat, s.grip_edge, s.hardness):
        assert 0 < lo <= hi
    assert s.grip_flat[1] < s.grip_edge[0]


def test_ice_slides_further_than_powder():
    from dataclasses import replace

    def coast(surface):
        cfg = replace(SkiContactCfg(), glide_friction=sum(surface.glide) / 2)
        ski = SkiContact(cfg, dtype=D)
        p = torch.tensor([0.0, 0, -MASS * G / (ski.k * len(ski.points))], dtype=D)
        v = torch.tensor([2.0, 0, 0], dtype=D)
        distance = 0.0
        for _ in range(800):
            f, _, _ = ski(p, torch.eye(3, dtype=D), v, torch.zeros(3, dtype=D), p)
            v = v + 0.005 * (f / MASS + torch.tensor([0, 0, -G], dtype=D))
            p = p + 0.005 * v
            distance += 0.005 * float(v[0])
        return distance

    assert coast(SURFACES["ice"]) > coast(SURFACES["groomed"]) > coast(SURFACES["powder"])
