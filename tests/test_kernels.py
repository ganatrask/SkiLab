"""The Warp kernel used in simulation must match the PyTorch reference, on slopes, bumps and steepness changes, with
the foot's centre of mass away from the ski."""

import math

import numpy as np
import pytest
import torch
import warp as wp

from skilab.physics import NO_PROFILE, SkiContact, SkiContactCfg, bumpy, profile_height
from skilab.physics.kernels import grip_vector, make_params, ski_forces

CASES = [
    (0.0, 0.0, NO_PROFILE),
    (0.2, 0.0, NO_PROFILE),
    (0.1, 0.008, NO_PROFILE),
    (0.1, 0.006, (0.1, -0.3, -0.08, 0.6)),
]


def orientations(g, n, slope, tilt):
    yaw, roll, pitch = g.uniform(-3, 3, n), g.uniform(-tilt, tilt, n), g.uniform(-0.05, 0.05, n) + slope
    y, z, x = wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0)
    return [
        wp.quat_from_axis_angle(y, float(b))
        * wp.quat_from_axis_angle(z, float(a))
        * wp.quat_from_axis_angle(x, float(c))
        for a, b, c in zip(yaw, pitch, roll, strict=True)
    ]


@pytest.mark.parametrize("slope,bump,profile", CASES)
def test_kernel_matches_reference(slope, bump, profile):
    g = np.random.default_rng(0)
    n, cfg, dev = 2000, SkiContactCfg(), "cpu"
    normal = np.array([math.sin(slope), 0, math.cos(slope)])
    mount = wp.transform(wp.vec3(0.01, -0.02, -0.015), wp.normalize(wp.quat(0.1, 0.7, 0.6, 0.2)))
    along = np.c_[g.uniform(-1, 1, (n, 2)), np.zeros(n)] @ (np.eye(3) - np.outer(normal, normal))
    downhill = torch.tensor(along @ [math.cos(slope), 0, -math.sin(slope)])
    lift = profile_height(downhill, profile)[0].numpy()
    skis = [
        wp.transform(wp.vec3(*(a + normal * (h + g.uniform(-0.006, 0.004)))), q)
        for a, h, q in zip(along, lift, orientations(g, n, slope, 0.6), strict=True)
    ]
    bodies = [wp.transform_multiply(s, wp.transform_inverse(mount)) for s in skis]
    qd = g.uniform(-2, 2, (n, 6)).astype(np.float32)
    com = g.uniform(-0.03, 0.03, (n, 3)).astype(np.float32)

    def full(value, dtype):
        return wp.full(n, value, dtype=dtype, device=dev)

    def zeros(dtype):
        return wp.zeros(n, dtype=dtype, device=dev)

    body_f, wrench, load, edge, calls = (
        zeros(wp.spatial_vector),
        zeros(wp.spatial_vector),
        zeros(float),
        zeros(float),
        zeros(int),
    )
    wp.launch(
        ski_forces,
        dim=n,
        device=dev,
        inputs=[
            wp.array(bodies, dtype=wp.transform, device=dev),
            wp.array(qd, dtype=wp.spatial_vector, device=dev),
            wp.array(com, dtype=wp.vec3, device=dev),
            wp.array(np.arange(n), dtype=int, device=dev),
            wp.array([mount] * n, dtype=wp.transform, device=dev),
            make_params(cfg),
            full(wp.vec3(*normal), wp.vec3),
            zeros(float),
            full(wp.vec4(bump, 2 * math.pi / 0.5, 0.3, 1.1), wp.vec4),
            full(wp.vec4(*grip_vector(cfg)), wp.vec4),
            full(1.0, float),
            full(wp.vec4(*profile), wp.vec4),
            body_f,
            wrench,
            load,
            edge,
            calls,
        ],
    )

    def matrix(s):
        return np.array(wp.quat_to_matrix(wp.transform_get_rotation(s))).reshape(3, 3)

    rot = torch.tensor(np.stack([matrix(s) for s in skis]), dtype=torch.float64)
    pos = torch.tensor(np.stack([np.array(wp.transform_get_translation(s)) for s in skis]), dtype=torch.float64)
    ref = torch.tensor(
        np.stack([np.array(wp.transform_point(b, wp.vec3(*c))) for b, c in zip(bodies, com.tolist(), strict=True)]),
        dtype=torch.float64,
    )
    surface = bumpy(slope, bump, 0.5, (0.3, 1.1), profile)
    f, t, info = SkiContact(cfg, dtype=torch.float64)(
        pos, rot, torch.tensor(qd[:, :3]).double(), torch.tensor(qd[:, 3:]).double(), ref, surface
    )
    w = wrench.numpy()
    assert (f.norm(dim=1) > 1).double().mean() > 0.4
    assert np.abs(w[:, :3] - f.numpy()).max() < 2e-3 * float(f.abs().max())
    assert np.abs(w[:, 3:] - t.numpy()).max() < 2e-3 * float(t.abs().max())
    assert np.abs(body_f.numpy() - w).max() < 1e-4 * float(np.abs(w).max())
    assert np.abs(edge.numpy() - info["edge"].numpy()).max() < 1e-4
    assert (calls.numpy() == 1).all()
