"""Warp implementation of the ski-snow contact used inside the simulator.

One thread computes the wrench on one ski. Snow parameters are arrays with one entry per ski, so every environment can
have its own slope, bumps, steepness profile, friction and hardness. :mod:`skilab.physics.contact` is the reference
this kernel is tested against.
"""

from __future__ import annotations

import warp as wp

from .contact import SkiContactCfg
from .terrain import PROFILE_WIDTH as _PROFILE_WIDTH

PROFILE_WIDTH = wp.constant(_PROFILE_WIDTH)


@wp.struct
class SkiParams:
    length: float
    width: float
    edge_on: float
    edge_full: float
    k: float
    c: float
    slip_speed: float
    stations: int


def make_params(cfg: SkiContactCfg) -> SkiParams:
    """Kernel parameters for a ski configuration."""
    p = SkiParams()
    p.length, p.width = cfg.length, cfg.width
    p.edge_on, p.edge_full = cfg.edge_on, cfg.edge_full
    p.k, p.c = cfg.point_stiffness(), cfg.point_damping()
    p.slip_speed, p.stations = cfg.slip_speed, cfg.stations
    return p


def grip_vector(cfg: SkiContactCfg) -> tuple[float, float, float, float]:
    """``(glide friction, flat grip, edged grip, 1 / sidecut radius)``, the per-ski grip array layout."""
    return cfg.glide_friction, cfg.grip_flat, cfg.grip_edge, 1.0 / cfg.sidecut_radius


@wp.func
def softplus(z: float):
    return wp.max(z, 0.0) + wp.log(1.0 + wp.exp(-wp.abs(z)))


@wp.func
def snow_shape(p: wp.vec3, n: wp.vec3, bumps: wp.vec4, profile: wp.vec4):
    """Height above the base plane and its downhill and leftward gradients.

    ``bumps`` is ``(height, wavenumber, phase 1, phase 2)`` and ``profile`` is ``(t1, x1, t2, x2)``, matching
    :func:`skilab.physics.terrain.bumpy`.
    """
    x, y, k = p[0] * n[2] - p[2] * n[0], p[1], bumps[1]
    a = bumps[0] / 3.0
    w0 = k * x + bumps[2]
    w1 = k * (0.6 * x + 0.8 * y) + bumps[3]
    w2 = k * (0.6 * x - 0.8 * y) + bumps[2] + bumps[3]
    c0, c1, c2 = wp.cos(w0), wp.cos(w1), wp.cos(w2)
    h = a * (wp.sin(w0) + wp.sin(w1) + wp.sin(w2))
    hx = a * k * (c0 + 0.6 * (c1 + c2))
    hy = a * k * 0.8 * (c1 - c2)
    z1 = (x - profile[1]) / PROFILE_WIDTH
    z2 = (x - profile[3]) / PROFILE_WIDTH
    h = h - PROFILE_WIDTH * (profile[0] * softplus(z1) + profile[2] * softplus(z2))
    hx = hx - profile[0] / (1.0 + wp.exp(-z1)) - profile[2] / (1.0 + wp.exp(-z2))
    return wp.vec3(h, hx, hy)


@wp.func
def snow_surface(p: wp.vec3, n: wp.vec3, offset: float, bumps: wp.vec4, profile: wp.vec4):
    """Local normal and depth below the snow: ``(nx, ny, nz, depth)``. The base plane falls towards ``+x``."""
    u = wp.vec3(n[2], 0.0, -n[0])
    v = wp.vec3(0.0, 1.0, 0.0)
    g = snow_shape(p, n, bumps, profile)
    s = wp.sqrt(1.0 + g[1] * g[1] + g[2] * g[2])
    m = (n - g[1] * u - g[2] * v) / s
    return wp.vec4(m[0], m[1], m[2], (offset + g[0] - wp.dot(p, n)) / s)


@wp.kernel
def ski_forces(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    ski_body: wp.array(dtype=int),
    ski_mount: wp.array(dtype=wp.transform),
    params: SkiParams,
    normal: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=float),
    bumps: wp.array(dtype=wp.vec4),
    grip: wp.array(dtype=wp.vec4),
    hardness: wp.array(dtype=float),
    profile: wp.array(dtype=wp.vec4),
    body_f: wp.array(dtype=wp.spatial_vector),
    wrench: wp.array(dtype=wp.spatial_vector),
    load: wp.array(dtype=float),
    edge: wp.array(dtype=float),
    calls: wp.array(dtype=int),
):
    """Add each ski's snow wrench to the body it is mounted on.

    ``ski_mount`` is the centre of the running surface in the body frame, x forward and z up. Outputs per ski: the
    wrench about the body's centre of mass, the total normal load, the mean edge angle and a running count of
    evaluations, which checks that the force is applied on every physics step.
    """
    i = wp.tid()
    b = ski_body[i]
    body = body_q[b]
    ski = wp.transform_multiply(body, ski_mount[i])
    com = wp.transform_point(body, body_com[b])
    v0, w = wp.spatial_top(body_qd[b]), wp.spatial_bottom(body_qd[b])
    fwd = wp.transform_vector(ski, wp.vec3(1.0, 0.0, 0.0))
    up = wp.transform_vector(ski, wp.vec3(0.0, 0.0, 1.0))
    g = grip[i]
    kp = params.k * hardness[i]
    cp = params.c * wp.sqrt(hardness[i])
    force, torque = wp.vec3(0.0), wp.vec3(0.0)
    total_load, edge_sum = float(0.0), float(0.0)
    for s in range(params.stations):
        x = (-0.48 + 0.96 * float(s) / float(params.stations - 1)) * params.length
        for side in range(2):
            p = wp.transform_point(ski, wp.vec3(x, (float(side) - 0.5) * params.width, 0.0))
            surf = snow_surface(p, normal[i], offset[i], bumps[i], profile[i])
            n, depth = wp.vec3(surf[0], surf[1], surf[2]), surf[3]
            t0 = wp.normalize(fwd - wp.dot(fwd, n) * n)
            l0 = wp.cross(n, t0)
            e = wp.atan2(wp.dot(up, l0), wp.dot(up, n))
            edge_sum += e
            if depth > 0.0:
                q = wp.clamp((wp.abs(e) - params.edge_on) / (params.edge_full - params.edge_on), 0.0, 1.0)
                q = q * q * (3.0 - 2.0 * q)
                turn = wp.sign(e) * q * x * g[3] / wp.max(wp.cos(e), 0.2)
                ca, sa = wp.cos(turn), wp.sin(turn)
                t = ca * t0 + sa * l0
                lat = ca * l0 - sa * t0
                r = p - com
                v = v0 + wp.cross(w, r)
                fn = wp.max(kp * depth - cp * wp.dot(v, n), 0.0)
                glide = g[0] * fn * wp.tanh(wp.dot(v, t) / params.slip_speed)
                side_grip = (g[1] + (g[2] - g[1]) * q) * fn * wp.tanh(wp.dot(v, lat) / params.slip_speed)
                f = fn * n - glide * t - side_grip * lat
                force += f
                torque += wp.cross(r, f)
                total_load += fn
    out = wp.spatial_vector(force, torque)
    wp.atomic_add(body_f, b, out)
    wrench[i] = out
    load[i] = total_load
    edge[i] = edge_sum / float(2 * params.stations)
    calls[i] = calls[i] + 1
