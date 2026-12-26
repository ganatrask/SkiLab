"""An independent, unbatched NumPy implementation of the contact force on flat snow, used as a known answer."""

import numpy as np


def wrench(cfg, k, c, pos, rot, lin_vel, ang_vel, ref):
    x = np.linspace(-0.48, 0.48, cfg.stations) * cfg.length
    stations = np.array([[a, b, 0.0] for a in x for b in (-cfg.width / 2, cfg.width / 2)])
    p = pos + stations @ rot.T
    depth = -p[:, 2]
    r = p - ref
    v = lin_vel + np.cross(ang_vel, r)
    fn = np.where(depth > 0, np.maximum(k * depth - c * v[:, 2], 0), 0)
    t0 = rot[:, 0].copy()
    t0[2] = 0
    t0 /= np.linalg.norm(t0)
    l0 = np.array([-t0[1], t0[0], 0])
    edge = np.arctan2(rot[:, 2] @ l0, rot[2, 2])
    q = np.clip((abs(edge) - cfg.edge_on) / (cfg.edge_full - cfg.edge_on), 0, 1)
    q = q * q * (3 - 2 * q)
    turn = np.sign(edge) * q * stations[:, 0] / (cfg.sidecut_radius * max(np.cos(edge), 0.2))
    t = np.cos(turn)[:, None] * t0 + np.sin(turn)[:, None] * l0
    lat = -np.sin(turn)[:, None] * t0 + np.cos(turn)[:, None] * l0
    vt, vl = (v * t).sum(1), (v * lat).sum(1)
    f = -(cfg.glide_friction * fn * np.tanh(vt / cfg.slip_speed))[:, None] * t
    grip = cfg.grip_flat + (cfg.grip_edge - cfg.grip_flat) * q
    f -= (grip * fn * np.tanh(vl / cfg.slip_speed))[:, None] * lat
    f[:, 2] += fn
    return f.sum(0), np.cross(r, f).sum(0)
