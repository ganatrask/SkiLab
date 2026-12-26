"""A camera 25 cm above a 6 degree slope, looking down the fall line at gates in known places."""

import math

import torch

from skilab.vision import CameraCfg, pole_bases

QUIET = CameraCfg(column_dropout=0.0, frame_loss=0.0, tilt_error=0.0, yaw_noise=0.0)
SMOOTH = (0.0, 1.0, 0.0, 0.0)
BUMPY = (0.006, 2 * math.pi / 0.7, 1.0, 2.0)
LIGHT = torch.tensor([[1.0, 0.35, 0.6, 25.0]])


PITCH = math.radians(15)


def scene(course, yaw=0.0, pitch=PITCH, height=0.25, bumps=SMOOTH):
    a = math.radians(6)
    c, s = math.cos(a), math.sin(a)
    axes = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])[None]
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    forward = torch.tensor([cp * cy, cp * sy, -sp])
    right = torch.tensor([sy, -cy, 0.0])
    down = torch.linalg.cross(forward, right)
    return {
        "cam_p": (axes @ torch.tensor([0.03 * cy, 0.03 * sy, height])[None, :, None])[..., 0],
        "cam_r": axes @ torch.stack([right, down, forward], 1)[None],
        "normal": axes[:, :, 2],
        "offset": torch.zeros(1),
        "bumps": torch.tensor([bumps]),
        "poles": pole_bases(torch.tensor([course]), 0.6, torch.zeros(1, 3), axes),
        "trunk": (axes @ torch.tensor([0.0, 0.0, 0.15])[None, :, None])[..., 0],
        "axes": axes,
    }


def view(sc):
    return [sc[k] for k in ("cam_p", "cam_r", "normal", "offset", "bumps", "poles")]
