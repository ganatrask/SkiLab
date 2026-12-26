"""A ray-cast colour camera for slalom, and a gate spotter that reads its pictures.

:func:`render_labels` casts one ray per pixel against the same snow surface the skis touch and against the slalom
poles, and labels each pixel sky, snow, red pole or blue pole: the output of an ideal colour segmenter.
:func:`spot` then works as a robot with a single colour camera would. It finds where each pole meets the snow, sends
that pixel's ray to the snow plane, pairs poles of one colour into gates and reports the next two gates ahead.

The camera measures no depth. The spotter is given the snow plane under the camera (with an error) and the robot's yaw
relative to the fall line (with noise), which a robot estimates from its joint encoders and IMU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import warp as wp

from skilab.physics.kernels import snow_shape

SKY, SNOW, RED, BLUE = 0, 1, 2, 3


@dataclass
class CameraCfg:
    """Camera, course markers, spotter errors and, for RGB images, lighting and image degradations."""

    size: tuple[int, int] = (160, 120)
    """Image width and height [px]."""
    fov_deg: tuple[float, float] = (62.2, 48.8)
    """Horizontal and vertical field of view [deg]."""
    pole_radius: float = 0.01
    pole_height: float = 0.30
    coverage: float = 0.3
    """Labels only: a pole marks a pixel when it covers at least this fraction of the pixel's width."""
    period: int = 2
    """Control steps between frames."""
    latency: int | None = None
    """Control steps from taking a frame to the policy seeing it; ``None`` equals ``period``."""
    column_dropout: float = 0.1
    """Chance that the spotter misses a pole base in an image column."""
    frame_loss: float = 0.05
    """Chance that a frame is lost; the previous estimate is kept."""
    tilt_error: float = 0.03
    """Error in the snow plane the spotter assumes, drawn per episode [rad]."""
    yaw_noise: float = 0.02
    """Error in the robot's yaw relative to the fall line, drawn per frame [rad]."""
    misalign_deg: float = 0.0
    """Unknown rotation of the camera about a random axis, drawn per episode [deg]."""
    image: str = "labels"
    """``"labels"``: ideal colour labels. ``"rgb"``: shaded colour images read by a colour detector."""
    sun_elevation_deg: tuple[float, float] = (25.0, 45.0)
    """RGB: sun elevation range, drawn per episode; the azimuth is uniform."""
    light: tuple[float, float, float, float] = (1.0, 0.35, 0.6, 25.0)
    """RGB: sun strength, sky strength, glare around the sun and haze distance [m]."""
    noise: float = 2 / 255
    """RGB: Gaussian sensor noise per pixel and channel."""
    trees: int = 0
    """RGB: dark tree trunks beside the course, which cast shadows and hide what is behind them."""
    snow_glare: float = 0.0
    """RGB: strength of the sun's specular highlight on the snow."""
    exposure: tuple[float, float] = (1.0, 1.0)
    """RGB: brightness multiplier, drawn log-uniformly per frame."""
    shutter_ms: float = 0.0
    """RGB: exposure time for motion blur [ms]."""
    shake_deg: float = 0.0
    """RGB: unknown random rotation per frame [deg]."""
    distortion: float = 0.0
    """RGB: radial lens distortion ``k1``; negative is barrel. The spotter assumes a pinhole camera."""
    pole_colour_jitter: float = 0.0
    """RGB: per-pole colour and brightness variation, 0 to 1."""
    spray: float = 0.0
    """RGB: mean number of white snow blobs in the lower half of each image."""
    vary: bool = False
    """Scale every RGB degradation and ``misalign_deg`` by a uniform 0-1 draw per episode."""

    def __post_init__(self):
        if self.image not in ("labels", "rgb"):
            raise ValueError(f"image must be 'labels' or 'rgb', got {self.image!r}")

    @property
    def delay(self) -> int:
        """Control steps from taking a frame to the policy seeing it."""
        return self.period if self.latency is None else self.latency


RANDOMISED_RGB = CameraCfg(
    image="rgb",
    vary=True,
    sun_elevation_deg=(5.0, 70.0),
    trees=40,
    snow_glare=1.0,
    exposure=(0.4, 2.5),
    shutter_ms=20.0,
    shake_deg=2.0,
    distortion=-0.15,
    pole_colour_jitter=1.0,
    spray=6.0,
    misalign_deg=3.0,
)
"""RGB images with every degradation drawn per episode, for training policies that must cope with them."""


def intrinsics(cfg: CameraCfg) -> tuple[int, int, float, float, float]:
    """Width, height, tangents of the half fields of view, and the angular size of one pixel."""
    w, h = cfg.size
    tan_x, tan_y = (math.tan(math.radians(a) / 2) for a in cfg.fov_deg)
    return w, h, tan_x, tan_y, 2 * tan_x / w


@wp.func
def snow_hit(o: wp.vec3, d: wp.vec3, n: wp.vec3, offset: float, bumps: wp.vec4, profile: wp.vec4):
    """Distance along the unit ray ``o + t d`` to the snow surface, or -1 if it misses."""
    den = wp.dot(d, n)
    u = wp.vec3(n[2], 0.0, -n[0])
    du = wp.dot(d, u)
    t = float(8.0)
    if den < -1e-6:
        t = (offset - wp.dot(o, n)) / den
    for _ in range(6):
        p = o + t * d
        g = snow_shape(p, n, bumps, profile)
        r = wp.dot(p, n) - offset - g[0]
        t = t - r / wp.min(den - g[1] * du - g[2] * d[1], -1e-4)
    p = o + t * d
    r = wp.dot(p, n) - offset - snow_shape(p, n, bumps, profile)[0]
    if wp.abs(r) > 1e-3 or t <= 0.0:
        t = -1.0
    return t


@wp.kernel
def label_kernel(
    cam_p: wp.array(dtype=wp.vec3),
    cam_r: wp.array(dtype=wp.mat33),
    normal: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=float),
    bumps: wp.array(dtype=wp.vec4),
    profile: wp.array(dtype=wp.vec4),
    poles: wp.array2d(dtype=wp.vec3),
    tan_x: float,
    tan_y: float,
    pix: float,
    radius: float,
    height: float,
    coverage: float,
    out: wp.array3d(dtype=wp.uint8),
):
    e, r, c = wp.tid()
    h_px = out.shape[1]
    w_px = out.shape[2]
    x = (2.0 * (float(c) + 0.5) / float(w_px) - 1.0) * tan_x
    y = (2.0 * (float(r) + 0.5) / float(h_px) - 1.0) * tan_y
    d = wp.normalize(cam_r[e] @ wp.vec3(x, y, 1.0))
    o = cam_p[e]
    n = normal[e]
    best = float(1e9)
    label = int(0)
    hit = snow_hit(o, d, n, offset[e], bumps[e], profile[e])
    if hit > 0.0:
        best = hit
        label = 1
    for j in range(poles.shape[1]):
        w0 = o - poles[e, j]
        b = wp.dot(d, n)
        dd = wp.dot(d, w0)
        ee = wp.dot(n, w0)
        q = 1.0 - b * b
        if q > 1e-6:
            t = (b * ee - dd) / q
            s = ee + t * b
            if t > 0.0 and t < best and s >= 0.0 and s <= height:
                dist = wp.length(w0 + t * d - s * n)
                footprint = pix * t
                covered = wp.min(dist + radius, 0.5 * footprint) - wp.max(dist - radius, -0.5 * footprint)
                if covered / footprint >= coverage:
                    best = t
                    label = 2 + (j // 2) % 2
    out[e, r, c] = wp.uint8(label)


def _warp(x: torch.Tensor, dtype):
    return wp.from_torch(x.contiguous().float(), dtype=dtype)


def _device(x: torch.Tensor) -> str:
    return str(x.device) if x.is_cuda else "cpu"


def pole_bases(course: torch.Tensor, width: float, origin: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """World positions ``(n, 2 G, 3)`` of the pole bases, left then right pole of each gate.

    Args:
        course: Gate centres ``(n, G, 2)`` in slope axes (downhill, left) from ``origin``.
        width: Distance between the two poles of a gate [m].
        origin: Course origin on the base plane ``(n, 3)``.
        axes: Slope axes (downhill, left, normal) as columns ``(n, 3, 3)``.
    """
    n, g = course.shape[:2]
    y = torch.tensor([width / 2, -width / 2], device=course.device)
    local = torch.stack(
        [course[..., None, 0].expand(n, g, 2), course[..., None, 1] + y, torch.zeros(n, g, 2, device=course.device)], -1
    ).view(n, 2 * g, 3)
    return origin[:, None] + (axes[:, None] @ local[..., None])[..., 0]


def render_labels(cfg: CameraCfg, cam_p, cam_r, normal, offset, bumps, poles, profile=None) -> torch.Tensor:
    """Pixel labels ``(n, H, W)`` as ``uint8``.

    Args:
        cam_p: Camera positions ``(n, 3)``.
        cam_r: Camera axes ``(n, 3, 3)``; columns are right, down and forward in world.
        normal, offset, bumps, profile: Snow of each environment, as in :class:`skilab.sim.SnowForce`.
        poles: Pole bases ``(n, P, 3)``; poles ``2k`` and ``2k + 1`` form gate ``k``, coloured red and blue in turn.
    """
    n = len(cam_p)
    profile = torch.zeros(n, 4, device=cam_p.device) if profile is None else profile
    w, h, tan_x, tan_y, pix = intrinsics(cfg)
    out = torch.zeros(n, h, w, dtype=torch.uint8, device=cam_p.device)
    wp.launch(
        label_kernel,
        dim=(n, h, w),
        device=_device(cam_p),
        inputs=[
            _warp(cam_p, wp.vec3),
            _warp(cam_r, wp.mat33),
            _warp(normal, wp.vec3),
            _warp(offset, wp.float32),
            _warp(bumps, wp.vec4),
            _warp(profile, wp.vec4),
            _warp(poles, wp.vec3),
            tan_x,
            tan_y,
            pix,
            cfg.pole_radius,
            cfg.pole_height,
            cfg.coverage,
            wp.from_torch(out, dtype=wp.uint8),
        ],
    )
    return out


def spot(cfg: CameraCfg, labels, cam_p, cam_r, normal, offset, trunk, axes, yaw, width=0.6, max_poles=16, gen=None):
    """The next two gates seen in a labelled image.

    Args:
        labels: Output of :func:`render_labels` or :func:`skilab.vision.rgb.segment`.
        cam_p, cam_r: Camera pose the spotter assumes.
        normal, offset: Snow plane the spotter assumes, ``q . normal = offset``.
        trunk: Robot position ``(n, 3)``.
        axes: Slope axes ``(n, 3, 3)``.
        yaw: The spotter's estimate of the robot's yaw relative to the fall line ``(n,)``.
        width: Gate width [m].

    Returns:
        Gate centres ``(n, 2, 2)`` as (ahead, left) of the robot, turned with its yaw, and whether each was seen.
    """
    w, h, tan_x, tan_y, _ = intrinsics(cfg)
    n, dev = len(labels), labels.device
    pole = labels >= RED
    beside = torch.zeros_like(pole[:, 1:])
    beside[..., 1:] |= pole[:, 1:, :-1]
    beside[..., :-1] |= pole[:, 1:, 1:]
    base = pole[:, :-1] & (labels[:, 1:] == SNOW) & ~beside
    rows = torch.arange(1, h, dtype=torch.uint8, device=dev).view(1, -1, 1)
    r = (base.to(torch.uint8) * rows).amax(1).long()
    ok = r > 0
    if cfg.column_dropout:
        ok &= torch.rand(n, w, device=dev, generator=gen) >= cfg.column_dropout
    colour = labels.gather(1, (r - 1).clamp(min=0)[:, None]).squeeze(1)

    u = (2 * (torch.arange(w, device=dev) + 0.5) / w - 1) * tan_x
    rays = cam_r @ torch.stack([u.expand(n, w), (2 * r.float() / h - 1) * tan_y, torch.ones(n, w, device=dev)], 1)
    den = (normal[..., None] * rays).sum(1)
    t = (offset - (normal * cam_p).sum(-1))[:, None] / den.where(den < -1e-6, -1.0)
    ok &= (den < -1e-6) & (t > 0) & (t < 15)
    g = (cam_p[..., None] + t[:, None] * rays - trunk[..., None]).transpose(1, 2) @ axes
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    p = torch.stack([c * g[..., 0] + s * g[..., 1], c * g[..., 1] - s * g[..., 0]], -1)

    prev = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=dev), ok[:, :-1]], 1)
    jump = (colour[:, 1:] != colour[:, :-1]) | ((p[:, 1:] - p[:, :-1]).norm(dim=-1) > 0.15)
    jump = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=dev), jump], 1)
    sid = ((ok & (~prev | jump)).cumsum(1) - 1).clamp(max=max_poles)
    sid = torch.where(ok, sid, max_poles)
    k = max_poles + 1
    count = torch.zeros(n, k, device=dev).scatter_add_(1, sid, ok.float())
    pos = torch.zeros(n, k, 2, device=dev).scatter_add_(1, sid[..., None].expand(-1, -1, 2), p * ok[..., None])
    pos = pos[:, :-1] / count[:, :-1, None].clamp(min=1)
    col = torch.zeros(n, k, dtype=torch.long, device=dev).scatter_reduce_(1, sid, colour.long() * ok, "amax")[:, :-1]
    seen = count[:, :-1] > 0

    gap = ((pos[:, :, None] - pos[:, None]).norm(dim=-1) - width).abs()
    upper = torch.ones(max_poles, max_poles, dtype=torch.bool, device=dev).triu(1)
    pair = seen[:, :, None] & seen[:, None] & (col[:, :, None] == col[:, None]) & (gap < 0.2) & upper
    j = torch.where(pair, gap, torch.inf).argmin(2)
    centre = (pos + pos.gather(1, j[..., None].expand(-1, -1, 2))) / 2
    key = torch.where(pair.any(2) & (centre[..., 0] > -0.05), centre[..., 0], torch.inf)
    first, order = key.topk(2, dim=1, largest=False)
    return centre.gather(1, order[..., None].expand(-1, -1, 2)), torch.isfinite(first)


def aim_seen(gates, seen, yaw, min_ahead=0.5, blend=0.6):
    """Heading towards the gates seen, relative to the robot [rad, positive left]; downhill if none was seen."""

    def heading(k):
        return torch.where(seen[:, k], torch.atan2(gates[:, k, 1], gates[:, k, 0].clamp(min=min_ahead)), -yaw)

    w = torch.where(seen[:, 0], ((blend - gates[:, 0, 0]) / blend).clamp(0, 1) * 0.5, 0.0)
    return (1 - w) * heading(0) + w * heading(1)
