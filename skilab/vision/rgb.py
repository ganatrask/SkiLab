"""Shaded colour images of the slalom scene, and a colour detector that turns them back into pixel labels.

:func:`render_rgb` casts the same rays as :func:`skilab.vision.camera.render_labels` and shades them. The snow is lit
by the sun and a bluish sky using the bump normals, and poles and trees cast shadows on it. Poles are lit cylinders,
blended into the background by their pixel coverage so that thin, distant poles fade out. The sky is a gradient with
glare around the sun, and distant snow fades into haze. The image is then exposed, gamma-encoded, given sensor noise
and quantised to 8 bits.

:func:`segment` needs no learning. A pixel is a red or blue pole when its colour is saturated with that hue as its
strongest channel, or when that channel stands out from its row's local background. Short vertical runs are removed.
"""

from __future__ import annotations

import math

import torch
import warp as wp

from skilab.physics.kernels import snow_shape

from .camera import BLUE, RED, SNOW, CameraCfg, _device, _warp, intrinsics, snow_hit

HORIZON = wp.constant(wp.vec3(0.80, 0.87, 1.0))
ZENITH = wp.constant(wp.vec3(0.22, 0.42, 0.92))
SKY_LIGHT = wp.constant(wp.vec3(0.70, 0.80, 1.0))
SUN_LIGHT = wp.constant(wp.vec3(1.0, 0.98, 0.95))
TREE = wp.constant(wp.vec3(0.03, 0.07, 0.03))
SNOW_ALBEDO = wp.constant(0.9)
TREE_HEIGHT = wp.constant(5.0)
POLE_RED = (0.55, 0.03, 0.03)
POLE_BLUE = (0.03, 0.08, 0.55)


@wp.func
def pole_hit(o: wp.vec3, d: wp.vec3, base: wp.vec3, n: wp.vec3):
    """Ray distance, distance from the axis and height up the pole at the ray's closest approach to a pole axis."""
    w0 = o - base
    b = wp.dot(d, n)
    dd = wp.dot(d, w0)
    e = wp.dot(n, w0)
    q = 1.0 - b * b
    if q <= 1e-6:
        return wp.vec3(-1.0, 1e9, 0.0)
    t = (b * e - dd) / q
    s = e + t * b
    return wp.vec3(t, wp.length(w0 + t * d - s * n), s)


@wp.func
def tree_hit(o: wp.vec3, d: wp.vec3, tree: wp.vec4, n: wp.vec3):
    """Ray distance to a solid upright cylinder with base ``tree.xyz`` and radius ``tree.w``, or -1."""
    w0 = o - wp.vec3(tree[0], tree[1], tree[2])
    dp = d - wp.dot(d, n) * n
    wq = w0 - wp.dot(w0, n) * n
    a = wp.dot(dp, dp)
    b = wp.dot(wq, dp)
    c = wp.dot(wq, wq) - tree[3] * tree[3]
    disc = b * b - a * c
    if tree[3] <= 0.0 or a < 1e-9 or disc < 0.0:
        return -1.0
    t = (-b - wp.sqrt(disc)) / a
    h = wp.dot(w0 + t * d, n)
    if t > 0.0 and h > -0.5 and h < TREE_HEIGHT:
        return t
    return -1.0


@wp.kernel
def rgb_kernel(
    cam_p: wp.array(dtype=wp.vec3),
    cam_r: wp.array(dtype=wp.mat33),
    normal: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=float),
    bumps: wp.array(dtype=wp.vec4),
    profile: wp.array(dtype=wp.vec4),
    poles: wp.array2d(dtype=wp.vec3),
    albedo: wp.array2d(dtype=wp.vec3),
    trees: wp.array2d(dtype=wp.vec4),
    sun: wp.array(dtype=wp.vec3),
    light: wp.array(dtype=wp.vec4),
    tan_x: float,
    tan_y: float,
    pix: float,
    radius: float,
    height: float,
    k1s: wp.array(dtype=float),
    glares: wp.array(dtype=float),
    out: wp.array3d(dtype=wp.vec3),
):
    e, r, c = wp.tid()
    h_px = out.shape[1]
    w_px = out.shape[2]
    k1 = k1s[e]
    glare = glares[e]
    xd = (2.0 * (float(c) + 0.5) / float(w_px) - 1.0) * tan_x
    yd = (2.0 * (float(r) + 0.5) / float(h_px) - 1.0) * tan_y
    xu = xd
    yu = yd
    for _ in range(4):
        f1 = 1.0 + k1 * (xu * xu + yu * yu)
        xu = xd / f1
        yu = yd / f1
    d = wp.normalize(cam_r[e] @ wp.vec3(xu, yu, 1.0))
    o = cam_p[e]
    n = normal[e]
    sun_dir = sun[e]
    li = light[e]
    best = float(1e9)
    col = wp.vec3(0.0, 0.0, 0.0)
    t = snow_hit(o, d, n, offset[e], bumps[e], profile[e])
    if t > 0.0:
        best = t
        p = o + t * d
        u = wp.vec3(n[2], 0.0, -n[0])
        v = wp.vec3(0.0, 1.0, 0.0)
        g = snow_shape(p, n, bumps[e], profile[e])
        sn = wp.normalize(n - g[1] * u - g[2] * v)
        lit = float(1.0)
        q = p + 0.002 * n
        for j in range(poles.shape[1]):
            ph = pole_hit(q, sun_dir, poles[e, j], n)
            if ph[0] > 0.0 and ph[1] < radius and ph[2] >= 0.0 and ph[2] <= height:
                lit = 0.0
        for j in range(trees.shape[1]):
            if tree_hit(q, sun_dir, trees[e, j], n) > 0.0:
                lit = 0.0
        col = SNOW_ALBEDO * (li[0] * wp.max(wp.dot(sn, sun_dir), 0.0) * lit * SUN_LIGHT + li[1] * SKY_LIGHT)
        reflected = d - 2.0 * wp.dot(d, sn) * sn
        col = col + glare * lit * li[0] * wp.pow(wp.max(wp.dot(reflected, sun_dir), 0.0), 32.0) * SUN_LIGHT
        f = wp.exp(-t / li[3])
        col = f * col + (1.0 - f) * HORIZON
    else:
        z = wp.clamp(d[2] * 3.0, 0.0, 1.0)
        col = (1.0 - z) * HORIZON + z * ZENITH + li[2] * wp.pow(wp.max(wp.dot(d, sun_dir), 0.0), 64.0) * SUN_LIGHT
    for j in range(trees.shape[1]):
        tt = tree_hit(o, d, trees[e, j], n)
        if tt > 0.0 and tt < best:
            best = tt
            tr = trees[e, j]
            pt = o + tt * d - wp.vec3(tr[0], tr[1], tr[2])
            tn = wp.normalize(pt - wp.dot(pt, n) * n)
            col = wp.cw_mul(TREE, li[0] * wp.max(wp.dot(tn, sun_dir), 0.0) * SUN_LIGHT + li[1] * SKY_LIGHT)
            f = wp.exp(-tt / li[3])
            col = f * col + (1.0 - f) * HORIZON
    nearest = float(1e9)
    alpha = float(0.0)
    pole_col = wp.vec3(0.0, 0.0, 0.0)
    for j in range(poles.shape[1]):
        ph = pole_hit(o, d, poles[e, j], n)
        t2 = ph[0]
        if t2 > 0.0 and t2 < best and t2 < nearest and ph[2] >= 0.0 and ph[2] <= height:
            footprint = pix * t2
            cov = (wp.min(ph[1] + radius, 0.5 * footprint) - wp.max(ph[1] - radius, -0.5 * footprint)) / footprint
            if cov > 0.0:
                nearest = t2
                alpha = wp.min(cov, 1.0)
                pn = wp.normalize(o + t2 * d - poles[e, j] - ph[2] * n)
                pole_col = wp.cw_mul(
                    albedo[e, j], li[0] * wp.max(wp.dot(pn, sun_dir), 0.0) * SUN_LIGHT + li[1] * SKY_LIGHT
                )
    out[e, r, c] = alpha * pole_col + (1.0 - alpha) * col


@wp.kernel
def spray_kernel(blobs: wp.array2d(dtype=wp.vec4), img: wp.array3d(dtype=wp.vec3)):
    e, r, c = wp.tid()
    value = img[e, r, c]
    for m in range(blobs.shape[1]):
        b = blobs[e, m]
        dx = float(c) + 0.5 - b[0]
        dy = float(r) + 0.5 - b[1]
        if dx * dx + dy * dy < b[2] * b[2]:
            value = (1.0 - b[3]) * value + b[3] * wp.vec3(0.95, 0.95, 0.95)
    img[e, r, c] = value


@wp.func
def pixel(img: wp.array4d(dtype=wp.uint8), e: int, r: int, c: int):
    return wp.vec3(float(img[e, r, c, 0]), float(img[e, r, c, 1]), float(img[e, r, c, 2])) / 255.0


@wp.kernel
def colour_kernel(
    img: wp.array4d(dtype=wp.uint8), sat: float, contrast: float, min_value: float, out: wp.array3d(dtype=wp.uint8)
):
    e, r, c = wp.tid()
    w_px = img.shape[2]
    x = pixel(img, e, r, c)
    hi = wp.max(x[0], wp.max(x[1], x[2]))
    lo = wp.min(x[0], wp.min(x[1], x[2]))
    s = (hi - lo) / wp.max(hi, 1e-3)
    a = pixel(img, e, r, wp.clamp(c - 4, 0, w_px - 1))
    b = pixel(img, e, r, wp.clamp(c - 2, 0, w_px - 1))
    cc = pixel(img, e, r, wp.clamp(c + 2, 0, w_px - 1))
    dd = pixel(img, e, r, wp.clamp(c + 4, 0, w_px - 1))
    background = wp.vec3()
    for k in range(3):
        top = wp.max(wp.max(a[k], b[k]), wp.max(cc[k], dd[k]))
        bottom = wp.min(wp.min(a[k], b[k]), wp.min(cc[k], dd[k]))
        background[k] = (a[k] + b[k] + cc[k] + dd[k] - top - bottom) / 2.0
    rise = x - background
    mask = int(0)
    if (x[0] >= x[1] and x[0] >= x[2] and s > sat and hi > min_value) or rise[0] - (rise[1] + rise[2]) / 2.0 > contrast:
        mask = mask | 1
    if (x[2] > x[0] and x[2] > x[1] and s > sat and hi > min_value) or rise[2] - (rise[0] + rise[1]) / 2.0 > contrast:
        mask = mask | 2
    out[e, r, c] = wp.uint8(mask)


def sun_direction(elevation_deg: torch.Tensor, azimuth_deg: torch.Tensor) -> torch.Tensor:
    """Unit vectors towards the sun ``(n, 3)``; azimuth 0 points along world ``+x``."""
    el, az = torch.deg2rad(elevation_deg), torch.deg2rad(azimuth_deg)
    return torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)


def pole_albedo(n: int, poles: int, jitter=0.0, device="cpu") -> torch.Tensor:
    """Linear colour ``(n, poles, 3)`` of red and blue gates in turn.

    ``jitter`` in ``[0, 1]``, a number or one per environment, moves red towards orange, blue towards light blue and
    brightness by up to 50 %.
    """
    blue = (torch.arange(poles, device=device) // 2) % 2 == 1
    red_c, blue_c = torch.tensor(POLE_RED, device=device), torch.tensor(POLE_BLUE, device=device)
    albedo = torch.where(blue[:, None], blue_c, red_c).repeat(n, 1, 1)
    j = torch.as_tensor(jitter, dtype=torch.float, device=device).reshape(-1, 1, 1)
    if bool((j > 0).any()):
        u = torch.rand(n, poles, 3, device=device)
        zero = torch.zeros_like(u[..., 0])
        towards_light_blue = torch.stack([0.10 * u[..., 0], 0.30 * u[..., 1], zero], -1)
        towards_orange = torch.stack([zero, 0.25 * u[..., 0], 0.10 * u[..., 1]], -1)
        albedo = albedo + j * torch.where(blue[None, :, None], towards_light_blue, towards_orange)
        albedo = albedo * (1 + (2 * u[..., 2:] - 1) * 0.5 * j)
    return albedo


def rotation_vector(r: torch.Tensor) -> torch.Tensor:
    """Rotation vectors ``(n, 3)`` of rotation matrices ``(n, 3, 3)``."""
    w = torch.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], -1) / 2
    s = w.norm(dim=-1, keepdim=True)
    angle = torch.atan2(s, ((r.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2)[:, None])
    return w * torch.where(s > 1e-8, angle / s.clamp(min=1e-8), 1.0)


def rotation_matrix(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(n, 3, 3)`` of rotation vectors ``(n, 3)``."""
    a = v.norm(dim=-1)[:, None, None]
    k = v / a[..., 0].clamp(min=1e-9)
    z = torch.zeros_like(k[:, 0])
    skew = torch.stack([z, -k[:, 2], k[:, 1], k[:, 2], z, -k[:, 0], -k[:, 1], k[:, 0], z], -1).view(-1, 3, 3)
    return torch.eye(3, device=v.device) + torch.sin(a) * skew + (1 - torch.cos(a)) * skew @ skew


def render_rgb(
    cfg: CameraCfg,
    cam_p,
    cam_r,
    normal,
    offset,
    bumps,
    poles,
    sun,
    light,
    noise=2 / 255,
    exposure=None,
    gen=None,
    albedo=None,
    trees=None,
    motion=None,
    strength=None,
    profile=None,
) -> torch.Tensor:
    """8-bit colour images ``(n, H, W, 3)``.

    Args:
        cfg: Camera; sets lens distortion, snow glare, exposure range and spray.
        cam_p, cam_r, normal, offset, bumps, poles, profile: As in :func:`skilab.vision.camera.render_labels`.
        sun: Unit vectors towards the sun ``(n, 3)``.
        light: Sun strength, sky strength, sun glare and haze distance ``(n, 4)``.
        noise: Standard deviation of Gaussian sensor noise, in 0-1 units.
        exposure: Extra linear brightness multiplier ``(n,)``.
        albedo: Pole colours ``(n, P, 3)``; red and blue by default.
        trees: Tree bases and radii ``(n, T, 4)``.
        motion: ``(previous position, previous axes, fraction)``: blur over that fraction of the way back to the
            previous pose, in four sub-frames.
        strength: Per-environment scale ``(n, 4)`` of distortion, snow glare, spray and exposure range.
    """
    w, h, tan_x, tan_y, pix = intrinsics(cfg)
    n, dev = len(cam_p), cam_p.device
    albedo = pole_albedo(n, poles.shape[1], device=dev) if albedo is None else albedo
    trees = torch.zeros(n, 1, 4, device=dev) if trees is None or trees.shape[1] == 0 else trees
    scale = torch.ones(n, 4, device=dev) if strength is None else strength
    profile = torch.zeros(n, 4, device=dev) if profile is None else profile
    k1, glare, spray = cfg.distortion * scale[:, 0], cfg.snow_glare * scale[:, 1], cfg.spray * scale[:, 2]

    poses = [(cam_p, cam_r)]
    if motion is not None:
        prev_p, prev_r, frac = motion
        frac = torch.as_tensor(frac, dtype=torch.float, device=dev).expand(n)[:, None]
        if bool((frac > 0).any()):
            turn = rotation_vector(cam_r.transpose(1, 2) @ prev_r)
            taus = [frac * (i + 0.5) / 4 for i in range(4)]
            poses = [(cam_p + tau * (prev_p - cam_p), cam_r @ rotation_matrix(tau * turn)) for tau in taus]

    linear = 0
    for p, r in poses:
        part = torch.zeros(n, h, w, 3, device=dev)
        wp.launch(
            rgb_kernel,
            dim=(n, h, w),
            device=_device(cam_p),
            inputs=[
                _warp(p, wp.vec3),
                _warp(r, wp.mat33),
                _warp(normal, wp.vec3),
                _warp(offset, wp.float32),
                _warp(bumps, wp.vec4),
                _warp(profile, wp.vec4),
                _warp(poles, wp.vec3),
                _warp(albedo, wp.vec3),
                _warp(trees, wp.vec4),
                _warp(sun, wp.vec3),
                _warp(light, wp.vec4),
                tan_x,
                tan_y,
                pix,
                cfg.pole_radius,
                cfg.pole_height,
                _warp(k1, wp.float32),
                _warp(glare, wp.float32),
                wp.from_torch(part, dtype=wp.vec3),
            ],
        )
        linear = linear + part / len(poses)

    if cfg.spray:
        linear = linear.contiguous()
        count = torch.poisson(spray, generator=gen)
        most = int(count.max()) if n else 0
        if most:

            def uniform():
                return torch.rand(n, most, device=dev, generator=gen)

            used = torch.arange(most, device=dev)[None] < count[:, None]
            blobs = torch.stack(
                [w * uniform(), h * (0.5 + 0.5 * uniform()), 1.5 + 4.5 * uniform(), (0.5 + 0.4 * uniform()) * used], -1
            )
            wp.launch(
                spray_kernel,
                dim=(n, h, w),
                device=_device(cam_p),
                inputs=[_warp(blobs, wp.vec4), wp.from_torch(linear, dtype=wp.vec3)],
            )
    if cfg.exposure != (1.0, 1.0):
        lo, hi = (math.log(x) * scale[:, 3] for x in cfg.exposure)
        drawn = torch.exp(lo + (hi - lo) * torch.rand(n, device=dev, generator=gen))
        exposure = drawn if exposure is None else exposure * drawn
    if exposure is not None:
        linear = linear * exposure.view(-1, 1, 1, 1)
    img = linear.clamp(0, 1) ** (1 / 2.2)
    if noise:
        img = img + noise * torch.randn(img.shape, device=img.device, generator=gen)
    return (img.clamp(0, 1) * 255 + 0.5).to(torch.uint8)


def segment(rgb: torch.Tensor, sat=0.25, contrast=0.04, run=3, min_value=0.08) -> torch.Tensor:
    """Pixel labels ``(n, H, W)`` from colour images ``(n, H, W, 3)``.

    A pixel is a red or blue pole when its saturation exceeds ``sat`` with that hue the strongest channel and its
    value above ``min_value``, or when that channel rose by more than ``contrast`` over the other two relative to the
    row's local background (the middle two of the pixels 2 and 4 to either side). Vertical runs shorter than ``run``
    are removed. All other pixels are labelled snow; the spotter does not need to tell snow from sky.
    """
    n, h, w, _ = rgb.shape
    mask = torch.zeros(n, h, w, dtype=torch.uint8, device=rgb.device)
    if n:
        wp.launch(
            colour_kernel,
            dim=(n, h, w),
            device=_device(rgb),
            inputs=[
                wp.from_torch(rgb.contiguous(), dtype=wp.uint8),
                sat,
                contrast,
                min_value,
                wp.from_torch(mask, dtype=wp.uint8),
            ],
        )
    red, blue = (mask & 1) > 0, (mask & 2) > 0
    if run > 1:
        red, blue = _vertical_opening(red, run), _vertical_opening(blue, run)
    out = torch.full(rgb.shape[:3], SNOW, dtype=torch.uint8, device=rgb.device)
    out[red] = RED
    out[blue & ~red] = BLUE
    return out


def _vertical_opening(mask: torch.Tensor, run: int) -> torch.Tensor:
    f = mask.float()[:, None]

    def dilate(z):
        return torch.nn.functional.max_pool2d(z, (run, 1), 1, (run // 2, 0))

    return dilate(-dilate(-f))[:, 0] > 0.5
