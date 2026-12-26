"""Snow surfaces as signed-distance functions.

A surface maps points ``(..., 3)`` to their depth below the snow, measured along the local normal, and that unit
normal. Depth is positive inside the snow. All slopes fall towards ``+x``; ``y`` points left across the slope.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

Surface = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]

PROFILE_WIDTH = 2.0
"""Length [m] over which one change of steepness is blended in."""

NO_PROFILE = (0.0, 0.0, 0.0, 0.0)

BUMP_DIRECTIONS = ((1.0, 0.0), (0.6, 0.8), (0.6, -0.8))
"""Directions of the three bump waves in slope axes (downhill, left)."""


def flat() -> Surface:
    """Horizontal plane through the origin."""

    def surface(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = torch.zeros_like(p)
        n[..., 2] = 1.0
        return -p[..., 2], n

    return surface


def plane(angle: float) -> Surface:
    """Plane through the origin falling towards ``+x`` by ``angle`` [rad]."""

    def surface(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = p.new_tensor([math.sin(angle), 0.0, math.cos(angle)]).expand_as(p)
        return -(p * n).sum(-1), n

    return surface


def profile_height(x: torch.Tensor, profile, width: float = PROFILE_WIDTH) -> tuple[torch.Tensor, torch.Tensor]:
    """Height above the base plane and its downhill gradient for a slope whose steepness changes along the run.

    Args:
        x: Downhill coordinate [m].
        profile: ``(t1, x1, t2, x2)``. Around ``x1`` the slope steepens by an angle whose tangent is ``t1``, then by
            ``t2`` around ``x2``. Negative tangents make it flatter.
        width: Blend length of each change [m].
    """
    h = torch.zeros_like(x)
    g = torch.zeros_like(x)
    for tangent, x0 in ((profile[0], profile[1]), (profile[2], profile[3])):
        z = (x - x0) / width
        h = h - tangent * width * (z.clamp(min=0) + torch.log1p(torch.exp(-z.abs())))
        g = g - tangent * torch.sigmoid(z)
    return h, g


def bumpy(
    angle: float,
    height: float,
    wavelength: float,
    phase: tuple[float, float] = (0.0, 0.0),
    profile=NO_PROFILE,
) -> Surface:
    """A plane with bumps and an optional steepness profile.

    The bumps are three sine waves along ``BUMP_DIRECTIONS`` whose sum peaks at ``height``. Depth is exact to first
    order in the surface gradient, so keep ``2 * pi * height / wavelength`` and the profile tangents below about 0.2.

    Args:
        angle: Base slope [rad].
        height: Peak bump height [m].
        wavelength: Bump wavelength [m].
        phase: Phases of the first two waves [rad]; the third uses their sum.
        profile: Steepness profile, see :func:`profile_height`.
    """
    k = 2 * math.pi / wavelength
    phases = (phase[0], phase[1], phase[0] + phase[1])

    def surface(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = p.new_tensor([math.cos(angle), 0.0, -math.sin(angle)])
        n = p.new_tensor([math.sin(angle), 0.0, math.cos(angle)])
        v = p.new_tensor([0.0, 1.0, 0.0])
        x, y = p @ u, p @ v
        h, hx = profile_height(x, profile)
        hy = torch.zeros_like(x)
        for (a, b), q in zip(BUMP_DIRECTIONS, phases, strict=True):
            w = k * (a * x + b * y) + q
            h = h + height / 3 * torch.sin(w)
            c = height / 3 * k * torch.cos(w)
            hx, hy = hx + a * c, hy + b * c
        s = torch.sqrt(1 + hx**2 + hy**2)
        normal = (n - hx.unsqueeze(-1) * u - hy.unsqueeze(-1) * v) / s.unsqueeze(-1)
        return (h - p @ n) / s, normal

    return surface
