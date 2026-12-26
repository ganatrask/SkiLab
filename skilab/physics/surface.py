"""Snow and ice conditions as ranges of contact parameters.

Each episode draws its own glide friction, grip and hardness from a :class:`SurfaceCfg`. The presets are plausible
starting points chosen by hand; they have not been fitted to measurements of real snow or ice.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SurfaceCfg:
    """Ranges drawn uniformly per episode; ``hardness`` is drawn log-uniformly."""

    glide: tuple[float, float]
    """Friction coefficient along the ski."""
    grip_flat: tuple[float, float]
    """Friction coefficient across a flat ski."""
    grip_edge: tuple[float, float]
    """Friction coefficient across a fully edged ski."""
    hardness: tuple[float, float]
    """Scale on the snow stiffness; damping scales with its square root."""


GROOMED = SurfaceCfg(glide=(0.02, 0.07), grip_flat=(0.20, 0.32), grip_edge=(0.9, 1.4), hardness=(0.5, 2.0))
"""Machine-groomed piste: the default."""

ICE = SurfaceCfg(glide=(0.01, 0.03), grip_flat=(0.08, 0.16), grip_edge=(0.4, 0.8), hardness=(1.5, 3.0))
"""Hard, icy piste: little friction, edges hold poorly, almost no give."""

POWDER = SurfaceCfg(glide=(0.06, 0.12), grip_flat=(0.30, 0.45), grip_edge=(1.0, 1.5), hardness=(0.3, 0.8))
"""Soft snow: more drag, skis sink deeper."""

SURFACES = {"groomed": GROOMED, "ice": ICE, "powder": POWDER}
