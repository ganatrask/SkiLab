"""Ski-snow contact physics: surfaces, contact parameters and the force model."""

from .contact import SkiContact, SkiContactCfg
from .surface import GROOMED, ICE, POWDER, SURFACES, SurfaceCfg
from .terrain import NO_PROFILE, PROFILE_WIDTH, Surface, bumpy, flat, plane, profile_height

__all__ = [
    "GROOMED",
    "ICE",
    "NO_PROFILE",
    "POWDER",
    "PROFILE_WIDTH",
    "SURFACES",
    "SkiContact",
    "SkiContactCfg",
    "Surface",
    "SurfaceCfg",
    "bumpy",
    "flat",
    "plane",
    "profile_height",
]
