"""Camera-based gate spotting for slalom."""

from .camera import BLUE, RED, SKY, SNOW, CameraCfg, aim_seen, pole_bases, render_labels, spot
from .rgb import render_rgb, segment

__all__ = [
    "BLUE",
    "RED",
    "SKY",
    "SNOW",
    "CameraCfg",
    "aim_seen",
    "pole_bases",
    "render_labels",
    "render_rgb",
    "segment",
    "spot",
]
