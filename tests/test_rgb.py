"""Colour images and the colour detector: gates found in colour must match those found in ideal labels, and an
empty slope must show no poles."""

from dataclasses import replace

import pytest
import torch
from scenes import BUMPY, LIGHT, QUIET, SMOOTH, scene, view

from skilab.vision import RED, render_labels, render_rgb, segment, spot
from skilab.vision.rgb import rotation_matrix, rotation_vector, sun_direction

GATES = [(1.5, 0.4), (3.5, -0.4), (5.5, 0.4)]


def sun(elevation, azimuth):
    return sun_direction(torch.tensor([elevation]), torch.tensor([azimuth]))


def colour(sc, elevation=35.0, azimuth=150.0, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return render_rgb(QUIET, *view(sc), sun(elevation, azimuth), LIGHT, gen=gen)


def gates(sc, labels):
    return spot(
        QUIET, labels, sc["cam_p"], sc["cam_r"], sc["normal"], sc["offset"], sc["trunk"], sc["axes"], torch.zeros(1)
    )


@pytest.mark.parametrize(
    "bumps,elevation,azimuth",
    [(SMOOTH, 35.0, 150.0), (BUMPY, 35.0, 150.0), (SMOOTH, 12.0, 60.0), (SMOOTH, 60.0, 200.0)],
)
def test_colour_finds_the_same_gates_as_labels(bumps, elevation, azimuth):
    sc = scene(GATES, bumps=bumps)
    (g1, s1), (g2, s2) = gates(sc, render_labels(QUIET, *view(sc))), gates(sc, segment(colour(sc, elevation, azimuth)))
    assert s1.all() and s2.all() and (g1 - g2).abs().max() < 0.05


@pytest.mark.parametrize("bumps,elevation,azimuth", [(SMOOTH, 35.0, 150.0), (BUMPY, 15.0, 300.0), (BUMPY, 55.0, 90.0)])
def test_empty_slope_has_no_poles(bumps, elevation, azimuth):
    sc = scene([(40.0, 0.0)], bumps=bumps)
    for seed in range(3):
        assert (segment(colour(sc, elevation, azimuth, seed)) >= RED).sum() == 0


def test_image_looks_like_a_sunny_slope():
    sc = scene([(1.5, 0.4), (3.5, -0.4)])
    x = colour(sc)[0].float() / 255
    labels = render_labels(QUIET, *view(sc))[0]
    assert x[labels == 1].mean() > 0.7
    assert x[labels == 0][:, 2].mean() > x[labels == 0][:, 0].mean()


DEGRADATIONS = [
    {"trees": 1},
    {"snow_glare": 1.0},
    {"exposure": (0.3, 0.3)},
    {"distortion": -0.25},
    {"spray": 6.0},
    {"shutter_ms": 10.0},
]


@pytest.mark.parametrize("change", DEGRADATIONS, ids=lambda c: next(iter(c)))
def test_each_degradation_changes_the_image(change):
    sc = scene([(1.5, 0.4), (3.5, -0.4)])
    light = sun(35.0, 0.0)

    def render(cfg, **kw):
        return render_rgb(cfg, *view(sc), light, LIGHT, 0.0, gen=torch.Generator().manual_seed(0), **kw).float()

    base, extra = render(QUIET), {}
    if "trees" in change:
        base_point = (sc["axes"] @ torch.tensor([3.0, -0.9, 0.0])[None, :, None])[..., 0][:, None]
        extra["trees"] = torch.cat([base_point, torch.tensor([[[0.3]]])], -1)
    if "shutter_ms" in change:
        extra["motion"] = (sc["cam_p"], sc["cam_r"] @ rotation_matrix(torch.tensor([[0.0, 0.05, 0.0]])), 1.0)
    changed = render(replace(QUIET, **change), **extra)
    assert (changed - base).abs().amax(-1).gt(8).float().mean() > 0.005
    still = {"motion": (sc["cam_p"], sc["cam_r"], 0.0)} if "shutter_ms" in change else {}
    assert torch.equal(render(QUIET, **still), base)


def test_rotation_vector_inverts_rotation_matrix():
    v = torch.randn(50, 3) * 0.8
    assert torch.allclose(rotation_vector(rotation_matrix(v)), v, atol=1e-5)
