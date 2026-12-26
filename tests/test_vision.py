"""Label camera and gate spotter on scenes with known answers."""

import math

import pytest
import torch
from scenes import BUMPY, QUIET, SMOOTH, scene, view

from skilab.physics import profile_height
from skilab.vision import BLUE, RED, SKY, SNOW, aim_seen, render_labels, spot

GATES = [(1.5, 0.4), (3.5, -0.4), (5.5, 0.4)]


def look(sc, yaw=0.0):
    labels = render_labels(QUIET, *view(sc))
    found = spot(
        QUIET,
        labels,
        sc["cam_p"],
        sc["cam_r"],
        sc["normal"],
        sc["offset"],
        sc["trunk"],
        sc["axes"],
        torch.tensor([yaw]),
    )
    return labels, found


def test_sees_snow_sky_and_both_colours():
    labels, _ = look(scene(GATES))
    assert (labels[0, -1] == SNOW).all() and (labels == RED).any() and (labels == BLUE).any()
    assert (labels[0, 0] == SKY).float().mean() > 0.5


@pytest.mark.parametrize("bumps", [SMOOTH, BUMPY])
def test_finds_the_next_two_gates(bumps):
    _, (gates, seen) = look(scene(GATES, bumps=bumps))
    assert seen.all()
    assert abs(gates[0, 0, 0] - 1.5) < 0.1 and abs(gates[0, 0, 1] - 0.4) < 0.05
    assert abs(gates[0, 1, 0] - 3.5) < 0.25 and abs(gates[0, 1, 1] + 0.4) < 0.1


def test_turned_trunk_reports_gates_in_its_own_axes():
    yaw = 0.3
    _, (gates, seen) = look(scene([(2.0, 0.0), (4.0, 0.3)], yaw=yaw), yaw=yaw)
    assert seen[0, 0]
    assert abs(gates[0, 0, 0] - 2 * math.cos(yaw)) < 0.12 and abs(gates[0, 0, 1] + 2 * math.sin(yaw)) < 0.08


def test_gate_out_of_view_is_not_seen_and_aim_goes_downhill():
    _, (gates, seen) = look(scene([(1.5, 3.0)]))
    assert not seen.any()
    assert aim_seen(gates, seen, torch.tensor([0.2])) == pytest.approx(-0.2)


def test_aim_points_left_for_a_gate_on_the_left():
    gates = torch.tensor([[[2.0, 0.4], [4.0, -0.4]]])
    assert aim_seen(gates, torch.tensor([[True, True]]), torch.zeros(1)) > 0


def test_steepness_change_ahead():
    """The snow drops away beyond the change, so more sky shows. The spotter assumes the plane under the camera: it
    still places the near gate, but misplaces the far one on the steeper part."""
    profile = torch.tensor([[math.tan(math.radians(8)), 2.5, 0.0, 0.0]])
    sc = scene([(1.5, 0.4), (3.5, -0.4)])
    u, n = sc["axes"][:, :, 0], sc["normal"]
    x = (sc["poles"] * u[:, None]).sum(-1)
    sc["poles"] = sc["poles"] + profile_height(x, profile[0])[0][..., None] * n[:, None]
    plain = render_labels(QUIET, *view(sc))
    labels = render_labels(QUIET, *view(sc), profile=profile)
    assert (labels == SKY).sum() > (plain == SKY).sum() + 50 and (labels == RED).any() and (labels == BLUE).any()
    h, g = profile_height((sc["cam_p"] * u).sum(-1), profile[0])
    m = torch.nn.functional.normalize(n - g[:, None] * u, dim=-1)
    q = sc["cam_p"] - ((sc["cam_p"] * n).sum(-1) - h)[:, None] * n
    gates, seen = spot(
        QUIET, labels, sc["cam_p"], sc["cam_r"], m, (q * m).sum(-1), sc["trunk"], sc["axes"], torch.zeros(1)
    )
    assert seen.all() and abs(gates[0, 0, 0] - 1.5) < 0.15 and abs(gates[0, 0, 1] - 0.4) < 0.06
    assert abs(gates[0, 1, 0] - 3.5) > abs(gates[0, 0, 0] - 1.5)
