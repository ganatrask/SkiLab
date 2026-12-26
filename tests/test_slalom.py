import pytest
import torch

from skilab.tasks.slalom import STANDARD, TIGHT, aim, courses, crossed


@pytest.mark.parametrize("spec", [STANDARD, TIGHT])
def test_courses_alternate_and_are_reproducible(spec):
    c = courses(200, **spec, seed=1)
    assert (c[:, 1:, 1] * c[:, :-1, 1] < 0).all()
    assert torch.equal(c, courses(200, **spec, seed=1)) and not torch.equal(c, courses(200, **spec, seed=2))


@pytest.mark.parametrize("spec", [STANDARD, TIGHT])
def test_straight_down_the_middle_passes_no_gate(spec):
    c = courses(200, **spec, seed=1)
    x = c[..., 0].flatten()
    k = torch.arange(spec["gates"]).repeat(200)
    every = c.repeat_interleave(spec["gates"], 0)
    n = len(x)
    skis = torch.tensor([[0.045, -0.045]]).repeat(n, 1)
    over, through = crossed(x - 0.01, x + 0.01, torch.zeros(n), skis, every, k, spec["width"])
    assert over.all() and not through.any()
    centre = every[torch.arange(n), k, 1]
    over, through = crossed(x - 0.01, x + 0.01, centre, centre[:, None] + skis, every, k, spec["width"])
    assert through.all()


def test_one_ski_outside_is_a_miss_and_gates_count_once():
    course = torch.tensor([[[2.0, 0.4]]])

    def cross(x0, x1, y, k=0):
        skis = torch.tensor([[y + 0.05, y - 0.05]])
        over, through = crossed(
            torch.tensor([x0]), torch.tensor([x1]), torch.tensor([y]), skis, course, torch.tensor([k]), 0.6
        )
        return [bool(over), bool(through)]

    assert cross(1.9, 2.1, 0.4) == [True, True]
    assert cross(1.9, 2.1, 0.66) == [True, False]
    assert cross(2.1, 2.2, 0.4) == [False, False]
    assert cross(1.9, 2.1, 0.4, k=1) == [False, False]


def test_aim_points_towards_the_next_gate():
    course = torch.tensor([[[2.0, 0.4], [4.0, -0.4]]])
    assert aim(torch.zeros(1, 2), course, torch.tensor([0])) > 0
    assert aim(torch.tensor([[2.1, 0.4]]), course, torch.tensor([1])) < 0
