import sys

import pytest

from skilab.robots import CameraMount, RobotModule, SkiMount, load_robot

UNIT = (0.0, 0.0, 0.0, 1.0)


def module(**changes):
    fields = {
        "name": "bot",
        "articulation": lambda: None,
        "root_body": "base",
        "mounts": (SkiMount("foot_l", ((0, 0, 0), UNIT)), SkiMount("foot_r", ((0, 0, 0), UNIT))),
        "sole_height": 0.5,
        "action_joints": ("l_knee", "r_knee"),
        "mirror": {"l_knee": ("r_knee", 1.0), "r_knee": ("l_knee", 1.0)},
    }
    return RobotModule(**(fields | changes))


def test_microduck_module():
    robot = load_robot("microduck")
    assert len(robot.action_joints) == 14 and len(robot.mounts) == 2
    assert robot.camera is not None and set(robot.camera.hold) <= set(robot.action_joints)
    assert robot.licence and robot.source


def test_valid_module_passes():
    module().validate()


@pytest.mark.parametrize(
    "changes",
    [
        {"mounts": ()},
        {"action_joints": ("l_knee", "l_knee")},
        {"mounts": (SkiMount("foot", ((0, 0, 0), (0.0, 0.0, 0.0, 2.0))),)},
        {"mirror": {"l_knee": ("r_knee", 1.0)}},
        {"mirror": {"l_knee": ("r_knee", 1.0), "r_knee": ("l_knee", -1.0)}},
        {"stance_width": (0.2, 0.1)},
        {"camera": CameraMount("head", (0, 0, 0), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), hold={"neck": 0.1})},
    ],
)
def test_inconsistent_module_is_rejected(changes):
    with pytest.raises(ValueError):
        module(**changes).validate()


def test_robot_from_another_package(tmp_path, monkeypatch):
    (tmp_path / "my_robots").mkdir()
    (tmp_path / "my_robots/__init__.py").write_text("")
    (tmp_path / "my_robots/bot.py").write_text(
        "from skilab.robots import RobotModule, SkiMount\n"
        "MOUNT = SkiMount('foot', ((0, 0, 0), (0, 0, 0, 1)))\n"
        "ROBOT = RobotModule('bot', lambda: None, 'base', (MOUNT,), 0.5, ('j',))\n"
    )
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    assert load_robot("my_robots.bot").name == "bot"


def test_module_without_robot_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "bad_robots").mkdir()
    (tmp_path / "bad_robots/__init__.py").write_text("")
    (tmp_path / "bad_robots/bot.py").write_text("ROBOT = 3\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    with pytest.raises(TypeError):
        load_robot("bad_robots.bot")
