"""The ski command: a heading relative to the fall line and a speed limit, where a limit of zero means stop."""

from __future__ import annotations

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils.configclass import configclass


class SkiCommand(CommandTerm):
    """``(heading [rad, positive left of downhill], speed limit [m/s])``. A speed limit of 0 commands a stop."""

    cfg: SkiCommandCfg

    def __init__(self, cfg: SkiCommandCfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 2, device=self.device)
        for key in ("heading_error_deg", "speed", "overspeed"):
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _resample_command(self, env_ids):
        k = len(self._command[env_ids])
        heading = torch.empty(k, device=self.device).uniform_(*self.cfg.heading)
        speed = torch.empty(k, device=self.device).uniform_(*self.cfg.speed)
        speed[torch.rand(k, device=self.device) < self.cfg.stop_fraction] = 0.0
        self._command[env_ids, 0] = heading
        self._command[env_ids, 1] = speed

    def _update_command(self):
        pass

    def _update_metrics(self):
        steps = self._env.max_episode_length
        speed = self._env.state()["lin_vel"][:, :2].norm(dim=1)
        self.metrics["heading_error_deg"] += torch.rad2deg(self._env.heading_error().abs()) / steps
        self.metrics["speed"] += speed / steps
        self.metrics["overspeed"] += (speed - self._command[:, 1]).clamp(min=0) / steps


@configclass
class SkiCommandCfg(CommandTermCfg):
    class_type: type = SkiCommand
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    heading: tuple[float, float] = (0.0, 0.0)
    """Range of commanded headings [rad]."""
    speed: tuple[float, float] = (3.0, 3.0)
    """Range of speed limits [m/s]."""
    stop_fraction: float = 0.0
    """Fraction of commands that are stops."""
