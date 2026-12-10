"""Shot generator and outcome tracker.

The goal sits at the scene origin with its mouth on the line ``x = goal_x`` and the field
towards +x (all env origins are at zero, see the env cfg). Each shot:

1. places the ball at rest ``distance`` from the goal centre at ``angle`` from the +x axis;
2. waits ``hold_time`` so the keeper can see the ball and set itself;
3. rolls the ball at a target point on the goal line, with the initial speed chosen so the
   ball *arrives* at ``arrival_speed`` given the ball's rolling resistance.

Targets are drawn from ``target_spread`` times the goal half-width, so some shots go wide;
only on-target shots earn save/concede outcomes. A save needs the keeper to touch the ball: an
on-target shot that stops short or ends untouched is counted as ``stopped`` and earns nothing.

The command tensor is ``[predicted crossing y, time to goal line, in flight, on target]`` and is
only used by the critic. Outcomes are evaluated lazily, once per env step, by whichever reward
or metric asks first, because rewards are computed before the command manager updates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sensor import ContactSensor

_GRAVITY = 9.81


@dataclass(kw_only=True)
class ShotCommandCfg(CommandTermCfg):
    ball_name: str = "ball"
    robot_name: str = "robot"
    ball_contact_sensor: str = "robot_ball_contact"
    goal_x: float = 0.0
    goal_half_width: float = 1.15
    """Inner half-width of the goal mouth (post inner edge to centre)."""
    crossbar_height: float = 1.0
    ball_radius: float = 0.103
    rolling_resistance: float = 0.06
    """``|a| / g`` the ball rolls out with; sets the launch speed for a given arrival speed."""

    @dataclass
    class Ranges:
        distance: tuple[float, float] = (2.0, 4.0)
        angle: tuple[float, float] = (-math.radians(30.0), math.radians(30.0))
        arrival_speed: tuple[float, float] = (0.5, 1.0)
        hold_time: tuple[float, float] = (0.5, 1.5)
        target_spread: float = 0.8
        """Target y ~ U(-1, 1) * target_spread * goal_half_width."""

    ranges: Ranges = field(default_factory=Ranges)

    max_flight_time: float = 5.0
    still_speed: float = 0.1
    out_of_play_margin: float = 1.5
    """Shots end once the ball is this far outside the posts laterally."""

    def build(self, env: ManagerBasedRlEnv) -> ShotCommand:
        return ShotCommand(self, env)


@dataclass
class ShotOutcomes:
    conceded: torch.Tensor
    saved: torch.Tensor
    """On-target shot resolved without a goal after the keeper touched the ball."""
    touched: torch.Tensor
    """First robot-ball contact of an on-target shot, this step."""
    stopped: torch.Tensor
    """On-target shot resolved without a goal or a touch (stopped short, ran out of time)."""


class ShotCommand(CommandTerm):
    cfg: ShotCommandCfg

    def __init__(self, cfg: ShotCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._ball: Entity = env.scene[cfg.ball_name]
        self._robot: Entity = env.scene[cfg.robot_name]
        self._cmd = torch.zeros(n, 4, device=dev)
        self._hold_left = torch.zeros(n, device=dev)
        self._flight_time = torch.zeros(n, device=dev)
        self._kicked = torch.zeros(n, dtype=torch.bool, device=dev)
        self._active = torch.zeros(n, dtype=torch.bool, device=dev)
        self._on_target = torch.zeros(n, dtype=torch.bool, device=dev)
        self._touched = torch.zeros(n, dtype=torch.bool, device=dev)
        self._target = torch.zeros(n, 2, device=dev)
        self._start = torch.zeros(n, 2, device=dev)
        self._eval_step = -1
        self._outcomes = ShotOutcomes(
            conceded=torch.zeros(n, dtype=torch.bool, device=dev),
            saved=torch.zeros(n, dtype=torch.bool, device=dev),
            touched=torch.zeros(n, dtype=torch.bool, device=dev),
            stopped=torch.zeros(n, dtype=torch.bool, device=dev),
        )
        for k in ("shots", "on_target", "conceded", "saved", "touched", "stopped"):
            self.metrics[k] = torch.zeros(n, device=dev)
        # Running totals over all envs since the curriculum last read them.
        self.window_saved = torch.zeros((), device=dev)
        self.window_conceded = torch.zeros((), device=dev)
        self.curriculum_level = 0
        self.curriculum_level_step = 0
        self.last_save_rate = float("nan")

    def pop_window(self) -> tuple[float, float]:
        """Return and clear (saves, goals conceded) summed over envs since the last call."""
        saved, conceded = float(self.window_saved), float(self.window_conceded)
        self.window_saved.zero_()
        self.window_conceded.zero_()
        return saved, conceded

    # ------------------------------------------------------------------ API

    @property
    def command(self) -> torch.Tensor:
        return self._cmd

    @property
    def in_flight(self) -> torch.Tensor:
        return self._active

    @property
    def on_target(self) -> torch.Tensor:
        return self._on_target

    @property
    def ball_xy(self) -> torch.Tensor:
        return (
            self._ball.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        )

    def outcomes(self) -> ShotOutcomes:
        """Per-step outcome events. Evaluated once per env step."""
        step = int(self._env.common_step_counter)
        if step != self._eval_step:
            self._eval_step = step
            self._evaluate()
        return self._outcomes

    # ------------------------------------------------------------ internals

    def _launch_speed(self, arrival: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        decel = self.cfg.rolling_resistance * _GRAVITY
        return torch.sqrt(arrival**2 + 2.0 * decel * dist)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        r = self.cfg.ranges
        k = len(env_ids)
        u = lambda lo_hi: torch.empty(k, device=self.device).uniform_(*lo_hi)

        dist = u(r.distance)
        ang = u(r.angle)
        start = torch.stack(
            [self.cfg.goal_x + dist * torch.cos(ang), dist * torch.sin(ang)], dim=-1
        )
        start[:, 0] = torch.clamp(start[:, 0], min=self.cfg.goal_x + 1.0)
        target_y = u((-1.0, 1.0)) * r.target_spread * self.cfg.goal_half_width
        self._start[env_ids] = start
        self._target[env_ids] = torch.stack(
            [torch.full_like(target_y, self.cfg.goal_x), target_y], dim=-1
        )
        self._on_target[env_ids] = target_y.abs() < (
            self.cfg.goal_half_width - self.cfg.ball_radius
        )
        self._hold_left[env_ids] = u(r.hold_time)
        self._flight_time[env_ids] = 0.0
        self._kicked[env_ids] = False
        self._active[env_ids] = False
        self._touched[env_ids] = False

        origins = self._env.scene.env_origins[env_ids]
        state = torch.zeros(k, 13, device=self.device)
        state[:, 0:2] = start + origins[:, :2]
        state[:, 2] = self.cfg.ball_radius + origins[:, 2]
        state[:, 3] = 1.0
        self._ball.write_root_state_to_sim(state, env_ids=env_ids)
        self.metrics["shots"][env_ids] += 1.0
        self.metrics["on_target"][env_ids] += self._on_target[env_ids].float()

    def _kick(self, env_ids: torch.Tensor) -> None:
        start = self._start[env_ids]
        delta = self._target[env_ids] - start
        dist = torch.linalg.norm(delta, dim=-1).clamp(min=1e-3)
        direction = delta / dist[:, None]
        arrival = torch.empty(len(env_ids), device=self.device).uniform_(
            *self.cfg.ranges.arrival_speed
        )
        v = direction * self._launch_speed(arrival, dist)[:, None]
        vel = torch.zeros(len(env_ids), 6, device=self.device)
        vel[:, 0:2] = v
        # Rolling without slipping: the contact point is at rest, v + omega x (-r z) = 0,
        # so omega = (-v_y, v_x, 0) / r. (The ball is reset to identity orientation, so the
        # world and body frames of the free joint agree here.)
        vel[:, 3] = -v[:, 1] / self.cfg.ball_radius
        vel[:, 4] = v[:, 0] / self.cfg.ball_radius
        self._ball.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
        self._kicked[env_ids] = True
        self._active[env_ids] = True

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        dt = self._env.step_dt
        waiting = ~self._kicked
        if env_ids is not None:
            mask = torch.zeros_like(waiting)
            mask[env_ids] = True
            waiting &= mask
        self._hold_left = torch.where(waiting, self._hold_left - dt, self._hold_left)
        to_kick = (waiting & (self._hold_left <= 0.0)).nonzero().squeeze(-1)
        if len(to_kick) > 0:
            self._kick(to_kick)
        self._flight_time = torch.where(
            self._active, self._flight_time + dt, self._flight_time
        )
        self._refresh_prediction()

    def _refresh_prediction(self) -> None:
        pos = self.ball_xy
        vel = self._ball.data.root_link_lin_vel_w[:, :2]
        gap = pos[:, 0] - self.cfg.goal_x
        approaching = vel[:, 0] < -0.05
        t = torch.where(
            approaching, gap / (-vel[:, 0]).clamp(min=0.05), torch.full_like(gap, 5.0)
        )
        t = t.clamp(0.0, 5.0)
        y_cross = torch.where(approaching, pos[:, 1] + vel[:, 1] * t, pos[:, 1])
        self._cmd[:, 0] = y_cross
        self._cmd[:, 1] = t
        self._cmd[:, 2] = self._active.float()
        self._cmd[:, 3] = self._on_target.float()

    def _evaluate(self) -> None:
        cfg = self.cfg
        pos = self.ball_xy
        z = self._ball.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
        vel = self._ball.data.root_link_lin_vel_w[:, :2]
        speed = torch.linalg.norm(vel, dim=-1)

        sensor: ContactSensor = self._env.scene[cfg.ball_contact_sensor]
        assert sensor.data.found is not None
        contact = torch.any(sensor.data.found > 0, dim=-1)

        active = self._active
        touched_now = active & contact & ~self._touched
        self._touched |= active & contact

        behind_line = pos[:, 0] < cfg.goal_x - cfg.ball_radius
        inside_mouth = (pos[:, 1].abs() < cfg.goal_half_width) & (
            z < cfg.crossbar_height
        )
        conceded = active & behind_line & inside_mouth

        resolved = (
            active
            & ~conceded
            & (
                ((speed < cfg.still_speed) & (self._flight_time > 0.5))
                | behind_line
                | (pos[:, 1].abs() > cfg.goal_half_width + cfg.out_of_play_margin)
                | (self._touched & (vel[:, 0] > 0.2))
                | (self._flight_time > cfg.max_flight_time)
            )
        )
        saved = resolved & self._on_target & self._touched
        stopped = resolved & self._on_target & ~self._touched

        self._active = active & ~(conceded | resolved)
        self._outcomes.conceded = conceded
        self._outcomes.saved = saved
        self._outcomes.touched = touched_now & self._on_target
        self._outcomes.stopped = stopped

        self.metrics["conceded"] += conceded.float()
        self.metrics["saved"] += saved.float()
        self.metrics["touched"] += self._outcomes.touched.float()
        self.metrics["stopped"] += stopped.float()
        self.window_saved += saved.sum()
        self.window_conceded += conceded.sum()

    def _update_metrics(self) -> None:
        # Metrics are accumulated as counts over the episode; reset() reports their means.
        pass

    # -------------------------------------------------------------- viewer

    def _debug_vis_impl(self, visualizer) -> None:
        """Mark the predicted crossing point on the goal line (red: on target)."""
        origins = self._env.scene.env_origins.cpu().numpy()
        cmd = self._cmd.cpu().numpy()
        active = self._active.cpu().numpy()
        on_target = self._on_target.cpu().numpy()
        for i in visualizer.get_env_indices(self.num_envs):
            if not active[i]:
                continue
            center = origins[i] + np.array([self.cfg.goal_x, cmd[i, 0], 0.02])
            color = (1.0, 0.2, 0.2, 0.8) if on_target[i] else (0.6, 0.6, 0.6, 0.6)
            visualizer.add_sphere(center=center, radius=0.05, color=color)
