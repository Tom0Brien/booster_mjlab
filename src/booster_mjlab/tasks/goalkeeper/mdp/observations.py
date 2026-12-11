"""Observation terms for the goalkeeper task.

Actor layout = the booster_mjlab velocity policy (75 floats, as deployed by NUbots
``skill::Walk``) followed by the ball:

    [0:3]   base angular velocity (gyro), body frame
    [3:6]   projected gravity, body frame
    [6:28]  q - default_pose
    [28:50] dq
    [50:72] last action (raw network output)
    [72:75] velocity command [vx, vy, wz]   (always zero for the keeper)
    [75:77] ball xy in the robot heading frame / ball_obs_scale
    [77:83] the same held ball measurement 5, 10 and 15 steps ago (0.1/0.2/0.3 s), each
            expressed in the robot's *current* heading frame / ball_obs_scale
    [83:88] robot pose in the goal frame from localisation: [x, y, sin yaw, cos yaw, valid]
            (goal-line centre at the origin, +x out of the goal into the field); all zero
            while not localised
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.observation_manager import ObservationTermCfg

VELOCITY_POLICY_DIM = 75
BALL_OBS_DIM = 2

_ROBOT = SceneEntityCfg("robot")


def zero_command(env: ManagerBasedRlEnv, dim: int = 3) -> torch.Tensor:
    """Fixed-zero velocity command (keeps the 75-float walk layout intact)."""
    return torch.zeros(env.num_envs, dim, device=env.device)


##
# Ball perception model.
##


def _heading_frame(robot: Entity, vec_w: torch.Tensor) -> torch.Tensor:
    return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), vec_w)


class ball_position_camera:
    """Ball xy in the robot heading frame, as a head camera + detector would report it.

    Models, per environment:

    * **frame rate**: a new detection every ``round(policy_hz / camera_hz)`` steps (camera
      rate sampled per episode), held in between;
    * **latency**: each detection describes the ball ``latency_steps`` policy steps ago;
    * **field of view / range**: no detection unless the ball is inside the head camera's
      frustum (``fov_half_angles`` about the ``Head_2`` +x axis) and within ``max_range``;
    * **dropout**: an in-view detection is still missed with ``dropout_prob``;
    * **noise**: Gaussian position noise, ``noise_std[0] + noise_std[1] * distance``;
    * **false positives**: on a camera frame, with ``false_positive_prob`` the detector reports a
      phantom ball instead, uniform in ``false_positive_box`` (x and y ranges in the robot heading
      frame), whether or not the real ball is visible. A phantom lasts ``false_positive_frames``
      camera frames, as a tracker would keep it alive.

    Missed frames hold the last detection, which is what deployment should do as well. The
    stale world-frame detection is expressed in the robot's *current* heading frame, i.e.
    deployment is expected to propagate it through odometry (see the kick contract).

    Output is ``xy / scale`` clipped to ``[-clip, clip]``. With ``history_steps`` (e.g.
    ``(5, 10, 15)``) the held measurement of that many policy steps ago is appended for each
    entry, also transformed with the *current* heading pose: deployment keeps a 50 Hz ring of
    the held world-frame ball position and transforms every entry with the current ``Hrw``.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self._n = env.num_envs
        self._device = env.device
        self._max_lag = int(p.get("latency_steps", (2, 5))[1])
        self._buf_len = self._max_lag + 1
        # Ring buffer of (noisy world xyz, visible) captured each policy step.
        self._buf_pos = torch.zeros(self._n, self._buf_len, 3, device=env.device)
        self._buf_vis = torch.zeros(
            self._n, self._buf_len, dtype=torch.bool, device=env.device
        )
        self._head = 0
        self._held = torch.zeros(self._n, 3, device=env.device)
        hist = tuple(int(h) for h in p.get("history_steps", ()))
        self._hist_steps = hist
        self._hist_len = (max(hist) + 1) if hist else 1
        self._hist = torch.zeros(self._n, self._hist_len, 3, device=env.device)
        self._hist_head = 0
        self._lag = torch.zeros(self._n, dtype=torch.long, device=env.device)
        self._period = torch.ones(self._n, dtype=torch.long, device=env.device)
        self._phase = torch.zeros(self._n, dtype=torch.long, device=env.device)
        self._needs_init = torch.ones(self._n, dtype=torch.bool, device=env.device)
        self._prev_ball = torch.zeros(self._n, 3, device=env.device)
        self._last_step = -1
        robot: Entity = env.scene[p.get("robot_name", "robot")]
        ids, _ = robot.find_bodies(p.get("camera_body", "Head_2"))
        self._cam_body = ids[0]
        self._resample(torch.arange(self._n, device=env.device), env, p)

    def _resample(self, env_ids: torch.Tensor, env: ManagerBasedRlEnv, p: dict) -> None:
        lo, hi = p.get("camera_hz", (15.0, 30.0))
        hz = torch.empty(len(env_ids), device=self._device).uniform_(lo, hi)
        period = torch.clamp(torch.round((1.0 / env.step_dt) / hz), min=1).long()
        self._period[env_ids] = period
        self._phase[env_ids] = (
            torch.rand(len(env_ids), device=self._device) * period
        ).long()
        lag_lo, lag_hi = p.get("latency_steps", (2, 5))
        self._lag[env_ids] = torch.randint(
            int(lag_lo), int(lag_hi) + 1, (len(env_ids),), device=self._device
        )
        self._needs_init[env_ids] = True

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self._n, device=self._device)
        self._needs_init[env_ids] = True
        self._pending_resample = env_ids
        if hasattr(self, "_phantom_left"):
            self._phantom_left[env_ids] = 0

    def _init_reset_envs(self, ball_w: torch.Tensor) -> None:
        """Freshly reset envs start with a full, truthful buffer (ball seen at reset).

        So does an env whose ball was teleported (a new shot or loose ball placed; no real roll
        moves 0.3 m in one step): on a pitch the keeper would have watched the ball get there,
        even to a spot that is now behind it or out of view.
        """
        jumped = torch.linalg.norm(ball_w - self._prev_ball, dim=-1) > 0.3
        self._prev_ball = ball_w.clone()
        self._needs_init |= jumped
        if not bool(self._needs_init.any()):
            return
        ids = self._needs_init.nonzero().squeeze(-1)
        self._buf_pos[ids] = ball_w[ids, None, :]
        self._buf_vis[ids] = True
        self._held[ids] = ball_w[ids]
        self._hist[ids] = ball_w[ids, None, :]
        self._needs_init[ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        ball_name: str = "ball",
        robot_name: str = "robot",
        camera_body: str = "Head_2",
        scale: float = 3.0,
        clip: float = 2.0,
        camera_hz: tuple[float, float] = (15.0, 30.0),
        latency_steps: tuple[int, int] = (2, 5),
        dropout_prob: float = 0.1,
        fov_half_angles: tuple[float, float] = (math.radians(40.0), math.radians(30.0)),
        max_range: float = 8.0,
        noise_std: tuple[float, float] = (0.02, 0.03),
        enable_corruption: bool = True,
        history_steps: tuple[int, ...] = (),
        false_positive_prob: float = 0.0,
        false_positive_box: tuple[tuple[float, float], tuple[float, float]] = ((0.5, 5.0), (-2.5, 2.5)),
        false_positive_frames: tuple[int, int] = (1, 10),
    ) -> torch.Tensor:
        robot: Entity = env.scene[robot_name]
        ball: Entity = env.scene[ball_name]
        ball_w = ball.data.root_link_pos_w

        pending = getattr(self, "_pending_resample", None)
        if pending is not None:
            self._resample(
                pending, env, {"camera_hz": camera_hz, "latency_steps": latency_steps}
            )
            self._pending_resample = None

        if not enable_corruption:
            # Critic: true ball now, plus the true ball at the history offsets.
            if env.common_step_counter != self._last_step:
                self._last_step = env.common_step_counter
                self._hist_head = (self._hist_head + 1) % self._hist_len
                self._hist[:, self._hist_head] = ball_w
            self._init_reset_envs(ball_w)
            return self._output(robot, ball_w, scale, clip)

        # Advance the sensor once per policy step (compute() can run more than once a step).
        if env.common_step_counter != self._last_step:
            self._last_step = env.common_step_counter
            self._head = (self._head + 1) % self._buf_len

            cam_pos = robot.data.body_link_pos_w[:, self._cam_body]
            cam_quat = robot.data.body_link_quat_w[:, self._cam_body]
            v = quat_apply_inverse(cam_quat, ball_w - cam_pos)
            dist = torch.linalg.norm(v, dim=-1)
            az = torch.atan2(v[:, 1], v[:, 0])
            el = torch.atan2(v[:, 2], torch.linalg.norm(v[:, :2], dim=-1))
            visible = (
                (v[:, 0] > 0.0)
                & (az.abs() < fov_half_angles[0])
                & (el.abs() < fov_half_angles[1])
                & (dist < max_range)
            )
            std = noise_std[0] + noise_std[1] * dist
            noisy = ball_w.clone()
            noisy[:, :2] += torch.randn_like(noisy[:, :2]) * std[:, None]
            self._buf_pos[:, self._head] = noisy
            self._buf_vis[:, self._head] = visible
            self._init_reset_envs(ball_w)

            frame = (env.episode_length_buf + self._phase) % self._period == 0
            idx = (self._head - self._lag) % self._buf_len
            ar = torch.arange(self._n, device=self._device)
            cand_pos = self._buf_pos[ar, idx]
            cand_vis = self._buf_vis[ar, idx]
            kept = torch.rand(self._n, device=self._device) >= dropout_prob
            update = frame & cand_vis & kept
            self._held = torch.where(update[:, None], cand_pos, self._held)
            if false_positive_prob > 0.0:
                self._phantom_step(robot, frame, false_positive_prob, false_positive_box, false_positive_frames)
            self._hist_head = (self._hist_head + 1) % self._hist_len
            self._hist[:, self._hist_head] = self._held
        else:
            self._init_reset_envs(ball_w)

        return self._output(robot, self._held, scale, clip)

    def _phantom_step(self, robot, frame, prob, box, frames) -> None:
        """Replace the held detection with a phantom ball on frames where one is alive."""
        if not hasattr(self, "_phantom_left"):
            self._phantom_left = torch.zeros(self._n, dtype=torch.long, device=self._device)
            self._phantom_w = torch.zeros(self._n, 3, device=self._device)
        start = frame & (self._phantom_left <= 0) & (torch.rand(self._n, device=self._device) < prob)
        if bool(start.any()):
            q = robot.data.root_link_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            dx = torch.empty(self._n, device=self._device).uniform_(*box[0])
            dy = torch.empty(self._n, device=self._device).uniform_(*box[1])
            base = robot.data.root_link_pos_w
            pw = base.clone()
            pw[:, 0] += torch.cos(yaw) * dx - torch.sin(yaw) * dy
            pw[:, 1] += torch.sin(yaw) * dx + torch.cos(yaw) * dy
            pw[:, 2] = self._held[:, 2]
            n_frames = torch.randint(int(frames[0]), int(frames[1]) + 1, (self._n,), device=self._device)
            self._phantom_w = torch.where(start[:, None], pw, self._phantom_w)
            self._phantom_left = torch.where(start, n_frames, self._phantom_left)
        active = frame & (self._phantom_left > 0)
        self._held = torch.where(active[:, None], self._phantom_w, self._held)
        self._phantom_left = self._phantom_left - active.long()

    def _output(
        self, robot: Entity, now_w: torch.Tensor, scale: float, clip: float
    ) -> torch.Tensor:
        base = robot.data.root_link_pos_w
        parts = [_heading_frame(robot, now_w - base)[:, :2]]
        for h in self._hist_steps:
            past = self._hist[:, (self._hist_head - h) % self._hist_len]
            parts.append(_heading_frame(robot, past - base)[:, :2])
        return torch.clamp(torch.cat(parts, dim=-1) / scale, -clip, clip)


##
# Localisation model.
##


class goal_pose_localised:
    """Robot pose in the goal frame as field localisation would report it.

    Output ``[x, y, sin yaw, cos yaw, valid]``: goal-line centre at the origin, +x out of the
    goal into the field (so ``x`` is the distance in front of the goal line). Models, per
    environment:

    * **update rate**: a new estimate every ``round(policy_hz / hz)`` steps, held in between;
    * **bias**: a per-episode xy and yaw offset (what a localiser converges to);
    * **noise**: Gaussian per update;
    * **lost**: stretches where the localiser is not localised; the output is all zero then
      (deployment: ``Field.localised == false``). Episodes start lost with ``start_lost_prob``;
      a lost stretch begins each step with ``lost_rate * dt`` and lasts ``lost_duration_s``.

    With ``enable_corruption=False`` (critic) it returns the true pose with ``valid = 1``.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
        n, dev = env.num_envs, env.device
        self._n, self._device = n, dev
        self._held = torch.zeros(n, 5, device=dev)
        self._bias = torch.zeros(n, 3, device=dev)
        self._period = torch.ones(n, dtype=torch.long, device=dev)
        self._phase = torch.zeros(n, dtype=torch.long, device=dev)
        self._lost_left = torch.zeros(n, device=dev)
        self._needs_init = torch.ones(n, dtype=torch.bool, device=dev)
        self._last_step = -1

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self._n, device=self._device)
        self._needs_init[env_ids] = True

    def _true_pose(
        self, env: ManagerBasedRlEnv, robot: Entity, goal_x: float
    ) -> torch.Tensor:
        pos = robot.data.root_link_pos_w - env.scene.env_origins
        yaw = robot.data.heading_w
        return torch.stack([pos[:, 0] - goal_x, pos[:, 1], yaw], dim=-1)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        robot_name: str = "robot",
        goal_x: float = 0.0,
        hz: tuple[float, float] = (5.0, 10.0),
        bias_std: tuple[float, float] = (0.08, 0.06),
        noise_std: tuple[float, float] = (0.03, 0.03),
        start_lost_prob: float = 0.15,
        lost_rate: float = 0.05,
        lost_duration_s: tuple[float, float] = (0.5, 4.0),
        enable_corruption: bool = True,
    ) -> torch.Tensor:
        robot: Entity = env.scene[robot_name]
        true = self._true_pose(env, robot, goal_x)
        if not enable_corruption:
            return torch.stack(
                [
                    true[:, 0],
                    true[:, 1],
                    torch.sin(true[:, 2]),
                    torch.cos(true[:, 2]),
                    torch.ones_like(true[:, 0]),
                ],
                dim=-1,
            )
        if env.common_step_counter == self._last_step and not bool(
            self._needs_init.any()
        ):
            return self._held
        self._last_step = env.common_step_counter
        dt = env.step_dt

        if bool(self._needs_init.any()):
            ids = self._needs_init.nonzero().squeeze(-1)
            k = len(ids)
            rate = torch.empty(k, device=self._device).uniform_(*hz)
            period = torch.clamp(torch.round((1.0 / dt) / rate), min=1).long()
            self._period[ids] = period
            self._phase[ids] = (torch.rand(k, device=self._device) * period).long()
            b = torch.randn(k, 3, device=self._device)
            b[:, :2] *= bias_std[0]
            b[:, 2] *= bias_std[1]
            self._bias[ids] = b
            start_lost = torch.rand(k, device=self._device) < start_lost_prob
            dur = torch.empty(k, device=self._device).uniform_(*lost_duration_s)
            self._lost_left[ids] = torch.where(start_lost, dur, torch.zeros_like(dur))
            self._held[ids] = 0.0
            self._needs_init[ids] = False

        # Lost stretches.
        self._lost_left = (self._lost_left - dt).clamp(min=0.0)
        begin = (self._lost_left <= 0.0) & (
            torch.rand(self._n, device=self._device) < lost_rate * dt
        )
        dur = torch.empty(self._n, device=self._device).uniform_(*lost_duration_s)
        self._lost_left = torch.where(begin, dur, self._lost_left)
        lost = self._lost_left > 0.0

        frame = (env.episode_length_buf + self._phase) % self._period == 0
        noise = torch.randn(self._n, 3, device=self._device)
        noise[:, :2] *= noise_std[0]
        noise[:, 2] *= noise_std[1]
        est = true + self._bias + noise
        new = torch.stack(
            [
                est[:, 0],
                est[:, 1],
                torch.sin(est[:, 2]),
                torch.cos(est[:, 2]),
                torch.ones_like(est[:, 0]),
            ],
            dim=-1,
        )
        # A fresh estimate as soon as localisation comes back, then at the update rate.
        was_lost = self._held[:, 4] < 0.5
        update = (frame | was_lost) & ~lost
        self._held = torch.where(update[:, None], new, self._held)
        self._held = torch.where(
            lost[:, None], torch.zeros_like(self._held), self._held
        )
        return self._held


##
# Privileged (critic) terms.
##


def ball_pos_heading(
    env: ManagerBasedRlEnv, ball_name: str = "ball", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]
    return _heading_frame(robot, ball.data.root_link_pos_w - robot.data.root_link_pos_w)


def ball_vel_heading(
    env: ManagerBasedRlEnv, ball_name: str = "ball", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]
    return _heading_frame(robot, ball.data.root_link_lin_vel_w)


def robot_goal_pose(
    env: ManagerBasedRlEnv, goal_x: float = 0.0, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """``[x - goal_x, y, cos yaw, sin yaw]`` in the goal frame (goal centre at the origin)."""
    robot: Entity = env.scene[asset_cfg.name]
    pos = robot.data.root_link_pos_w - env.scene.env_origins
    yaw = robot.data.heading_w
    return torch.stack(
        [pos[:, 0] - goal_x, pos[:, 1], torch.cos(yaw), torch.sin(yaw)], dim=-1
    )


def shot_state(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    """``[predicted crossing y, time to goal line, shot in flight, on target]``."""
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    return cmd


def clear_state(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    """``[touched since kick, ball in danger zone, loose in danger, time since touch / 2]``."""
    term = env.command_manager.get_term(command_name)
    return term.clear_state  # type: ignore[attr-defined]
