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
    * **noise**: Gaussian position noise, ``noise_std[0] + noise_std[1] * distance``.

    Missed frames hold the last detection, which is what deployment should do as well. The
    stale world-frame detection is expressed in the robot's *current* heading frame, i.e.
    deployment is expected to propagate it through odometry (see the kick contract).

    Output is ``xy / scale`` clipped to ``[-clip, clip]``.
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
        self._lag = torch.zeros(self._n, dtype=torch.long, device=env.device)
        self._period = torch.ones(self._n, dtype=torch.long, device=env.device)
        self._phase = torch.zeros(self._n, dtype=torch.long, device=env.device)
        self._needs_init = torch.ones(self._n, dtype=torch.bool, device=env.device)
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

    def _init_reset_envs(self, ball_w: torch.Tensor) -> None:
        """Freshly reset envs start with a full, truthful buffer (ball seen at reset)."""
        if not bool(self._needs_init.any()):
            return
        ids = self._needs_init.nonzero().squeeze(-1)
        self._buf_pos[ids] = ball_w[ids, None, :]
        self._buf_vis[ids] = True
        self._held[ids] = ball_w[ids]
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
            rel = _heading_frame(robot, ball_w - robot.data.root_link_pos_w)[:, :2]
            return torch.clamp(rel / scale, -clip, clip)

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
        else:
            self._init_reset_envs(ball_w)

        rel = _heading_frame(robot, self._held - robot.data.root_link_pos_w)[:, :2]
        return torch.clamp(rel / scale, -clip, clip)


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
