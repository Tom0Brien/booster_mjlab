"""Goalkeeper rewards.

Task terms read the shot tracker (privileged, simulation-only). Regularisers carry no velocity
command gating, unlike the velocity task, because the keeper has no command.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from booster_mjlab.tasks.goalkeeper.mdp.shots import ShotCommand

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.sensor import ContactSensor

_ROBOT = SceneEntityCfg("robot")


def _shot(env: ManagerBasedRlEnv, command_name: str) -> ShotCommand:
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, ShotCommand)
    return term


def _robot_xy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]


##
# Sparse outcomes.
##


def goal_conceded(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    return _shot(env, command_name).outcomes().conceded.float()


def shot_saved(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    return _shot(env, command_name).outcomes().saved.float()


def ball_touched(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    return _shot(env, command_name).outcomes().touched.float()


##
# Dense shaping.
##


def intercept_alignment(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "shot",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """While an on-target shot is in flight: be laterally where the ball will cross."""
    shot = _shot(env, command_name)
    shot.outcomes()
    cmd = shot.command
    half = shot.cfg.goal_half_width
    y_cross = cmd[:, 0].clamp(-half, half)
    err = _robot_xy(env, asset_cfg)[:, 1] - y_cross
    active = shot.in_flight & shot.on_target
    return torch.exp(-torch.square(err) / std**2) * active.float()


def intercept_progress(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    """Lateral speed toward the crossing, tapering smoothly near coverage."""
    shot = _shot(env, command_name)
    shot.outcomes()
    half_width = shot.cfg.goal_half_width
    target = shot.command[:, 0].clamp(-half_width, half_width)
    error = target - _robot_xy(env, _ROBOT)[:, 1]
    lateral_speed = env.scene[_ROBOT.name].data.root_link_lin_vel_w[:, 1]
    progress = torch.tanh(error / 0.15) * lateral_speed.clamp(-0.8, 0.8)
    return progress * (shot.in_flight & shot.on_target)


def guard_position(
    env: ManagerBasedRlEnv,
    std: float,
    depth: float = 0.4,
    command_name: str = "shot",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Outside on-target flight: stand on the goal-centre-to-ball line, ``depth`` off the line.

    This is the textbook angle-narrowing position, clipped to stay inside the posts.
    """
    shot = _shot(env, command_name)
    goal = torch.tensor([shot.cfg.goal_x, 0.0], device=env.device)
    to_ball = shot.ball_xy - goal
    direction = to_ball / torch.linalg.norm(to_ball, dim=-1, keepdim=True).clamp(
        min=1e-3
    )
    # Keep the guard point in front of the goal and inside the posts.
    direction[:, 0] = direction[:, 0].clamp(min=0.3)
    target = goal + depth * direction / torch.linalg.norm(
        direction, dim=-1, keepdim=True
    )
    target[:, 1] = target[:, 1].clamp(
        -shot.cfg.goal_half_width, shot.cfg.goal_half_width
    )
    err_sq = torch.sum(torch.square(_robot_xy(env, asset_cfg) - target), dim=-1)
    # Not while a loose ball waits to be cleared (always False without clearance tracking).
    idle = ~(shot.in_flight & shot.on_target) & ~shot.outcomes().loose_in_danger
    return torch.exp(-err_sq / std**2) * idle.float()


def goal_line_deviation(env: ManagerBasedRlEnv, depth: float = 0.4) -> torch.Tensor:
    """Leave lateral movement free while keeping the robot near its line, facing play."""
    depth_error = _robot_xy(env, _ROBOT)[:, 0] - depth
    yaw = env.scene[_ROBOT.name].data.heading_w
    return depth_error.square() + 2.0 * (1.0 - torch.cos(yaw))


def face_field(
    env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Keep the torso facing +x (out of the goal)."""
    robot: Entity = env.scene[asset_cfg.name]
    return torch.exp(-torch.square(robot.data.heading_w) / std**2)


##
# Clearing (needs ``track_clearance`` on the shot command).
##


def ball_cleared(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    return _shot(env, command_name).outcomes().cleared.float()


def own_goal(env: ManagerBasedRlEnv, command_name: str = "shot") -> torch.Tensor:
    return _shot(env, command_name).outcomes().own_goal.float()


def loose_ball_in_danger(
    env: ManagerBasedRlEnv, command_name: str = "shot"
) -> torch.Tensor:
    """1 while a kicked ball rests or rolls slowly in the danger zone (penalise)."""
    return _shot(env, command_name).outcomes().loose_in_danger.float()


def approach_loose_ball(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "shot",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """While a ball is loose in the danger zone: be close to it (exploration shaping)."""
    shot = _shot(env, command_name)
    loose = shot.outcomes().loose_in_danger
    err_sq = torch.sum(torch.square(_robot_xy(env, asset_cfg) - shot.ball_xy), dim=-1)
    return torch.exp(-err_sq / std**2) * loose.float()


def clear_velocity(
    env: ManagerBasedRlEnv,
    window_s: float = 1.0,
    max_speed: float = 3.0,
    command_name: str = "shot",
) -> torch.Tensor:
    """For ``window_s`` after a keeper touch, while the ball is still in the danger zone: the ball's
    speed away from the goal centre, clipped to ``[0, max_speed]``."""
    shot = _shot(env, command_name)
    state = shot.clear_state
    in_danger = state[:, 1] > 0.5
    recent = shot.since_touch < window_s
    goal = torch.tensor([shot.cfg.goal_x, 0.0], device=env.device)
    away = shot.ball_xy - goal
    away = away / torch.linalg.norm(away, dim=-1, keepdim=True).clamp(min=1e-3)
    ball = env.scene[shot.cfg.ball_name]
    v = torch.sum(ball.data.root_link_lin_vel_w[:, :2] * away, dim=-1)
    return v.clamp(0.0, max_speed) * (in_danger & recent).float()


def ball_toward_goal(
    env: ManagerBasedRlEnv,
    window_s: float = 1.0,
    max_speed: float = 3.0,
    command_name: str = "shot",
) -> torch.Tensor:
    """For ``window_s`` after a keeper touch, while the ball is in the danger zone: the ball's
    speed towards the goal centre, clipped to ``[0, max_speed]`` (a touch that sends it goalwards)."""
    shot = _shot(env, command_name)
    in_danger = shot.clear_state[:, 1] > 0.5
    recent = shot.since_touch < window_s
    goal = torch.tensor([shot.cfg.goal_x, 0.0], device=env.device)
    toward = goal - shot.ball_xy
    toward = toward / torch.linalg.norm(toward, dim=-1, keepdim=True).clamp(min=1e-3)
    ball = env.scene[shot.cfg.ball_name]
    v = torch.sum(ball.data.root_link_lin_vel_w[:, :2] * toward, dim=-1)
    return v.clamp(0.0, max_speed) * (in_danger & recent).float()


def outside_area(
    env: ManagerBasedRlEnv,
    depth: float,
    half_width: float,
    command_name: str = "shot",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Distance the keeper is outside its area (``depth`` x ``2 * half_width`` from the goal line)."""
    shot = _shot(env, command_name)
    xy = _robot_xy(env, asset_cfg)
    dx = torch.relu(xy[:, 0] - (shot.cfg.goal_x + depth))
    dy = torch.relu(xy[:, 1].abs() - half_width)
    return dx + dy


##
# Regularisers.
##


def feet_slip_always(
    env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Squared foot xy speed while in contact (no command gating)."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    in_contact = (sensor.data.found > 0).float()
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    return torch.sum(torch.sum(torch.square(foot_vel_xy), dim=-1) * in_contact, dim=1)


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.root_link_ang_vel_b[:, :2]), dim=-1)


class weighted_pose_deviation:
    """Weighted squared deviation from the default pose."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        from mjlab.utils.lab_api.string import resolve_matching_names_values

        asset: Entity = env.scene[cfg.params.get("asset_cfg", _ROBOT).name]
        idx, _, vals = resolve_matching_names_values(
            cfg.params["weights"], asset.joint_names
        )
        self._w = torch.zeros(asset.num_joints, device=env.device)
        self._w[idx] = torch.tensor(vals, device=env.device)

    def __call__(
        self, env: ManagerBasedRlEnv, weights: dict, asset_cfg: SceneEntityCfg = _ROBOT
    ) -> torch.Tensor:
        del weights
        asset: Entity = env.scene[asset_cfg.name]
        dev = asset.data.joint_pos - asset.data.default_joint_pos
        return torch.sum(torch.square(dev) * self._w, dim=-1)
