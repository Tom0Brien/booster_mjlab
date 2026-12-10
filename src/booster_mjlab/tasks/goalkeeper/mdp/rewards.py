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
    idle = ~(shot.in_flight & shot.on_target)
    return torch.exp(-err_sq / std**2) * idle.float()


def face_field(
    env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Keep the torso facing +x (out of the goal)."""
    robot: Entity = env.scene[asset_cfg.name]
    return torch.exp(-torch.square(robot.data.heading_w) / std**2)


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
